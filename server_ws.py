"""Local offline FastAPI WebSocket inference server for WebRTC + PHP/XAMPP integration.

Run locally (no internet required):
  uvicorn server_ws:app --host 0.0.0.0 --port 8765

Endpoints:
  GET  /health         -> server & model status
  GET  /labels         -> supported ISL sign classes & categories
  WS   /ws/recognize   -> accepts binary JPEG frames OR JSON {frame, cmd, value}
                          streams JSON RecognitionEvent responses
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from assistant_guide import VisualGuidanceCoach
from config import CONF_THRESHOLD, COOLDOWN_SECONDS, LABELS_PATH, META_PATH, MODEL_ONNX_PATH
from engine import SignRecognizer, serialize_overlay
from tts_engine import OfflineTTSEngine

app = FastAPI(title="ISL Offline Sign Recognition Server", version="1.0.0")
_LOCAL_TTS: OfflineTTSEngine | None = None


def _get_local_tts() -> OfflineTTSEngine:
    global _LOCAL_TTS
    if _LOCAL_TTS is None:
        _LOCAL_TTS = OfflineTTSEngine(enabled=True, sentence_mode=False, repeat_cooldown_sec=2.0)
        _LOCAL_TTS.wait_ready(timeout=2.0)
    return _LOCAL_TTS

# Allow XAMPP (http://localhost, http://127.0.0.1, LAN IPs) to connect cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_jpeg(raw_bytes: bytes) -> np.ndarray | None:
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


@app.get("/health")
async def health():
    ready = MODEL_ONNX_PATH.exists() and LABELS_PATH.exists()
    meta = {}
    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return {
        "status": "ok" if ready else "model_missing",
        "model_ready": ready,
        "architecture": meta.get("architecture"),
        "num_classes": meta.get("num_classes"),
        "onnx_cpu_latency_ms": meta.get("onnx_cpu_latency_ms"),
        "test_top1": meta.get("test_top1"),
        "test_macro_f1": meta.get("test_macro_f1"),
    }


@app.get("/labels")
async def labels():
    if not LABELS_PATH.exists():
        return {"labels": [], "categories": {}}
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        lbls = json.load(f)
    cats: Dict[str, str] = {}
    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as f:
            cats = json.load(f).get("label_categories", {})
    return {"labels": lbls, "categories": cats}


@app.websocket("/ws/recognize")
async def ws_recognize(ws: WebSocket):
    await ws.accept()
    from concurrent.futures import ThreadPoolExecutor

    # Pin MediaPipe Holistic to ONE dedicated thread per connection — exact match to app_standalone.py!
    loop = asyncio.get_running_loop()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="isl-ws")
    coach = VisualGuidanceCoach()
    local_tts = _get_local_tts()

    def _create_recognizer():
        return SignRecognizer(
            conf_threshold=CONF_THRESHOLD,
            cooldown_sec=COOLDOWN_SECONDS,
            ort_threads=4,
            preprocess_mode="normal",
        )

    try:
        recognizer = await loop.run_in_executor(worker, _create_recognizer)
    except FileNotFoundError as e:
        worker.shutdown(wait=False)
        await ws.send_json({"error": str(e)})
        await ws.close(code=1011)
        return

    await ws.send_json({
        "type": "ready",
        "num_classes": len(recognizer.labels),
        "architecture": recognizer.meta.get("architecture"),
        "threshold": recognizer.conf_threshold,
        "server_tts": local_tts.available,
    })

    def _process_one(bgr_frame: np.ndarray) -> dict:
        ev, mp_res = recognizer.process_frame(bgr_frame)
        tip = coach.update(bgr_frame, mp_res, ev.state, ev.emitted_label)
        payload = ev.to_dict()
        payload["type"] = "prediction"
        payload["landmarks"] = serialize_overlay(mp_res)
        if tip:
            payload["guidance"] = tip
        return payload

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            frame = None
            if msg.get("bytes") is not None:
                frame = _decode_jpeg(msg["bytes"])
            elif msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                cmd = data.get("cmd")
                if cmd == "clear":
                    recognizer.clear_transcript()
                    coach.reset()
                    await ws.send_json({"type": "ack", "cmd": "clear", "sentence": "", "transcript": []})
                    continue
                if cmd == "undo":
                    recognizer.undo_last()
                    await ws.send_json({
                        "type": "ack",
                        "cmd": "undo",
                        "sentence": " ".join(str(t["label"]) for t in recognizer.transcript[-20:]),
                        "transcript": recognizer.transcript[-30:],
                    })
                    continue
                if cmd == "reset":
                    await loop.run_in_executor(worker, recognizer.reset_stream)
                    coach.reset()
                    await ws.send_json({"type": "ack", "cmd": "reset"})
                    continue
                if cmd == "speak":
                    txt = str(data.get("text", "")).strip()
                    if txt and local_tts.available:
                        local_tts.speak_phrase(clear=False, override_text=txt)
                    continue
                if cmd == "stop_speak":
                    if local_tts.available:
                        local_tts.stop_speaking()
                    continue
                if cmd == "set_threshold":
                    val = float(data.get("value", CONF_THRESHOLD))
                    recognizer.conf_threshold = float(np.clip(val, 0.15, 0.95))
                    await ws.send_json({
                        "type": "ack",
                        "cmd": "set_threshold",
                        "threshold": recognizer.conf_threshold,
                    })
                    continue
                if cmd == "set_preprocess":
                    mode = str(data.get("value", "normal"))
                    active_mode = await loop.run_in_executor(worker, recognizer.set_preprocess_mode, mode)
                    await ws.send_json({
                        "type": "ack",
                        "cmd": "set_preprocess",
                        "preprocess_mode": active_mode,
                    })
                    continue

                b64 = data.get("frame", "")
                if b64:
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    try:
                        frame = _decode_jpeg(base64.b64decode(b64))
                    except Exception:
                        frame = None

            if frame is None:
                continue

            payload = await loop.run_in_executor(worker, _process_one, frame)
            await ws.send_json(payload)

    except WebSocketDisconnect:
        pass
    finally:
        try:
            await loop.run_in_executor(worker, recognizer.close)
        except Exception:
            pass
        worker.shutdown(wait=False)


# ── Built-in Offline WebRTC Signaling Relay (for instant testing without XAMPP) ─
_SIGNAL_ROOMS: Dict[str, List[WebSocket]] = defaultdict(list)


@app.websocket("/ws/signal/{room_id}")
async def ws_signal(ws: WebSocket, room_id: str):
    await ws.accept()
    peers = _SIGNAL_ROOMS[room_id]
    peers.append(ws)
    # Notify existing peers that a newcomer joined
    for peer in list(peers):
        if peer is not ws:
            try:
                await peer.send_json({"type": "peer_joined", "count": len(peers)})
            except Exception:
                pass
    try:
        await ws.send_json({"type": "joined", "room_id": room_id, "peers": len(peers)})
        while True:
            msg = await ws.receive_text()
            for peer in list(peers):
                if peer is not ws:
                    try:
                        await peer.send_text(msg)
                    except Exception:
                        pass
    except WebSocketDisconnect:
        pass
    finally:
        if ws in peers:
            peers.remove(ws)
        if not peers:
            _SIGNAL_ROOMS.pop(room_id, None)


_WEB_DIR = Path(__file__).resolve().parent / "webrtc_php"
if _WEB_DIR.exists():
    @app.get("/")
    async def web_index():
        return FileResponse(_WEB_DIR / "index.php", media_type="text/html; charset=utf-8")

    @app.get("/index.php")
    async def web_index_php():
        return FileResponse(_WEB_DIR / "index.php", media_type="text/html; charset=utf-8")

    app.mount("/", StaticFiles(directory=str(_WEB_DIR)), name="webrtc_static")

