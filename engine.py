"""Shared offline real-time ISL SignRecognizer engine powered by MediaPipe Holistic + ONNX Runtime.

Used identically by:
  - app_standalone.py  (local OpenCV webcam app, 100% offline)
  - server_ws.py       (local FastAPI WebSocket server for WebRTC + PHP/XAMPP)
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from config import (
    CONF_THRESHOLD,
    COOLDOWN_SECONDS,
    INFER_BUFFER_FRAMES,
    INFER_STRIDE_FRAMES,
    LABELS_PATH,
    MAX_IDLE_SECONDS,
    META_PATH,
    MODEL_ONNX_PATH,
    MOTION_ENERGY_THRESHOLD,
    MP_MIN_DET_CONF,
    MP_MIN_TRACK_CONF,
    MP_MODEL_COMPLEXITY,
    SEQ_LEN,
    SMOOTH_WINDOW,
)
from features import (
    NormalizationState,
    add_velocity_features,
    compute_motion_energy,
    extract_frame_features,
    hands_present_ratio,
    interpolate_short_gaps,
    resample_sequence,
)
from preprocessing import FramePreprocessor, PreprocessConfig, VALID_MODES


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.maximum(np.sum(ex), 1e-8)


@dataclass
class RecognitionEvent:
    """Result returned for every processed video frame."""

    state: str = "idle"                     # "idle" | "signing" | "detected"
    current_label: str = ""
    confidence: float = 0.0
    emitted_label: Optional[str] = None     # Non-null only on the frame a new sign locks in
    top_k: List[Dict[str, float]] = field(default_factory=list)
    transcript: List[Dict[str, object]] = field(default_factory=list)
    hands_ratio: float = 0.0
    motion_energy: float = 0.0
    infer_ms: float = 0.0
    buffer_fill: float = 0.0
    preprocess_mode: str = "bg_isolate"

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "current_label": self.current_label,
            "confidence": round(float(self.confidence), 3),
            "emitted_label": self.emitted_label,
            "top_k": [
                {"label": k["label"], "prob": round(float(k["prob"]), 3)}
                for k in self.top_k
            ],
            "transcript": list(self.transcript[-30:]),
            "sentence": " ".join(str(t["label"]) for t in self.transcript[-20:]),
            "hands_ratio": round(float(self.hands_ratio), 2),
            "motion_energy": round(float(self.motion_energy), 4),
            "infer_ms": round(float(self.infer_ms), 2),
            "buffer_fill": round(float(self.buffer_fill), 2),
            "preprocess_mode": self.preprocess_mode,
        }


class SignRecognizer:
    """Stateful streaming recognizer for continuous real-time ISL signing."""

    def __init__(
        self,
        model_path: Path = MODEL_ONNX_PATH,
        labels_path: Path = LABELS_PATH,
        meta_path: Path = META_PATH,
        conf_threshold: float = CONF_THRESHOLD,
        smooth_window: int = SMOOTH_WINDOW,
        infer_stride: int = INFER_STRIDE_FRAMES,
        cooldown_sec: float = COOLDOWN_SECONDS,
        motion_threshold: float = MOTION_ENERGY_THRESHOLD,
        max_width: int = 640,
        complexity: int = MP_MODEL_COMPLEXITY,
        ort_threads: int = 4,
        preprocess_mode: str = "normal",
    ):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"ONNX model not found at {model_path}. Run train.py first!"
            )

        with open(labels_path, "r", encoding="utf-8") as f:
            self.labels: List[str] = json.load(f)
        self.meta: dict = {}
        if Path(meta_path).exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)

        self.seq_len = int(self.meta.get("seq_len", SEQ_LEN))
        self.conf_threshold = float(conf_threshold)
        self.smooth_window = max(1, int(smooth_window))
        self.infer_stride = max(1, int(infer_stride))
        self.cooldown_sec = float(cooldown_sec)
        self.motion_threshold = float(motion_threshold)
        self.max_width = int(max_width)
        self._complexity = complexity
        self.preprocessor = FramePreprocessor(PreprocessConfig(mode=preprocess_mode))

        # ONNX Runtime session (100% offline CPU)
        so = ort.SessionOptions()
        so.intra_op_num_threads = ort_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        # MediaPipe Holistic (runs fully offline via bundled TFLite models)
        # Keep enable_segmentation=False in "normal" mode for maximum speed & exact training match!
        import mediapipe as mp

        self.mp_holistic = mp.solutions.holistic
        self.mp_draw = mp.solutions.drawing_utils
        self._seg_enabled = preprocess_mode != "normal"
        self.holistic = self._build_holistic(self._seg_enabled)

        # Streaming state
        self.norm_state = NormalizationState()
        self.buffer: Deque[np.ndarray] = deque(maxlen=INFER_BUFFER_FRAMES)
        self.prob_hist: Deque[np.ndarray] = deque(maxlen=self.smooth_window)
        self.frame_idx = 0
        self.last_emit_label: Optional[str] = None
        self.last_emit_time = 0.0
        self.last_active_time = 0.0
        self._cand_label: str = ""
        self._cand_streak: int = 0
        self.transcript: List[Dict[str, object]] = []
        self.last_event = RecognitionEvent(preprocess_mode=self.preprocessor.cfg.mode)

    def _build_holistic(self, enable_seg: bool):
        return self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=self._complexity,
            smooth_landmarks=True,
            enable_segmentation=enable_seg,
            smooth_segmentation=enable_seg,
            refine_face_landmarks=False,
            min_detection_confidence=MP_MIN_DET_CONF,
            min_tracking_confidence=MP_MIN_TRACK_CONF,
        )

    def set_preprocess_mode(self, mode: str) -> str:
        active = self.preprocessor.set_mode(mode)
        need_seg = active != "normal"
        if need_seg != self._seg_enabled:
            try:
                self.holistic.close()
            except Exception:
                pass
            self._seg_enabled = need_seg
            self.preprocessor.reset()
            self.holistic = self._build_holistic(need_seg)
        return active

    def cycle_preprocess_mode(self) -> str:
        cur = self.preprocessor.cfg.mode
        idx = VALID_MODES.index(cur) if cur in VALID_MODES else 0
        return self.set_preprocess_mode(VALID_MODES[(idx + 1) % len(VALID_MODES)])

    def reset_stream(self) -> None:
        self.norm_state.reset()
        self.preprocessor.reset()
        self.buffer.clear()
        self.prob_hist.clear()
        self.frame_idx = 0
        self.last_emit_label = None
        self.last_emit_time = 0.0
        self.last_active_time = 0.0
        self._cand_label = ""
        self._cand_streak = 0
        self.last_event = RecognitionEvent(preprocess_mode=self.preprocessor.cfg.mode)

    def clear_transcript(self) -> None:
        self.transcript.clear()
        self.last_emit_label = None
        self.last_emit_time = 0.0
        self._cand_label = ""
        self._cand_streak = 0

    def undo_last(self) -> None:
        if self.transcript:
            self.transcript.pop()

    def close(self) -> None:
        try:
            self.holistic.close()
        except Exception:
            pass

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp: Optional[float] = None
    ) -> Tuple[RecognitionEvent, object]:
        """Process one BGR frame and return (RecognitionEvent, mediapipe_results)."""
        now = time.time() if timestamp is None else float(timestamp)
        h, w = frame_bgr.shape[:2]
        if w > self.max_width:
            new_h = max(2, int(round(h * (self.max_width / w))))
            work = cv2.resize(frame_bgr, (self.max_width, new_h), interpolation=cv2.INTER_AREA)
        else:
            work = frame_bgr

        proc_bgr = self.preprocessor.process_for_holistic(work)
        rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.holistic.process(rgb)
        if self._seg_enabled:
            self.preprocessor.update_segmentation_mask(results)

        feat = extract_frame_features(results, self.norm_state)
        self.buffer.append(feat)
        self.frame_idx += 1

        # Immediate hands-present check on last 3 frames -> zero ghost signs when hands are lowered!
        cur_hands = hands_present_ratio(np.stack(list(self.buffer)[-3:], axis=0), last_n=3)
        if cur_hands < 0.34 or len(self.buffer) < 12:
            if now - self.last_active_time > 0.45:
                self.prob_hist.clear()
                self._cand_label = ""
                self._cand_streak = 0
            if now - self.last_active_time > MAX_IDLE_SECONDS:
                self.last_emit_label = None
            ev = RecognitionEvent(
                state="idle",
                current_label="",
                confidence=0.0,
                emitted_label=None,
                top_k=[],
                hands_ratio=cur_hands,
                buffer_fill=min(1.0, len(self.buffer) / float(self.seq_len)),
                transcript=list(self.transcript[-30:]),
                preprocess_mode=self.preprocessor.cfg.mode,
            )
            self.last_event = ev
            return ev, results

        # Reuse previous prediction between stride frames for smooth FPS
        if self.frame_idx % self.infer_stride != 0:
            ev = RecognitionEvent(**self.last_event.__dict__)
            ev.emitted_label = None
            ev.hands_ratio = cur_hands
            ev.transcript = list(self.transcript[-30:])
            ev.preprocess_mode = self.preprocessor.cfg.mode
            return ev, results

        seq = np.stack(self.buffer, axis=0).astype(np.float32)
        h_ratio = cur_hands
        motion_e = compute_motion_energy(seq)
        buf_fill = min(1.0, len(self.buffer) / float(self.seq_len))

        ev = RecognitionEvent(
            hands_ratio=h_ratio,
            motion_energy=motion_e,
            buffer_fill=buf_fill,
            transcript=list(self.transcript[-30:]),
            preprocess_mode=self.preprocessor.cfg.mode,
        )

        self.last_active_time = now

        # Gate 2: Run ONNX on interpolated, resampled, velocity-augmented rolling window
        seq_clean = interpolate_short_gaps(seq)
        seq_res = resample_sequence(seq_clean, self.seq_len)
        seq_vel = add_velocity_features(seq_res)
        inp = np.expand_dims(seq_vel, axis=0).astype(np.float32)

        t0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: inp})[0][0]
        ev.infer_ms = 1000.0 * (time.perf_counter() - t0)

        probs = _softmax(logits)
        self.prob_hist.append(probs)
        avg_probs = np.mean(self.prob_hist, axis=0)

        top_idx = np.argsort(-avg_probs)[:3]
        best_i = int(top_idx[0])
        best_label = self.labels[best_i]
        best_prob = float(avg_probs[best_i])

        # Track consecutive consistency so low threshold (0.35) speaks real signs without 1-frame noise
        if best_label == self._cand_label:
            self._cand_streak += 1
        else:
            self._cand_label = best_label
            self._cand_streak = 1

        ev.current_label = best_label
        ev.confidence = best_prob
        ev.top_k = [
            {"label": self.labels[int(i)], "prob": float(avg_probs[int(i)])}
            for i in top_idx
        ]

        # Lock & emit immediately if confident (>= max(0.50, thr)) OR consistent 2 hits >= thr (0.35)
        is_ready = best_prob >= self.conf_threshold and (
            self._cand_streak >= 2 or best_prob >= max(0.50, self.conf_threshold)
        )
        if is_ready:
            ev.state = "detected"
            same_as_last = best_label == self.last_emit_label
            cooled_down = (now - self.last_emit_time) >= self.cooldown_sec
            if (not same_as_last and (now - self.last_emit_time) >= 0.40) or (
                same_as_last and cooled_down and motion_e >= self.motion_threshold
            ):
                ev.emitted_label = best_label
                self.last_emit_label = best_label
                self.last_emit_time = now
                self.transcript.append({
                    "label": best_label,
                    "prob": round(best_prob, 3),
                    "ts": round(now, 2),
                })
                ev.transcript = list(self.transcript[-30:])
        else:
            ev.state = "signing"

        self.last_event = ev
        return ev, results

    def draw_landmarks(self, frame_bgr: np.ndarray, results) -> np.ndarray:
        """Draw crisp upper-body pose & both left/right hand skeletons clearly on screen."""
        if results is None:
            return frame_bgr
        h, w = frame_bgr.shape[:2]

        # Upper-body pose skeleton (shoulders, elbows, wrists, torso) in bright cyan-blue
        if results.pose_landmarks:
            pts = results.pose_landmarks.landmark
            pose_edges = [
                (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                (11, 23), (12, 24), (23, 24),
            ]
            for a, b in pose_edges:
                pa, pb = pts[a], pts[b]
                if getattr(pa, "visibility", 1.0) > 0.35 and getattr(pb, "visibility", 1.0) > 0.35:
                    cv2.line(
                        frame_bgr,
                        (int(pa.x * w), int(pa.y * h)),
                        (int(pb.x * w), int(pb.y * h)),
                        (255, 190, 60),
                        2,
                        cv2.LINE_AA,
                    )

        lh_pt_spec = self.mp_draw.DrawingSpec(color=(60, 240, 120), thickness=2, circle_radius=3)
        lh_ln_spec = self.mp_draw.DrawingSpec(color=(220, 255, 220), thickness=2, circle_radius=2)
        rh_pt_spec = self.mp_draw.DrawingSpec(color=(60, 140, 255), thickness=2, circle_radius=3)
        rh_ln_spec = self.mp_draw.DrawingSpec(color=(220, 235, 255), thickness=2, circle_radius=2)

        if results.left_hand_landmarks:
            self.mp_draw.draw_landmarks(
                frame_bgr, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS,
                lh_pt_spec, lh_ln_spec,
            )
        if results.right_hand_landmarks:
            self.mp_draw.draw_landmarks(
                frame_bgr, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS,
                rh_pt_spec, rh_ln_spec,
            )
        return frame_bgr


def serialize_overlay(results) -> dict:
    """Return compact normalized coordinates for live WebRTC canvas landmark rendering."""
    if results is None:
        return {"pose": None, "lh": None, "rh": None, "face": False}

    def _pts(lms, indices=None):
        if not lms:
            return None
        arr = lms.landmark
        if indices is not None:
            return [[round(arr[i].x, 3), round(arr[i].y, 3)] for i in indices]
        return [[round(p.x, 3), round(p.y, 3)] for p in arr]

    return {
        "pose": _pts(results.pose_landmarks, (11, 12, 13, 14, 15, 16, 23, 24)),
        "lh": _pts(results.left_hand_landmarks),
        "rh": _pts(results.right_hand_landmarks),
        "face": bool(results.face_landmarks),
    }
