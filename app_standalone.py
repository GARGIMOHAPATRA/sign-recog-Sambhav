"""Standalone 100% offline real-time ISL sign recognizer (OpenCV webcam UI).

Includes:
  - Background isolation + grayscale/edge preprocessing (toggleable live)
  - Offline Text-to-Speech (Windows SAPI5 / pyttsx3) with dedup, sentence mode & Stop control

Controls:
  q / ESC : quit
  c       : clear transcript & phrase buffer
  u       : undo last recognized sign
  r       : reset rolling buffer
  m       : toggle mirror preview (inference runs on unmirrored frame by default)
  b       : cycle vision mode (bg_isolate -> gray_edge -> edge_view -> normal)
  t       : toggle Speech (TTS) ON/OFF
  f       : toggle Word vs Sentence-level speech mode
  p       : speak current phrase/sentence now
  s       : stop speech immediately
"""

from __future__ import annotations

import argparse
import time

import cv2

from config import CONF_THRESHOLD, COOLDOWN_SECONDS
from assistant_guide import VisualGuidanceCoach
from engine import SignRecognizer
from preprocessing import VALID_MODES
from tts_engine import OfflineTTSEngine


def draw_hud(frame, ev, fps: float, tts: OfflineTTSEngine, show_top3: bool = True, tip_text: str = "") -> None:
    h, w = frame.shape[:2]

    # Top status bar
    cv2.rectangle(frame, (0, 0), (w, 76), (18, 22, 30), -1)
    state_color = {
        "idle": (150, 160, 175),
        "signing": (0, 200, 255),
        "detected": (60, 220, 110),
    }.get(ev.state, (200, 200, 200))

    tts_tag = f"TTS:{'ON' if tts.enabled else 'OFF'}({'SENT' if tts.sentence_mode else 'WORD'})"
    if ev.state == "idle":
        label_txt = "Raise hands to sign..."
        status_txt = f"READY | {fps:4.1f} FPS | MODE:{ev.preprocess_mode} | {tts_tag}"
    elif ev.state == "detected":
        label_txt = ev.current_label.replace("_", " ").upper()
        status_txt = f"DETECTED | {fps:4.1f} FPS | MODE:{ev.preprocess_mode} | {tts_tag}"
    else:
        label_txt = "Recognizing..."
        status_txt = f"SIGNING | {fps:4.1f} FPS | MODE:{ev.preprocess_mode} | {tts_tag}"

    cv2.putText(frame, label_txt, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        status_txt,
        (16, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 220, 230),
        1,
        cv2.LINE_AA,
    )

    # Clean visual confidence bar (green when locked, amber while signing, empty when idle)
    bar_fill = 0.0 if ev.state == "idle" else (1.0 if ev.state == "detected" else min(0.85, max(0.15, ev.confidence)))
    bar_w = int(bar_fill * 180)
    bx, by = w - 200, 22
    cv2.rectangle(frame, (bx, by), (bx + 180, by + 16), (55, 62, 74), -1)
    cv2.rectangle(frame, (bx, by), (bx + bar_w, by + 16), state_color, -1)

    # Top-3 candidates badge
    if show_top3 and ev.top_k:
        y0 = 100
        for i, item in enumerate(ev.top_k):
            txt = f"{i+1}. {item['label']} ({item['prob']*100:.0f}%)"
            cv2.putText(frame, txt, (w - 240, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 250), 1, cv2.LINE_AA)

    # Helpful coaching tip banner when guidance fires
    if tip_text:
        cv2.putText(frame, tip_text, (16, h - 82), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 255), 1, cv2.LINE_AA)

    # Bottom live transcript bar
    cv2.rectangle(frame, (0, h - 72), (w, h), (18, 22, 30), -1)
    sentence = " ".join(str(t["label"]) for t in ev.transcript[-14:])
    if not sentence:
        sentence = "Continuous transcript will appear here..."
    cv2.putText(frame, sentence, (16, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "[B] Mode  [T] TTS  [F] Word/Sent  [P] Speak  [S] Stop  [C] Clear  [U] Undo  [R] Reset  [M] Mirror  [Q] Quit",
        (16, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (160, 170, 185),
        1,
        cv2.LINE_AA,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--cooldown", type=float, default=COOLDOWN_SECONDS)
    parser.add_argument("--mode", choices=VALID_MODES, default="normal",
                        help="Preprocessing mode: normal (default, fastest/best) | bg_isolate | gray_edge | edge_view")
    parser.add_argument("--no-tts", action="store_true", help="Start with speech muted")
    parser.add_argument("--sentence-tts", action="store_true", help="Speak complete phrases after a pause")
    parser.add_argument("--no-draw", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    rec = SignRecognizer(
        conf_threshold=args.threshold,
        cooldown_sec=args.cooldown,
        preprocess_mode=args.mode,
    )
    tts = OfflineTTSEngine(
        enabled=not args.no_tts,
        sentence_mode=args.sentence_tts,
        phrase_pause_sec=2.0,
        repeat_cooldown_sec=2.5,
    )
    coach = VisualGuidanceCoach()
    tts.wait_ready(timeout=2.0)
    print(
        f"Loaded offline ISL model: {len(rec.labels)} classes ({rec.meta.get('architecture', '?')}) | "
        f"mode={args.mode} | threshold={int(args.threshold*100)}% | offline_tts={'READY' if tts.available else 'UNAVAILABLE'}"
    )

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        tts.close()
        rec.close()
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    mirror_display = True
    prev_t = time.perf_counter()
    fps = 0.0
    tip_text = ""
    tip_until = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            # Run inference on unmirrored frame so left/right handedness matches training
            ev, mp_res = rec.process_frame(frame)
            if ev.emitted_label:
                print(f"[SIGN] {ev.emitted_label} ({ev.confidence*100:.1f}%)")
                tip_text = ""
                spoken = tts.on_sign_emitted(ev.emitted_label)
                if spoken:
                    print(f"[TTS]  {spoken}")

            tip = coach.update(frame, mp_res, ev.state, ev.emitted_label)
            if tip:
                tip_text = tip["text"]
                tip_until = time.time() + 4.5
                print(f"[GUIDE] {tip_text}")
                if tts.enabled:
                    tts.speak_phrase(clear=False, override_text=tip_text)
            elif tip_text and time.time() > tip_until:
                tip_text = ""

            phrase_spoken = tts.tick()
            if phrase_spoken:
                print(f"[TTS-SENTENCE] {phrase_spoken}")

            mode = rec.preprocessor.cfg.mode
            if mode == "edge_view":
                disp = rec.preprocessor.render_edge_preview(frame)
            elif mode == "bg_isolate":
                disp = rec.preprocessor.suppress_background(frame)
            elif mode == "gray_edge":
                disp = rec.preprocessor.process_for_holistic(frame)
            else:
                disp = frame.copy()

            if not args.no_draw:
                rec.draw_landmarks(disp, mp_res)
            if mirror_display:
                disp = cv2.flip(disp, 1)

            now_t = time.perf_counter()
            dt = now_t - prev_t
            prev_t = now_t
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            draw_hud(disp, ev, fps, tts, tip_text=tip_text)
            cv2.imshow("ISL Real-Time Sign Recognition (Offline)", disp)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                rec.clear_transcript()
                tts.clear_phrase()
                print("[Transcript cleared]")
            elif key == ord("u"):
                rec.undo_last()
            elif key == ord("r"):
                rec.reset_stream()
                tts.clear_phrase()
                print("[Buffer reset]")
            elif key == ord("m"):
                mirror_display = not mirror_display
            elif key == ord("b"):
                new_mode = rec.cycle_preprocess_mode()
                print(f"[Preprocess mode -> {new_mode}]")
            elif key == ord("t"):
                on = tts.toggle_enabled()
                print(f"[TTS -> {'ON' if on else 'OFF'}]")
            elif key == ord("f"):
                sm = tts.toggle_sentence_mode()
                print(f"[TTS mode -> {'SENTENCE' if sm else 'WORD'}]")
            elif key == ord("p"):
                full = " ".join(str(t["label"]) for t in ev.transcript[-20:])
                spoken = tts.speak_phrase(clear=True, override_text=full or None)
                if spoken:
                    print(f"[TTS-MANUAL] {spoken}")
            elif key == ord("s"):
                tts.stop_speaking()
                print("[TTS stopped]")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tts.close()
        rec.close()


if __name__ == "__main__":
    main()
