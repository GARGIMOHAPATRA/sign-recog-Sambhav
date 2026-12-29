"""Lightweight real-time visual coaching assistant for ISL sign recognition.

Checks frame lighting, framing (pose/face/hands), and recognition stalls, then
emits concise, rate-limited voice/UI reminders so users get helpful guidance
instead of silence when recognition cannot lock onto a sign.

Zero impact on model weights, feature extraction, or landmark accuracy.
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class VisualGuidanceCoach:
    """Analyzes live camera frames & recognition state to emit helpful, non-spammy tips."""

    def __init__(
        self,
        global_cooldown_sec: float = 7.0,
        per_tip_cooldown_sec: float = 12.0,
        no_hand_delay_sec: float = 5.5,
        unrecognized_delay_sec: float = 4.0,
        check_every_n_frames: int = 4,
    ):
        self.global_cooldown_sec = float(global_cooldown_sec)
        self.per_tip_cooldown_sec = float(per_tip_cooldown_sec)
        self.no_hand_delay_sec = float(no_hand_delay_sec)
        self.unrecognized_delay_sec = float(unrecognized_delay_sec)
        self.check_every_n_frames = max(1, int(check_every_n_frames))

        self._frame_count = 0
        self._last_any_tip_time = 0.0
        self._last_tip_times: Dict[str, float] = {}
        self._last_hand_seen_time = time.time()
        self._last_emit_time = time.time()
        self._signing_since: Optional[float] = None
        self._cached_luma = 120.0
        self._cached_bg_contrast = 50.0
        self.current_tip_text = ""

    def reset(self) -> None:
        now = time.time()
        self._last_hand_seen_time = now
        self._last_emit_time = now
        self._signing_since = None
        self.current_tip_text = ""

    def on_sign_emitted(self, timestamp: Optional[float] = None) -> None:
        now = time.time() if timestamp is None else float(timestamp)
        self._last_emit_time = now
        self._signing_since = None
        self.current_tip_text = ""

    def _measure_frame(self, frame_bgr: np.ndarray) -> Tuple[float, float]:
        """Compute fast mean luminance and contrast on a tiny 80x60 thumbnail."""
        small = cv2.resize(frame_bgr, (80, 60), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()), float(gray.std())

    def _can_emit(self, key: str, now: float) -> bool:
        if (now - self._last_any_tip_time) < self.global_cooldown_sec:
            return False
        if (now - self._last_tip_times.get(key, 0.0)) < self.per_tip_cooldown_sec:
            return False
        return True

    def _emit(self, key: str, msg: str, now: float) -> Dict[str, str]:
        self._last_any_tip_time = now
        self._last_tip_times[key] = now
        self.current_tip_text = msg
        return {"code": key, "text": msg}

    def update(
        self,
        frame_bgr: np.ndarray,
        mp_results,
        state: str,
        emitted_label: Optional[str],
        timestamp: Optional[float] = None,
    ) -> Optional[Dict[str, str]]:
        """Evaluate current frame/state. Returns {code, text} only when a new spoken tip fires."""
        now = time.time() if timestamp is None else float(timestamp)
        self._frame_count += 1

        if emitted_label:
            self.on_sign_emitted(now)
            return None

        # Only compute brightness thumbnail every few frames (virtually 0 ms CPU cost)
        if self._frame_count % self.check_every_n_frames == 0:
            self._cached_luma, self._cached_bg_contrast = self._measure_frame(frame_bgr)

        has_pose = bool(mp_results and mp_results.pose_landmarks)
        has_face = bool(mp_results and mp_results.face_landmarks)
        has_hand = bool(
            mp_results and (mp_results.left_hand_landmarks or mp_results.right_hand_landmarks)
        )

        if has_hand:
            self._last_hand_seen_time = now
        if state == "signing":
            if self._signing_since is None:
                self._signing_since = now
        else:
            self._signing_since = None

        # Priority 1: Severe lighting problems
        if self._cached_luma < 50.0:
            if self._can_emit("low_light", now):
                return self._emit("low_light", "Lighting is low. Please move to a brighter area.", now)
            return None
        if self._cached_luma > 225.0:
            if self._can_emit("high_light", now):
                return self._emit("high_light", "Lighting is too bright. Please avoid direct glare.", now)
            return None

        # Priority 2: Framing problems
        if not has_pose:
            if (now - self._last_hand_seen_time) > 2.5 and self._can_emit("no_person", now):
                return self._emit("no_person", "I cannot see you clearly. Please step into the camera frame.", now)
            return None

        if not has_face and (now - self._last_emit_time) > 3.0:
            if self._can_emit("no_face", now):
                return self._emit("no_face", "Please keep your face clearly visible in the camera.", now)
            return None

        # Priority 3: Signing actively, but recognition couldn't lock in time
        if self._signing_since is not None and (now - self._signing_since) > self.unrecognized_delay_sec:
            if self._can_emit("unclear_sign", now):
                msg = (
                    "Could not recognize clearly. Please show the sign properly with a plain background."
                    if self._cached_bg_contrast > 72.0
                    else "Could not recognize clearly. Please show the sign slowly and hold it steady."
                )
                self._signing_since = now  # Reset timer before next nudge
                return self._emit("unclear_sign", msg, now)
            return None

        # Priority 4: Hands down / idle for a while
        if not has_hand and (now - self._last_hand_seen_time) > self.no_hand_delay_sec:
            if self._can_emit("raise_hands", now):
                return self._emit("raise_hands", "Please raise your hands inside the frame to show a sign.", now)
            return None

        return None
