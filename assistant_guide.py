"""Intelligent, non-spammy visual coaching assistant for ISL sign recognition.

Only speaks when there is a genuine, verified visual issue (severe lighting,
person missing, face hidden during signing, or prolonged unrecognized signing).
Never interrupts normal 2-3 second signing, never says 'inside the box', and
never mentions background clutter unless the camera actually measures clutter.
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class VisualGuidanceCoach:
    """Context-aware, judge-safe guidance engine with generous cooldowns."""

    def __init__(
        self,
        global_cooldown_sec: float = 18.0,
        per_tip_cooldown_sec: float = 35.0,
        out_of_frame_delay_sec: float = 6.0,
        unrecognized_delay_sec: float = 8.5,
        check_every_n_frames: int = 5,
    ):
        self.global_cooldown_sec = float(global_cooldown_sec)
        self.per_tip_cooldown_sec = float(per_tip_cooldown_sec)
        self.out_of_frame_delay_sec = float(out_of_frame_delay_sec)
        self.unrecognized_delay_sec = float(unrecognized_delay_sec)
        self.check_every_n_frames = max(1, int(check_every_n_frames))

        self._frame_count = 0
        self._last_any_tip_time = time.time()  # Never bark immediately on app launch
        self._last_tip_times: Dict[str, float] = {}
        self._last_person_time = time.time()
        self._last_face_time = time.time()
        self._signing_since: Optional[float] = None
        self._cached_luma = 120.0
        self._cached_edge_density = 0.05
        self.current_tip_text = ""

    def reset(self) -> None:
        now = time.time()
        self._last_any_tip_time = now
        self._last_person_time = now
        self._last_face_time = now
        self._signing_since = None
        self.current_tip_text = ""

    def on_sign_emitted(self, timestamp: Optional[float] = None) -> None:
        self._signing_since = None
        self.current_tip_text = ""

    def _measure_scene(self, frame_bgr: np.ndarray) -> Tuple[float, float]:
        """Measure overall brightness and edge-based background clutter density."""
        small = cv2.resize(frame_bgr, (96, 72), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        luma = float(gray.mean())
        # Measure clutter on left/right outer strips (away from center signer)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 140)
        outer = np.concatenate([edges[:, :20], edges[:, -20:]], axis=1)
        clutter = float((outer > 0).mean())
        return luma, clutter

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
        """Return {code, text} only when a genuine, verified issue persists."""
        now = time.time() if timestamp is None else float(timestamp)
        self._frame_count += 1

        if emitted_label:
            self.on_sign_emitted(now)
            return None

        if self._frame_count % self.check_every_n_frames == 0:
            self._cached_luma, self._cached_edge_density = self._measure_scene(frame_bgr)

        has_pose = bool(mp_results and mp_results.pose_landmarks)
        has_face = bool(mp_results and mp_results.face_landmarks)
        has_hand = bool(
            mp_results and (mp_results.left_hand_landmarks or mp_results.right_hand_landmarks)
        )

        if has_pose or has_hand:
            self._last_person_time = now
        if has_face:
            self._last_face_time = now

        if state == "signing" and has_hand:
            if self._signing_since is None:
                self._signing_since = now
        else:
            self._signing_since = None

        # Only speak for truly severe lighting issues (never false-alarm normal rooms)
        if self._cached_luma < 38.0:
            if self._can_emit("low_light", now):
                return self._emit("low_light", "The lighting is a bit dim. More light will help me read clearly.", now)
            return None
        if self._cached_luma > 238.0:
            if self._can_emit("high_light", now):
                return self._emit("high_light", "There is strong glare behind you. Facing softer light will help.", now)
            return None

        # Person genuinely absent for a long time (never trigger if hands/pose are visible!)
        if not has_pose and not has_hand and (now - self._last_person_time) > self.out_of_frame_delay_sec:
            if self._can_emit("no_person", now):
                return self._emit("no_person", "I cannot see you right now. Please move into view.", now)
            return None

        # Face genuinely missing while hands are actively signing
        if has_hand and has_pose and not has_face and (now - self._last_face_time) > 5.0:
            if self._can_emit("no_face", now):
                return self._emit("no_face", "Please keep your face visible while signing.", now)
            return None

        # Prolonged active signing with zero recognition (>8.5s) — never nags normal 2-3s signs!
        if self._signing_since is not None and (now - self._signing_since) > self.unrecognized_delay_sec:
            if self._can_emit("unclear_sign", now):
                self._signing_since = now
                if self._cached_edge_density > 0.16:
                    # Background edges are genuinely busy/cluttered
                    return self._emit(
                        "unclear_sign",
                        "The background looks a little busy. Please repeat the sign slowly.",
                        now,
                    )
                # Background is clear — do NOT falsely blame the background!
                return self._emit(
                    "unclear_sign",
                    "Sorry, I did not catch that. Please repeat the sign slightly slower.",
                    now,
                )
            return None

        return None
