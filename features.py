"""MediaPipe Holistic feature extraction, normalization, interpolation, and velocity features.

Used identically during offline dataset extraction AND live real-time inference
so there is zero train/serve skew.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import (
    BASE_FEAT_DIM,
    FACE_INDICES,
    MAX_INTERP_GAP,
    MODEL_FEAT_DIM,
    OFF_FACE,
    OFF_FACE_RATIOS,
    OFF_GEOM,
    OFF_LH_LOCAL,
    OFF_LH_TORSO,
    OFF_POSE,
    OFF_PRESENCE,
    OFF_RH_LOCAL,
    OFF_RH_TORSO,
    POSE_INDICES,
    SEQ_LEN,
    VEL_INDICES_END_A,
    VEL_INDICES_END_B,
    VEL_INDICES_START_B,
)

# MediaPipe Pose landmark indices used as anchors
_MP_NOSE = 0
_MP_L_SHOULDER = 11
_MP_R_SHOULDER = 12
_MP_L_WRIST = 15
_MP_R_WRIST = 16
_MP_L_MOUTH = 9
_MP_R_MOUTH = 10

# MediaPipe FaceMesh indices for expression ratios
_FM_L_EYE_OUT = 33
_FM_L_EYE_IN = 133
_FM_L_EYE_TOP1, _FM_L_EYE_TOP2 = 160, 158
_FM_L_EYE_BOT1, _FM_L_EYE_BOT2 = 153, 144

_FM_R_EYE_IN = 362
_FM_R_EYE_OUT = 263
_FM_R_EYE_TOP1, _FM_R_EYE_TOP2 = 385, 387
_FM_R_EYE_BOT1, _FM_R_EYE_BOT2 = 373, 380

_FM_L_BROW_MID = 105
_FM_L_BROW_IN = 107
_FM_R_BROW_MID = 334
_FM_R_BROW_IN = 336

_FM_LIP_OUT_L, _FM_LIP_OUT_R = 61, 291
_FM_LIP_IN_TOP, _FM_LIP_IN_BOT = 13, 14
_FM_LIP_IN_L, _FM_LIP_IN_R = 78, 308

_FM_NOSE_BRIDGE = 168
_FM_NOSE_TIP = 1
_FM_CHIN = 152
_FM_FOREHEAD = 10
_FM_L_CHEEK = 234
_FM_R_CHEEK = 454

_EPS = 1e-5
_COORD_CLIP = 6.0


def _lm_xyz(lm) -> np.ndarray:
    return np.array([lm.x, lm.y, lm.z], dtype=np.float32)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


@dataclass
class NormalizationState:
    """EMA fallback state for torso & face reference frames during brief dropouts."""

    torso_center: np.ndarray = field(
        default_factory=lambda: np.array([0.5, 0.55, 0.0], dtype=np.float32)
    )
    torso_scale: float = 0.25
    has_torso: bool = False

    face_center: np.ndarray = field(
        default_factory=lambda: np.array([0.5, 0.30, 0.0], dtype=np.float32)
    )
    face_scale: float = 0.08
    has_face: bool = False

    def reset(self) -> None:
        self.torso_center[:] = (0.5, 0.55, 0.0)
        self.torso_scale = 0.25
        self.has_torso = False
        self.face_center[:] = (0.5, 0.30, 0.0)
        self.face_scale = 0.08
        self.has_face = False


def extract_frame_features(results, state: Optional[NormalizationState] = None) -> np.ndarray:
    """Extract a 423-dim normalized feature vector from a MediaPipe Holistic result."""
    if state is None:
        state = NormalizationState()

    feat = np.zeros(BASE_FEAT_DIM, dtype=np.float32)

    pose_lms = results.pose_landmarks.landmark if results.pose_landmarks else None
    lh_lms = results.left_hand_landmarks.landmark if results.left_hand_landmarks else None
    rh_lms = results.right_hand_landmarks.landmark if results.right_hand_landmarks else None
    face_lms = results.face_landmarks.landmark if results.face_landmarks else None

    pose_present = 0.0
    lh_present = 1.0 if lh_lms is not None else 0.0
    rh_present = 1.0 if rh_lms is not None else 0.0
    face_present = 1.0 if face_lms is not None else 0.0

    # ── 1. Determine torso center & shoulder-width scale ─────────────────────
    if pose_lms is not None:
        ls = _lm_xyz(pose_lms[_MP_L_SHOULDER])
        rs = _lm_xyz(pose_lms[_MP_R_SHOULDER])
        ls_vis = float(getattr(pose_lms[_MP_L_SHOULDER], "visibility", 1.0))
        rs_vis = float(getattr(pose_lms[_MP_R_SHOULDER], "visibility", 1.0))
        raw_scale = float(np.linalg.norm((ls - rs)[:2]))

        if ls_vis > 0.3 and rs_vis > 0.3 and raw_scale > 0.04:
            raw_center = 0.5 * (ls + rs)
            if not state.has_torso:
                state.torso_center = raw_center
                state.torso_scale = raw_scale
                state.has_torso = True
            else:
                alpha = 0.35
                state.torso_center = (1.0 - alpha) * state.torso_center + alpha * raw_center
                state.torso_scale = (1.0 - alpha) * state.torso_scale + alpha * raw_scale
            pose_present = 1.0
        elif state.has_torso:
            pose_present = 0.5

    t_center = state.torso_center
    t_scale = max(state.torso_scale, 0.05)

    # ── 2. Upper-body pose (21 x 3 = 63) torso-normalized ────────────────────
    if pose_lms is not None:
        pose_arr = np.array([_lm_xyz(pose_lms[i]) for i in POSE_INDICES], dtype=np.float32)
        pose_norm = np.clip((pose_arr - t_center) / t_scale, -_COORD_CLIP, _COORD_CLIP)
        feat[OFF_POSE:OFF_LH_TORSO] = pose_norm.reshape(-1)

        nose_w = _lm_xyz(pose_lms[_MP_NOSE])
        ls_w = _lm_xyz(pose_lms[_MP_L_SHOULDER])
        rs_w = _lm_xyz(pose_lms[_MP_R_SHOULDER])
        chest_w = 0.5 * (ls_w + rs_w)
        mouth_w = 0.5 * (_lm_xyz(pose_lms[_MP_L_MOUTH]) + _lm_xyz(pose_lms[_MP_R_MOUTH]))
    else:
        nose_w = ls_w = rs_w = chest_w = mouth_w = None

    # Use face chin if face is available for an even sharper chin anchor
    if face_lms is not None:
        chin_w = _lm_xyz(face_lms[_FM_CHIN])
    elif mouth_w is not None:
        chin_w = mouth_w + np.array([0.0, 0.18 * t_scale, 0.0], dtype=np.float32)
    else:
        chin_w = None

    # ── 3. Left & Right hands: torso-relative (position) + palm-local (shape) ─
    def _encode_hand(lms, torso_off: int, local_off: int) -> np.ndarray:
        arr = np.array([_lm_xyz(lm) for lm in lms], dtype=np.float32)
        # Torso-relative: preserves exact location relative to face/chest/shoulders
        rel_torso = np.clip((arr - t_center) / t_scale, -_COORD_CLIP, _COORD_CLIP)
        feat[torso_off:torso_off + 63] = rel_torso.reshape(-1)

        # Wrist-centered, palm-size-scaled: pure finger articulation shape
        wrist = arr[0]
        palm_scale = float(np.linalg.norm((arr[9] - wrist)[:2]))
        if palm_scale < 0.015:
            palm_scale = float(np.linalg.norm((arr[5] - wrist)[:2]))
        if palm_scale < 0.01:
            palm_scale = 0.05
        rel_local = np.clip((arr[1:] - wrist) / palm_scale, -_COORD_CLIP, _COORD_CLIP)
        feat[local_off:local_off + 60] = rel_local.reshape(-1)
        return arr

    lh_arr = _encode_hand(lh_lms, OFF_LH_TORSO, OFF_LH_LOCAL) if lh_lms is not None else None
    rh_arr = _encode_hand(rh_lms, OFF_RH_TORSO, OFF_RH_LOCAL) if rh_lms is not None else None

    # ── 4. Facial expressions (43 x 2 = 86) + 10 explicit ratios/head-pose ───
    if face_lms is not None:
        f_bridge = _lm_xyz(face_lms[_FM_NOSE_BRIDGE])
        f_l_eye = _lm_xyz(face_lms[_FM_L_EYE_OUT])
        f_r_eye = _lm_xyz(face_lms[_FM_R_EYE_OUT])
        iod = float(np.linalg.norm((f_l_eye - f_r_eye)[:2]))

        if iod > 0.015:
            if not state.has_face:
                state.face_center = f_bridge
                state.face_scale = iod
                state.has_face = True
            else:
                alpha = 0.35
                state.face_center = (1.0 - alpha) * state.face_center + alpha * f_bridge
                state.face_scale = (1.0 - alpha) * state.face_scale + alpha * iod

        f_scale = max(state.face_scale, 0.02)
        f_center = f_bridge[:2] if iod > 0.015 else state.face_center[:2]

        face_xy = np.array([[face_lms[i].x, face_lms[i].y] for i in FACE_INDICES], dtype=np.float32)
        face_norm = np.clip((face_xy - f_center) / f_scale, -_COORD_CLIP, _COORD_CLIP)
        feat[OFF_FACE:OFF_FACE_RATIOS] = face_norm.reshape(-1)

        # Engineered non-manual marker ratios (invariant to distance & head shift)
        def _pt2(idx: int) -> np.ndarray:
            return np.array([face_lms[idx].x, face_lms[idx].y], dtype=np.float32)

        mouth_open = _dist(_pt2(_FM_LIP_IN_TOP), _pt2(_FM_LIP_IN_BOT))
        mouth_w_in = max(_dist(_pt2(_FM_LIP_IN_L), _pt2(_FM_LIP_IN_R)), _EPS)
        mouth_w_out = _dist(_pt2(_FM_LIP_OUT_L), _pt2(_FM_LIP_OUT_R))

        l_eye_h = 0.5 * (
            _dist(_pt2(_FM_L_EYE_TOP1), _pt2(_FM_L_EYE_BOT1))
            + _dist(_pt2(_FM_L_EYE_TOP2), _pt2(_FM_L_EYE_BOT2))
        )
        l_eye_w = max(_dist(_pt2(_FM_L_EYE_OUT), _pt2(_FM_L_EYE_IN)), _EPS)

        r_eye_h = 0.5 * (
            _dist(_pt2(_FM_R_EYE_TOP1), _pt2(_FM_R_EYE_BOT1))
            + _dist(_pt2(_FM_R_EYE_TOP2), _pt2(_FM_R_EYE_BOT2))
        )
        r_eye_w = max(_dist(_pt2(_FM_R_EYE_OUT), _pt2(_FM_R_EYE_IN)), _EPS)

        l_brow_raise = _dist(_pt2(_FM_L_BROW_MID), _pt2(_FM_L_EYE_TOP1)) / f_scale
        r_brow_raise = _dist(_pt2(_FM_R_BROW_MID), _pt2(_FM_R_EYE_TOP2)) / f_scale
        brow_furrow = _dist(_pt2(_FM_L_BROW_IN), _pt2(_FM_R_BROW_IN)) / f_scale

        # Head pose proxies (roll, yaw, pitch)
        eye_vec = _pt2(_FM_R_EYE_OUT) - _pt2(_FM_L_EYE_OUT)
        head_roll = float(np.arctan2(eye_vec[1], max(abs(eye_vec[0]), _EPS)))
        nose_tip = _pt2(_FM_NOSE_TIP)
        l_cheek = _pt2(_FM_L_CHEEK)
        r_cheek = _pt2(_FM_R_CHEEK)
        head_yaw = (_dist(nose_tip, l_cheek) - _dist(nose_tip, r_cheek)) / max(
            _dist(l_cheek, r_cheek), _EPS
        )
        forehead = _pt2(_FM_FOREHEAD)
        chin = _pt2(_FM_CHIN)
        face_h = max(_dist(forehead, chin), _EPS)
        head_pitch = (_dist(nose_tip, forehead) / face_h) - 0.55

        ratios = np.array([
            mouth_open / mouth_w_in,
            mouth_w_out / f_scale,
            l_eye_h / l_eye_w,
            r_eye_h / r_eye_w,
            l_brow_raise,
            r_brow_raise,
            brow_furrow,
            head_roll,
            head_yaw,
            head_pitch,
        ], dtype=np.float32)
        feat[OFF_FACE_RATIOS:OFF_GEOM] = np.clip(ratios, -_COORD_CLIP, _COORD_CLIP)

    # ── 5. Geometric inter-hand, hand-to-body, and pinch distances (14) ──────
    # Fall back to pose wrist if hand landmark is temporarily dropped
    lw_w = lh_arr[0] if lh_arr is not None else (
        _lm_xyz(pose_lms[_MP_L_WRIST]) if pose_lms is not None else None
    )
    rw_w = rh_arr[0] if rh_arr is not None else (
        _lm_xyz(pose_lms[_MP_R_WRIST]) if pose_lms is not None else None
    )

    g = np.zeros(14, dtype=np.float32)
    if lw_w is not None and rw_w is not None:
        g[0] = _dist(lw_w[:2], rw_w[:2]) / t_scale
    if lw_w is not None and nose_w is not None:
        g[1] = _dist(lw_w[:2], nose_w[:2]) / t_scale
    if lw_w is not None and chin_w is not None:
        g[2] = _dist(lw_w[:2], chin_w[:2]) / t_scale
    if lw_w is not None and chest_w is not None:
        g[3] = _dist(lw_w[:2], chest_w[:2]) / t_scale
    if lw_w is not None and ls_w is not None:
        g[4] = _dist(lw_w[:2], ls_w[:2]) / t_scale
    if lw_w is not None and rs_w is not None:
        g[5] = _dist(lw_w[:2], rs_w[:2]) / t_scale

    if rw_w is not None and nose_w is not None:
        g[6] = _dist(rw_w[:2], nose_w[:2]) / t_scale
    if rw_w is not None and chin_w is not None:
        g[7] = _dist(rw_w[:2], chin_w[:2]) / t_scale
    if rw_w is not None and chest_w is not None:
        g[8] = _dist(rw_w[:2], chest_w[:2]) / t_scale
    if rw_w is not None and ls_w is not None:
        g[9] = _dist(rw_w[:2], ls_w[:2]) / t_scale
    if rw_w is not None and rs_w is not None:
        g[10] = _dist(rw_w[:2], rs_w[:2]) / t_scale

    if lh_arr is not None and rh_arr is not None:
        g[11] = _dist(lh_arr[8, :2], rh_arr[8, :2]) / t_scale  # index tip to index tip
    if lh_arr is not None:
        p_s = max(_dist(lh_arr[0, :2], lh_arr[9, :2]), 0.015)
        g[12] = _dist(lh_arr[4, :2], lh_arr[8, :2]) / p_s      # left thumb-index pinch
    if rh_arr is not None:
        p_s = max(_dist(rh_arr[0, :2], rh_arr[9, :2]), 0.015)
        g[13] = _dist(rh_arr[4, :2], rh_arr[8, :2]) / p_s      # right thumb-index pinch

    feat[OFF_GEOM:OFF_PRESENCE] = np.clip(g, 0.0, _COORD_CLIP)

    # ── 6. Presence flags (4) ────────────────────────────────────────────────
    feat[OFF_PRESENCE:BASE_FEAT_DIM] = (pose_present, lh_present, rh_present, face_present)
    return feat


def interpolate_short_gaps(seq: np.ndarray, max_gap: int = MAX_INTERP_GAP) -> np.ndarray:
    """Linearly interpolate short MediaPipe dropouts instead of feeding hard zeros.

    seq: (T, BASE_FEAT_DIM) float32 array.
    """
    if len(seq) < 3:
        return seq

    out = seq.copy()
    T = out.shape[0]

    # Groups: (presence_col, [(start, end), ...])
    groups = [
        (OFF_PRESENCE + 0, [(OFF_POSE, OFF_LH_TORSO)]),
        (OFF_PRESENCE + 1, [(OFF_LH_TORSO, OFF_RH_TORSO), (OFF_LH_LOCAL, OFF_RH_LOCAL)]),
        (OFF_PRESENCE + 2, [(OFF_RH_TORSO, OFF_LH_LOCAL), (OFF_RH_LOCAL, OFF_FACE)]),
        (OFF_PRESENCE + 3, [(OFF_FACE, OFF_GEOM)]),
    ]

    for p_col, slices in groups:
        valid = out[:, p_col] > 0.25
        if valid.sum() < 2 or valid.all():
            continue

        valid_idx = np.flatnonzero(valid)
        for a, b in zip(valid_idx[:-1], valid_idx[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                weights = np.linspace(0.0, 1.0, gap + 2, dtype=np.float32)[1:-1, None]
                for s, e in slices:
                    out[a + 1:b, s:e] = (1.0 - weights) * out[a, s:e] + weights * out[b, s:e]
                # Mark as softly interpolated (0.5) so model still knows it was bridged
                out[a + 1:b, p_col] = 0.5

    return out


def trim_inactive_edges(seq: np.ndarray, pad_frames: int = 3) -> np.ndarray:
    """Trim leading/trailing frames where neither hand is detected, preserving short context."""
    if len(seq) <= 12:
        return seq

    lh_p = seq[:, OFF_PRESENCE + 1]
    rh_p = seq[:, OFF_PRESENCE + 2]
    active = (lh_p > 0.2) | (rh_p > 0.2)

    if not active.any():
        return seq

    idx = np.flatnonzero(active)
    start = max(0, int(idx[0]) - pad_frames)
    end = min(len(seq), int(idx[-1]) + 1 + pad_frames)
    if end - start < 8:
        return seq
    return seq[start:end]


def resample_sequence(seq: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    """Linearly resample a (T, D) sequence to exactly (target_len, D)."""
    T, D = seq.shape
    if T == target_len:
        return seq.astype(np.float32, copy=False)
    if T == 1:
        return np.repeat(seq, target_len, axis=0).astype(np.float32)

    src_x = np.linspace(0.0, 1.0, T, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, D), dtype=np.float32)

    idx_hi = np.searchsorted(src_x, dst_x, side="right")
    idx_hi = np.clip(idx_hi, 1, T - 1)
    idx_lo = idx_hi - 1
    alpha = ((dst_x - src_x[idx_lo]) / np.maximum(src_x[idx_hi] - src_x[idx_lo], _EPS))[:, None]
    out = (1.0 - alpha) * seq[idx_lo] + alpha * seq[idx_hi]
    return out.astype(np.float32)


def add_velocity_features(seq: np.ndarray) -> np.ndarray:
    """Append first-order temporal deltas (velocity) to base (T, 423) -> (T, 756)."""
    seg_a = seq[:, :VEL_INDICES_END_A]
    seg_b = seq[:, VEL_INDICES_START_B:VEL_INDICES_END_B]
    dyn = np.concatenate([seg_a, seg_b], axis=-1)

    vel = np.zeros_like(dyn, dtype=np.float32)
    vel[1:] = dyn[1:] - dyn[:-1]
    vel = np.clip(vel, -4.0, 4.0)

    out = np.concatenate([seq.astype(np.float32, copy=False), vel], axis=-1)
    assert out.shape[-1] == MODEL_FEAT_DIM
    return out


def compute_motion_energy(seq: np.ndarray) -> float:
    """Estimate hand motion intensity over the recent part of a base (T, 423) sequence."""
    if len(seq) < 3:
        return 0.0
    lh_p = seq[:, OFF_PRESENCE + 1]
    rh_p = seq[:, OFF_PRESENCE + 2]
    if lh_p.mean() < 0.1 and rh_p.mean() < 0.1:
        return 0.0

    # Measure velocity of torso-relative wrists & fingers in recent frames
    tail = seq[-min(len(seq), 16):]
    lh_d = np.diff(tail[:, OFF_LH_TORSO:OFF_RH_TORSO], axis=0)
    rh_d = np.diff(tail[:, OFF_RH_TORSO:OFF_LH_LOCAL], axis=0)
    lh_e = float(np.mean(np.abs(lh_d))) if tail[:, OFF_PRESENCE + 1].mean() > 0.1 else 0.0
    rh_e = float(np.mean(np.abs(rh_d))) if tail[:, OFF_PRESENCE + 2].mean() > 0.1 else 0.0
    return max(lh_e, rh_e)


def hands_present_ratio(seq: np.ndarray, last_n: int = 10) -> float:
    """Fraction of recent frames with at least one hand visible."""
    if len(seq) == 0:
        return 0.0
    tail = seq[-min(len(seq), last_n):]
    active = (tail[:, OFF_PRESENCE + 1] > 0.25) | (tail[:, OFF_PRESENCE + 2] > 0.25)
    return float(active.mean())
