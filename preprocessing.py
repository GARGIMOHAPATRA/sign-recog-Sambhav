"""Real-time grayscale imaging, noise reduction, edge detection, and background isolation.

Designed to suppress crowded/noisy backgrounds and lighting shifts while preserving
MediaPipe Holistic's expected 3-channel input format (zero change to the trained ONNX model).

Modes:
  - "normal"     : Raw BGR frame passed directly to MediaPipe Holistic (lowest latency).
  - "bg_isolate" : Uses Holistic's smoothed foreground segmentation mask to suppress
                   crowded backgrounds + subtle CLAHE luminance normalization on the signer.
  - "gray_edge"  : Grayscale + Gaussian denoising + CLAHE + subtle Canny edge reinforcement
                   (converted back to 3-channel BGR) with foreground isolation.
  - "edge_view"  : Returns the pure grayscale + Canny edge preview for display while
                   feeding background-isolated frames to Holistic so landmark accuracy stays high.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

VALID_MODES = ("normal", "bg_isolate", "gray_edge", "edge_view")


@dataclass
class PreprocessConfig:
    mode: str = "bg_isolate"
    blur_ksize: int = 5              # Odd Gaussian kernel for noise reduction
    canny_sigma: float = 0.33        # Auto-Canny threshold spread around median intensity
    clahe_clip: float = 2.0          # Gentle adaptive contrast limit for uneven lighting
    seg_threshold: float = 0.35      # Foreground segmentation confidence cutoff
    bg_dim_factor: float = 0.18      # Background brightness kept when suppressing crowds (0=black)
    edge_blend_alpha: float = 0.22   # Subtle edge boost in gray_edge mode so skin texture remains


class FramePreprocessor:
    """Fast, stateful OpenCV preprocessor with CLAHE reuse and cached segmentation mask."""

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.cfg = config or PreprocessConfig()
        if self.cfg.mode not in VALID_MODES:
            self.cfg.mode = "normal"
        self._clahe = cv2.createCLAHE(clipLimit=self.cfg.clahe_clip, tileGridSize=(8, 8))
        self._last_mask: Optional[np.ndarray] = None
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def set_mode(self, mode: str) -> str:
        if mode in VALID_MODES:
            self.cfg.mode = mode
        return self.cfg.mode

    def reset(self) -> None:
        self._last_mask = None

    def update_segmentation_mask(self, mp_results) -> None:
        """Cache smoothed foreground mask produced by MediaPipe Holistic segmentation."""
        mask = getattr(mp_results, "segmentation_mask", None)
        if mask is None:
            return
        # Soft binary mask -> smooth morphological close removes tiny pinholes around hands
        fg = (mask > self.cfg.seg_threshold).astype(np.float32)
        if self._last_mask is not None and self._last_mask.shape == fg.shape:
            # Temporal EMA prevents flickering mask edges
            fg = 0.65 * fg + 0.35 * self._last_mask
        self._last_mask = fg

    def _get_fg_mask(self, h: int, w: int) -> Optional[np.ndarray]:
        if self._last_mask is None:
            return None
        mask = self._last_mask
        if mask.shape[0] != h or mask.shape[1] != w:
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        # Keep slight soft feather around signer silhouette (arms/fingers never hard-clipped)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        return np.clip(mask, 0.0, 1.0)

    def _apply_clahe_luma(self, frame_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def compute_gray_and_edges(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (denoised_clahe_gray, canny_edges) uint8 single-channel images."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        k = max(3, self.cfg.blur_ksize | 1)
        denoised = cv2.GaussianBlur(gray, (k, k), 0)
        norm_gray = self._clahe.apply(denoised)

        # Adaptive Otsu/median-based Canny thresholds handle dark & bright rooms automatically
        med = float(np.median(norm_gray))
        lower = int(max(10, (1.0 - self.cfg.canny_sigma) * med))
        upper = int(min(255, (1.0 + self.cfg.canny_sigma) * med))
        if upper <= lower + 10:
            lower, upper = 35, 110
        edges = cv2.Canny(norm_gray, lower, upper)
        return norm_gray, edges

    def suppress_background(
        self, frame_bgr: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Dim and blur background activity while keeping the primary signer crisp."""
        h, w = frame_bgr.shape[:2]
        fg = mask if mask is not None else self._get_fg_mask(h, w)
        if fg is None:
            return frame_bgr
        # Blur at 1/4 resolution for ~6x faster real-time background suppression
        small = cv2.resize(frame_bgr, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (9, 9), 0)
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = cv2.convertScaleAbs(bg, alpha=self.cfg.bg_dim_factor)
        fg3 = fg[:, :, None]
        out = frame_bgr.astype(np.float32) * fg3 + bg.astype(np.float32) * (1.0 - fg3)
        return np.clip(out, 0, 255).astype(np.uint8)

    def process_for_holistic(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a 3-channel BGR frame safe for MediaPipe Holistic according to current mode."""
        mode = self.cfg.mode
        if mode == "normal":
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        fg = self._get_fg_mask(h, w)

        if mode in ("bg_isolate", "edge_view"):
            # Adaptive lighting normalization + background suppression (keeps skin cues intact!)
            lit = self._apply_clahe_luma(frame_bgr)
            return self.suppress_background(lit, fg)

        # mode == "gray_edge": denoised CLAHE grayscale + subtle Canny edge boost, foreground-masked
        norm_gray, edges = self.compute_gray_and_edges(frame_bgr)
        # Keep grayscale structural intensity and subtly accentuate edges (hands/shoulders/contours)
        combined = cv2.addWeighted(
            norm_gray, 1.0, edges, self.cfg.edge_blend_alpha, 0
        )
        if fg is not None:
            # Suppress crowded background edges completely
            bg_val = (cv2.GaussianBlur(combined, (15, 15), 0).astype(np.float32) * self.cfg.bg_dim_factor)
            combined = np.clip(combined.astype(np.float32) * fg + bg_val * (1.0 - fg), 0, 255).astype(np.uint8)
        return cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)

    def render_edge_preview(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Render a high-contrast grayscale + cyan Canny edge visualization of the signer."""
        h, w = frame_bgr.shape[:2]
        fg = self._get_fg_mask(h, w)
        norm_gray, edges = self.compute_gray_and_edges(frame_bgr)

        if fg is not None:
            fg_u8 = (fg > 0.3).astype(np.uint8)
            fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, self._morph_kernel)
            norm_gray = (norm_gray.astype(np.float32) * (0.20 + 0.80 * fg)).astype(np.uint8)
            edges = cv2.bitwise_and(edges, edges, mask=fg_u8)

        vis = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)
        # Highlight signer's physical edges in crisp cyan-green for visual clarity
        vis[edges > 0] = (230, 220, 40)
        return vis
