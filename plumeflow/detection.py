"""Ash detection and the "plume present" decision.

Two detectors share one interface: ``probability(frame) -> float32 map in
[0, 1]`` and ``mask(frame, ignore) -> uint8 mask``.

* HeuristicAshDetector - no setup. Ash = grey (low saturation), not vegetation,
  and clearly darker than the brightest grey/white pixels (clouds) in the
  frame. Good for dark plumes against sky; unreliable when clouds are grey.
* ColourModelAshDetector - learns P(ash | colour) from an ash sample rectangle
  and plume-free background frames with Lab colour histograms (a Bayesian
  histogram back-projection). Recommended for real footage.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from .config import DetectionConfig, Rect


_OPEN_K = np.ones((3, 3), np.uint8)
_CLOSE_K = np.ones((5, 5), np.uint8)


def _clean_mask(m: np.ndarray, min_px: int) -> np.ndarray:
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _OPEN_K)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _CLOSE_K)
    if min_px > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1 and (stats[1:, cv2.CC_STAT_AREA] < min_px).any():
            keep = np.zeros(n, np.uint8)
            keep[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] >= min_px, 255, 0)
            m = keep[lab]
    return m


class AshDetector:
    min_component_px = 30

    def probability(self, frame: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    threshold = 0.5

    def mask(self, frame: np.ndarray, ignore: Optional[np.ndarray] = None) -> np.ndarray:
        p = self.probability(frame)
        m = (p > self.threshold).astype(np.uint8) * 255
        if ignore is not None:
            m[ignore > 0] = 0
        return _clean_mask(m, self.min_component_px)


class HeuristicAshDetector(AshDetector):
    def __init__(self, max_saturation: int = 90, darkness_delta: int = 35,
                 min_component_px: int = 30):
        self.max_saturation = max_saturation
        self.darkness_delta = darkness_delta
        self.min_component_px = min_component_px

    def probability(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        L_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 0]
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        grey = S < self.max_saturation
        vegetation = (H > 25) & (H < 95) & (S > 40)
        sky = cv2.subtract(frame[..., 0], frame[..., 2]) > 50  # clear or hazy blue sky
        cand = grey & ~vegetation & ~sky & (V > 40)
        out = np.zeros(L_u8.shape, np.float32)
        if not cand.any():
            return out
        bright = float(np.percentile(L_u8[cand], 90))
        # soft score: 0 at bright-delta/2, 1 at bright-delta and darker
        lo, hi = bright - self.darkness_delta, bright - self.darkness_delta / 2
        out[cand] = np.clip((hi - L_u8[cand].astype(np.float32)) / max(hi - lo, 1e-3), 0.0, 1.0)
        return out


class ColourModelAshDetector(AshDetector):
    def __init__(self, bins: int = 16, threshold: float = 0.6, min_component_px: int = 30):
        self.bins = bins
        self.threshold = threshold
        self.min_component_px = min_component_px
        self.table: Optional[np.ndarray] = None
        self._bin_lut = (np.arange(256, dtype=np.int32) * bins // 256).astype(np.uint8)

    @staticmethod
    def _lab(frame):
        return cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB)

    def _hist(self, lab, mask=None):
        b = self.bins
        h = cv2.calcHist([lab], [0, 1, 2], mask, [b, b, b], [0, 256, 0, 256, 0, 256])
        return h / max(float(h.sum()), 1.0)

    def fit(self, ash_samples: Sequence, background_frames: Sequence[np.ndarray],
            ignore: Optional[np.ndarray] = None) -> "ColourModelAshDetector":
        """ash_samples: list of (frame_bgr, (x, y, w, h)) patches containing only ash."""
        h_ash = None
        for ash_frame, ash_rect in ash_samples:
            lab = self._lab(ash_frame)
            m = np.zeros(lab.shape[:2], np.uint8)
            x, y, w, h = ash_rect
            m[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 255
            if ignore is not None:
                m[ignore > 0] = 0
            if m.sum() == 0:
                raise ValueError(f"ash sample rectangle {ash_rect} is empty")
            hh = self._hist(lab, m)
            h_ash = hh if h_ash is None else h_ash + hh
        if h_ash is None:
            raise ValueError("at least one ash sample is required")
        h_ash /= len(ash_samples)
        h_bg = np.zeros_like(h_ash)
        for bf in background_frames:
            bm = None
            if ignore is not None:
                bm = np.where(ignore > 0, 0, 255).astype(np.uint8)
            h_bg += self._hist(self._lab(bf), bm)
        h_bg /= max(len(background_frames), 1)
        table = h_ash / (h_ash + h_bg + 1e-9)
        table[(h_ash + h_bg) < 1e-7] = 0.0
        self.table = table.astype(np.float32)
        return self

    def probability(self, frame: np.ndarray) -> np.ndarray:
        if self.table is None:
            raise RuntimeError("ColourModelAshDetector.fit() has not been called")
        lab = self._lab(frame)
        q = (lab >> 4) if self.bins == 16 else cv2.LUT(lab, self._bin_lut)
        p = self.table[q[..., 0], q[..., 1], q[..., 2]]
        return cv2.GaussianBlur(p, (0, 0), 1.5)


class PresenceGate:
    """Hysteresis on the ash fraction inside the box.

    Turns ON after `min_on` consecutive frames >= on_fraction and OFF after
    `min_off` consecutive frames < off_fraction, so single noisy frames do not
    flip the state.
    """

    def __init__(self, on_fraction=0.04, off_fraction=0.02, min_on=3, min_off=3):
        self.on_fraction, self.off_fraction = on_fraction, off_fraction
        self.min_on, self.min_off = min_on, min_off
        self.present = False
        self._run = 0

    def update(self, fraction: float) -> bool:
        if self.present:
            self._run = self._run + 1 if fraction < self.off_fraction else 0
            if self._run >= self.min_off:
                self.present, self._run = False, 0
        else:
            self._run = self._run + 1 if fraction >= self.on_fraction else 0
            if self._run >= self.min_on:
                self.present, self._run = True, 0
        return self.present


class AlwaysPresent:
    present = True

    def update(self, fraction: float) -> bool:
        return True


def build_detector(cfg: DetectionConfig, get_frame, start_frame: int,
                   ignore: Optional[np.ndarray] = None) -> Optional[AshDetector]:
    """Create the detector described by `cfg`. `get_frame(i)` returns a processed frame."""
    if cfg.method == "none":
        return None
    if cfg.method == "heuristic":
        return HeuristicAshDetector(cfg.max_saturation, cfg.darkness_delta, cfg.min_component_px)
    det = ColourModelAshDetector(cfg.histogram_bins, cfg.probability_threshold, cfg.min_component_px)
    bg_idx: Iterable[int] = cfg.background_frames or [start_frame]
    samples = [(get_frame(cfg.ash_sample_frame), tuple(cfg.ash_sample_rect))]
    samples += [(get_frame(int(s[0])), tuple(int(v) for v in s[1:])) for s in cfg.extra_ash_samples]
    det.fit(samples, [get_frame(i) for i in bg_idx], ignore)
    return det
