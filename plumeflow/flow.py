"""Dense optical flow and robust motion summaries."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .config import FarnebackParams

NAN_STATS = {
    "dx_px": np.nan, "dy_px": np.nan, "vertical_up_px": np.nan, "median_mag_px": np.nan,
    "mean_mag_px": np.nan, "p90_mag_px": np.nan, "direction_deg": np.nan,
    "active_fraction": np.nan, "pixels_used": 0, "pixel_source": "none",
}


def to_gray(frame: np.ndarray, blur: int) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur and blur > 1:
        g = cv2.GaussianBlur(g, (blur | 1, blur | 1), 0)
    return g


def farneback(prev_gray: np.ndarray, gray: np.ndarray, p: FarnebackParams) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(prev_gray, gray, None, p.pyr_scale, p.levels,
                                        p.winsize, p.iterations, p.poly_n, p.poly_sigma, 0)


def image_angle_deg(dx: float, dy: float) -> float:
    """Direction in degrees with screen-up = 90 (image y grows downward)."""
    return (math.degrees(math.atan2(-dy, dx)) + 360.0) % 360.0


def texture_strength(gray: np.ndarray) -> np.ndarray:
    """Local intensity-gradient magnitude in grey levels per pixel."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) / 8.0


def phase_shift(prev_gray: np.ndarray, gray: np.ndarray):
    """Global translation between two patches (camera-shake estimate)."""
    a, b = np.float32(prev_gray), np.float32(gray)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy), float(resp)


def summarise_flow(flow: np.ndarray, motion_threshold: float,
                   texture: Optional[np.ndarray] = None, texture_threshold: float = 0.0,
                   ash: Optional[np.ndarray] = None, valid: Optional[np.ndarray] = None,
                   min_px: Optional[int] = None) -> dict:
    """Robust (median) summary of a flow patch.

    Pixel selection, from most to least specific (first with enough pixels wins):
      1. ash & moving & textured       ("ash")
      2. moving & textured             ("moving+textured")
      3. moving                        ("moving")
    `valid` removes pixels everywhere (ignore regions). If nothing moves the
    whole patch is used ("all"), which reports ~0 motion.
    """
    fx, fy = flow[..., 0], flow[..., 1]
    mag = np.hypot(fx, fy)
    valid = np.ones(mag.shape, bool) if valid is None else valid.astype(bool)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return dict(NAN_STATS)
    moving = (mag > motion_threshold) & valid
    min_px = min_px or max(25, int(0.002 * n_valid))

    candidates = []
    textured = moving & (texture > texture_threshold) if (
        texture is not None and texture_threshold > 0) else None
    if ash is not None:
        base = textured if textured is not None else moving
        candidates.append(("ash", base & (ash > 0)))
    if textured is not None:
        candidates.append(("moving+textured", textured))
    candidates.append(("moving", moving))
    sel, source = None, "all"
    for name, c in candidates:
        if int(c.sum()) >= min_px:
            sel, source = c, name
            break
    if sel is None:
        sel = valid
    dx = float(np.median(fx[sel]))
    dy = float(np.median(fy[sel]))
    return {
        "dx_px": dx, "dy_px": dy, "vertical_up_px": -dy,
        "median_mag_px": float(np.median(mag[sel])), "mean_mag_px": float(np.mean(mag[sel])),
        "p90_mag_px": float(np.percentile(mag[sel], 90)),
        "direction_deg": image_angle_deg(dx, dy),
        "active_fraction": float(moving.sum() / n_valid),
        "pixels_used": int(sel.sum()), "pixel_source": source,
    }


def circular_mean_deg(angles_deg, weights=None) -> float:
    a = np.radians(np.asarray(angles_deg, float))
    w = np.ones_like(a) if weights is None else np.asarray(weights, float)
    ok = ~(np.isnan(a) | np.isnan(w))
    if not ok.any():
        return float("nan")
    a, w = a[ok], w[ok]
    return float((math.degrees(math.atan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())) + 360) % 360)


def direction_jitter(angles) -> float:
    """Median absolute change of direction between consecutive valid values."""
    a = np.asarray(angles, float)
    a = a[~np.isnan(a)]
    if len(a) < 2:
        return float("nan")
    return float(np.median(np.abs((np.diff(a) + 180) % 360 - 180)))


def angular_error(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180)
