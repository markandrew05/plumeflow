"""Dense optical flow and robust motion summaries."""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional

import cv2
import numpy as np

from .config import FarnebackParams, LucasKanadeParams

MAX_MODES = 3
NAN_STATS = {
    "dx_px": np.nan, "dy_px": np.nan, "vertical_up_px": np.nan, "median_mag_px": np.nan,
    "mean_mag_px": np.nan, "p90_mag_px": np.nan, "direction_deg": np.nan,
    "active_fraction": np.nan, "pixels_used": 0, "pixel_source": "none",
    "n_directions": 0, "direction_spread": np.nan,
    **{f"dir{i}_{k}": np.nan for i in range(1, MAX_MODES + 1) for k in ("deg", "share", "speed_px")},
}

HIST_BINS = 36  # 10-degree direction bins


def direction_histogram(angles_deg: np.ndarray, weights: np.ndarray, bins: int = HIST_BINS) -> np.ndarray:
    idx = (np.asarray(angles_deg) // (360.0 / bins)).astype(int) % bins
    return np.bincount(idx, weights=weights, minlength=bins).astype(float)


def _circ_dist(a, b):
    return np.abs((np.asarray(a, float) - b + 180.0) % 360.0 - 180.0)


def histogram_modes(hist: np.ndarray, min_share: float = 0.15, min_sep_deg: float = 45.0,
                    max_modes: int = MAX_MODES):
    """Main directions in a circular direction histogram.

    Returns [(centre_deg, share), ...] sorted by share. The histogram is
    smoothed, its local maxima are taken from the highest down (each at least
    `min_sep_deg` from the ones already kept), every bin is assigned to the
    nearest kept peak, and peaks holding less than `min_share` of the total
    are dropped (their mass goes to the remaining peaks).
    """
    hist = np.asarray(hist, float)
    total = hist.sum()
    if not total > 0:
        return []
    n = len(hist)
    width = 360.0 / n
    kernel = np.array([1, 2, 3, 2, 1], float)
    smooth = sum(k * np.roll(hist, s) for k, s in zip(kernel, range(-2, 3))) / kernel.sum()
    centres = (np.arange(n) + 0.5) * width
    is_peak = (smooth >= np.roll(smooth, 1)) & (smooth > np.roll(smooth, -1)) & (smooth > 0)
    order = [int(i) for i in np.argsort(-smooth) if is_peak[i]]
    peaks = []
    for i in order:
        if all(_circ_dist(centres[i], centres[j]) >= min_sep_deg for j in peaks):
            peaks.append(i)
    while peaks:
        owner = np.argmin(np.stack([_circ_dist(centres, centres[p]) for p in peaks]), axis=0)
        shares = np.array([hist[owner == k].sum() / total for k in range(len(peaks))])
        weak = int(np.argmin(shares))
        if shares[weak] >= min_share or len(peaks) == 1:
            break
        peaks.pop(weak)
    out = []
    for k, p in enumerate(peaks):
        m = owner == k
        # refine the centre: circular mean of the bins this peak owns
        a = np.radians(centres[m])
        c = (math.degrees(math.atan2((hist[m] * np.sin(a)).sum(), (hist[m] * np.cos(a)).sum())) + 360) % 360
        out.append((c, float(shares[k])))
    out.sort(key=lambda t: -t[1])
    return out[:max_modes]


def direction_modes(flow: np.ndarray, sel: np.ndarray, min_share: float = 0.15,
                    min_sep_deg: float = 45.0, min_px: int = 25):
    """Split the selected flow pixels into up to MAX_MODES main directions.

    Returns (modes, hist, spread):
      modes  - list of dicts {deg, share, speed_px, cx, cy}; share is the
               speed-weighted fraction of pixels, (cx, cy) their centroid in
               patch coordinates
      hist   - speed-weighted 10-degree direction histogram (for run totals)
      spread - 1 - mean resultant length: 0 = all one way, 1 = every way
    """
    fx, fy = flow[..., 0][sel], flow[..., 1][sel]
    if fx.size < min_px:
        return [], np.zeros(HIST_BINS), np.nan
    mag = np.hypot(fx, fy)
    ang = (np.degrees(np.arctan2(-fy, fx)) + 360.0) % 360.0
    hist = direction_histogram(ang, mag)
    w = mag.sum()
    spread = float(1.0 - math.hypot(fx.sum(), fy.sum()) / w) if w > 0 else np.nan
    found = histogram_modes(hist, min_share, min_sep_deg)
    if not found:
        return [], hist, spread
    ys, xs = np.nonzero(sel)
    if len(found) == 1:
        dx, dy = float(np.median(fx)), float(np.median(fy))
        modes = [{"deg": image_angle_deg(dx, dy), "share": 1.0,
                  "speed_px": float(np.median(mag)),
                  "cx": float(xs.mean()), "cy": float(ys.mean())}]
        return modes, hist, spread
    owner = np.argmin(np.stack([_circ_dist(ang, c) for c, _ in found]), axis=0)
    modes = []
    for k in range(len(found)):
        m = owner == k
        if m.sum() < min_px:
            continue
        dx, dy = float(np.median(fx[m])), float(np.median(fy[m]))
        modes.append({"deg": image_angle_deg(dx, dy), "share": float(mag[m].sum() / w),
                      "speed_px": float(np.median(mag[m])),
                      "cx": float(xs[m].mean()), "cy": float(ys[m].mean())})
    tot = sum(m["share"] for m in modes) or 1.0
    for m in modes:
        m["share"] /= tot
    modes.sort(key=lambda m: -m["share"])
    return modes, hist, spread


def to_gray(frame: np.ndarray, blur: int) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur and blur > 1:
        g = cv2.GaussianBlur(g, (blur | 1, blur | 1), 0)
    return g


def farneback(prev_gray: np.ndarray, gray: np.ndarray, p: FarnebackParams) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(prev_gray, gray, None, p.pyr_scale, p.levels,
                                        p.winsize, p.iterations, p.poly_n, p.poly_sigma, 0)


def lucas_kanade(prev_gray: np.ndarray, gray: np.ndarray, p: LucasKanadeParams) -> np.ndarray:
    """Sparse pyramidal Lucas-Kanade optical flow projected onto a (H, W, 2) grid."""
    h, w = prev_gray.shape[:2]
    flow = np.zeros((h, w, 2), dtype=np.float32)
    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=p.max_corners, qualityLevel=p.quality_level, minDistance=p.min_distance
    )
    if pts0 is None or len(pts0) == 0:
        return flow
    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts0, None, winSize=(p.win_size, p.win_size), maxLevel=p.max_level
    )
    if pts1 is None or status is None:
        return flow
    ok = status.ravel() == 1
    p0 = pts0.reshape(-1, 2)[ok]
    p1 = pts1.reshape(-1, 2)[ok]
    in_bounds = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
    dx_all = p1[:, 0] - p0[:, 0]
    dy_all = p1[:, 1] - p0[:, 1]
    valid = in_bounds & np.isfinite(dx_all) & np.isfinite(dy_all)
    if not np.any(valid):
        return flow
    fx = np.zeros((h, w), dtype=np.float32)
    fy = np.zeros((h, w), dtype=np.float32)
    for (x, y), dx, dy in zip(p0[valid], dx_all[valid], dy_all[valid]):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(fx, (cx, cy), 4, float(dx), -1)
        cv2.circle(fy, (cx, cy), 4, float(dy), -1)
    flow[..., 0] = fx
    flow[..., 1] = fy
    return flow


def compute_flow(prev_gray: np.ndarray, gray: np.ndarray, cfg) -> np.ndarray:
    """Compute optical flow using the configured method ('farneback' or 'lucas_kanade')."""
    if getattr(cfg, "flow_method", "farneback") == "lucas_kanade":
        return lucas_kanade(prev_gray, gray, cfg.lk)
    return farneback(prev_gray, gray, cfg.flow)


def image_angle_deg(dx: float, dy: float) -> float:
    """Direction in degrees with screen-up = 90 (image y grows downward)."""
    return (math.degrees(math.atan2(-dy, dx)) + 360.0) % 360.0


def texture_strength(gray: np.ndarray) -> np.ndarray:
    """Local intensity-gradient magnitude in grey levels per pixel."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) / 8.0


@lru_cache(maxsize=8)
def _hanning(width: int, height: int) -> np.ndarray:
    return cv2.createHanningWindow((width, height), cv2.CV_32F)


def phase_shift(prev_gray: np.ndarray, gray: np.ndarray):
    """Global translation between two patches (camera-shake estimate)."""
    a, b = np.float32(prev_gray), np.float32(gray)
    win = _hanning(a.shape[1], a.shape[0])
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
    fx_s, fy_s, mag_s = fx[sel], fy[sel], mag[sel]
    dx = float(np.median(fx_s))
    dy = float(np.median(fy_s))
    med_mag, p90_mag = np.quantile(mag_s, [0.5, 0.9])
    out = {
        "dx_px": dx, "dy_px": dy, "vertical_up_px": -dy,
        "median_mag_px": float(med_mag), "mean_mag_px": float(np.mean(mag_s)),
        "p90_mag_px": float(p90_mag),
        "direction_deg": image_angle_deg(dx, dy),
        "active_fraction": float(moving.sum() / n_valid),
        "pixels_used": int(mag_s.size), "pixel_source": source,
        "n_directions": 0, "direction_spread": np.nan,
        **{f"dir{i}_{k}": np.nan for i in range(1, MAX_MODES + 1) for k in ("deg", "share", "speed_px")},
        "_modes": [], "_hist": np.zeros(HIST_BINS),
        "_sel": sel if source != "all" else np.zeros(mag.shape, bool),
    }
    if source != "all":
        modes, hist, spread = direction_modes(flow, sel, min_px=max(25, min_px // 2))
        out.update(n_directions=len(modes), direction_spread=spread, _modes=modes, _hist=hist)
        for i, m in enumerate(modes, 1):
            out.update({f"dir{i}_deg": m["deg"], f"dir{i}_share": m["share"], f"dir{i}_speed_px": m["speed_px"]})
    return out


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
