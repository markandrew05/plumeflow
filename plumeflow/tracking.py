"""A box (and pixel region) that follows the plume.

The tracker keeps the set of plume pixels from the previous step and, each
update:
  1. predicts where they moved using the median optical flow of the plume
     (falls back to no motion);
  2. accepts only ash pixels inside that predicted region grown by
     `growth_px` - the plume can expand at most `growth_px` pixels per step,
     so cloud that merely touches the plume (and that the colour model may
     also flag) cannot suddenly be absorbed;
  3. keeps only pixels moving faster than `min_motion_fraction` of the
     plume's median speed (at least `min_motion`), so slow clouds touching the
     plume are released, and drops fragments smaller than
     `min_fragment_px`;
  4. (re)adds ash inside the initial box every step (`reseed_from_source`):
     the initial box is placed over the vent, so new puffs join the plume
     even when the column has gaps;
  5. moves the box toward the padded bounding box of the region with
     smoothing, a per-step limit and size limits.

On the first update (or after the plume is lost for `lost_after` steps) the
region is (re)initialised from the ash pixels inside the box.
The tracker also reports the plume top (highest row of the region), used for
the column rise rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import Rect, TrackingConfig


@dataclass
class TrackState:
    box: Rect
    tracked: bool
    top_y: float = float("nan")
    bottom_y: float = float("nan")
    centroid_x: float = float("nan")
    centroid_y: float = float("nan")
    region_px: int = 0
    top_x: float = float("nan")


class PlumeTracker:
    def __init__(self, init_box: Rect, frame_shape: Tuple[int, int], cfg: TrackingConfig):
        self.cfg = cfg
        self.H, self.W = frame_shape
        x, y, w, h = init_box
        self.box = np.array([x, y, x + w, y + h], float)  # x0, y0, x1, y1
        self.init_box = self.box.copy()
        self.region: Optional[np.ndarray] = None  # bool mask of tracked plume pixels
        self._lost = 0
        g = max(1, int(cfg.growth_px))
        self._grow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))

    # ------------------------------------------------------------ helpers --
    def rect(self) -> Rect:
        x0, y0, x1, y1 = np.round(self.box).astype(int)
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)

    def reset(self):
        self.box = self.init_box.copy()
        self.region = None
        self._lost = 0

    def _init_region(self, ash: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = np.round(self.init_box).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = max(x0, min(self.W, x1)), max(y0, min(self.H, y1))
        region = np.zeros(ash.shape, bool)
        if y1 <= y0 or x1 <= x0 or not ash[y0:y1, x0:x1].any():
            return region
        n, lab = cv2.connectedComponents(ash.astype(np.uint8, copy=False), 8)
        sub = lab[y0:y1, x0:x1]
        counts = np.bincount(sub.ravel(), minlength=n)
        counts[0] = 0
        # seed from the part of each ash component that lies inside the box;
        # the region then grows along connected ash by growth_px per step
        region[y0:y1, x0:x1] = (counts >= self.cfg.min_fragment_px)[sub]
        return region

    def _predict(self, flow_full: Optional[np.ndarray],
                 flow_origin: Tuple[int, int] = (0, 0),
                 sparse: bool = False) -> np.ndarray:
        prev = self.region.astype(np.uint8)
        if flow_full is not None:
            wx0, wy0 = flow_origin
            fh, fw = flow_full.shape[:2]
            sel = self.region[wy0:wy0 + fh, wx0:wx0 + fw] & ~np.isnan(flow_full[..., 0])
            if sparse:
                sel = sel & (np.hypot(flow_full[..., 0], flow_full[..., 1]) > 1e-6)
            if sel.sum() > (3 if sparse else 20):
                dx = float(np.median(flow_full[..., 0][sel]))
                dy = float(np.median(flow_full[..., 1][sel]))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                prev = cv2.warpAffine(prev, M, (self.W, self.H), flags=cv2.INTER_NEAREST)
        return cv2.dilate(prev, self._grow_kernel) > 0

    def _clean_stats(self, region: np.ndarray):
        n, lab, stats, centroids = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
        if n <= 1:
            return None
        kept = np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= self.cfg.min_fragment_px)[0] + 1
        if not len(kept):
            return None
        ok = np.zeros(n, bool)
        ok[kept] = True
        clean = ok[lab]
        areas = stats[kept, cv2.CC_STAT_AREA]
        px = int(areas.sum())
        mx0 = int(stats[kept, cv2.CC_STAT_LEFT].min())
        my0 = int(stats[kept, cv2.CC_STAT_TOP].min())
        mx1 = int((stats[kept, cv2.CC_STAT_LEFT] + stats[kept, cv2.CC_STAT_WIDTH]).max())
        my1 = int((stats[kept, cv2.CC_STAT_TOP] + stats[kept, cv2.CC_STAT_HEIGHT]).max())
        cx = float((areas * centroids[kept, 0]).sum() / px)
        cy = float((areas * centroids[kept, 1]).sum() / px)
        return clean, mx0, mx1, my0, my1, px, cx, cy

    def _clean(self, region: np.ndarray) -> np.ndarray:
        res = self._clean_stats(region)
        return res[0] if res is not None else np.zeros(region.shape, bool)

    # ------------------------------------------------------------- update --
    def update(self, ash_mask: np.ndarray, flow_full: Optional[np.ndarray] = None,
               flow_origin: Tuple[int, int] = (0, 0), sparse: bool = False) -> TrackState:
        """ash_mask: uint8/bool full-frame ash mask. flow_full: optional flow
        patch (NaN where not computed) at `flow_origin` used to carry the region forward."""
        cfg = self.cfg
        cand = ash_mask > 0
        if flow_full is not None:
            wx0, wy0 = flow_origin
            fh, fw = flow_full.shape[:2]
            wy1, wx1 = wy0 + fh, wx0 + fw
            mag = np.hypot(flow_full[..., 0], flow_full[..., 1])
            if sparse:
                k_sparse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
                mag_valid = np.where(np.isnan(mag), 0.0, mag).astype(np.float32)
                mag = cv2.dilate(mag_valid, k_sparse)
            # pixels much slower than the plume itself (terrain, slow clouds that
            # touch it) are not plume; pixels outside the flow window (NaN) are kept
            thr = cfg.min_motion
            if self.region is not None:
                m = mag[self.region[wy0:wy1, wx0:wx1] & ~np.isnan(mag)]
                if sparse:
                    m = m[m > 1e-6]
                if m.size > (3 if sparse else 20):
                    thr = max(thr, cfg.min_motion_fraction * float(np.median(m)))
            if thr > 0:
                cand[wy0:wy1, wx0:wx1] &= np.isnan(mag) | (mag > thr)
        if self.region is None:
            res = self._clean_stats(self._init_region(cand.astype(np.uint8)))
        else:
            region = self._predict(flow_full, flow_origin, sparse=sparse) & cand
            if cfg.reseed_from_source:
                region |= self._init_region(cand.astype(np.uint8))  # new ash leaving the vent joins the plume
            res = self._clean_stats(region)
        if res is None:
            self._lost += 1
            if self._lost >= cfg.lost_after:
                self.region = None   # re-initialise from the box next time
            return TrackState(box=self.rect(), tracked=False)
        region, mx0, mx1, my0, my1, region_px, cx_reg, cy_reg = res
        self._lost = 0
        self.region = region

        pw, ph = (mx1 - mx0) * cfg.padding, (my1 - my0) * cfg.padding
        target = np.array([mx0 - pw, my0 - ph, mx1 + pw, my1 + ph], float)
        if cfg.reseed_from_source:   # the box always keeps the source (vent) area
            target[:2] = np.minimum(target[:2], self.init_box[:2])
            target[2:] = np.maximum(target[2:], self.init_box[2:])
        elif cfg.anchor_bottom:
            target[3] = max(target[3], self.init_box[3])

        bx0, by0, bx1, by1 = self.box
        size = np.array([bx1 - bx0, by1 - by0, bx1 - bx0, by1 - by0])
        max_step = cfg.max_side_step * size + cfg.max_side_step_px
        new = self.box + np.clip((target - self.box) * cfg.smoothing, -max_step, max_step)

        min_w, min_h = cfg.min_size
        max_w, max_h = cfg.max_size_fraction * self.W, cfg.max_size_fraction * self.H
        cx, cy = (new[0] + new[2]) / 2, (new[1] + new[3]) / 2
        w = float(np.clip(new[2] - new[0], min_w, max_w))
        h = float(np.clip(new[3] - new[1], min_h, max_h))
        new = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        dx = max(0 - new[0], 0) - max(new[2] - self.W, 0)
        dy = max(0 - new[1], 0) - max(new[3] - self.H, 0)
        self.box = new + [dx, dy, dx, dy]
        top_x = float(np.nonzero(region[my0, mx0:mx1])[0].mean() + mx0)
        return TrackState(box=self.rect(), tracked=True, top_y=float(my0), bottom_y=float(my1 - 1),
                          centroid_x=cx_reg, centroid_y=cy_reg,
                          region_px=region_px, top_x=top_x)
