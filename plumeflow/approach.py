"""Is the ash coming towards the camera?

Optical flow only sees motion across the picture, so ash rolling straight
at the camera shows little or no direction. One geometric cue survives in a
single camera: when the camera looks *down* on a vent that sits on flat
ground (a crater lake seen from the rim, a plain seen from a hill), points
lower in the picture are closer to the camera. Ash whose lower edge (its
"front") moves down the picture is therefore spreading towards the camera.

This does NOT hold when the camera looks up at a summit vent: there ash
moving down the picture is just flowing down the slopes. The check is
therefore only run when the config says the camera looks down
(`AnalysisConfig.looking_down`).

The front is measured on the whole frame (the ash leaves the vent box), at
half resolution: ash-coloured AND moving pixels, joined into blobs, keeping
the blobs that touch the vent box; the front is the lowest row where the
blob is still at least 10% as wide as at its widest.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def ash_front(prev_gray: np.ndarray, gray: np.ndarray, ash: np.ndarray, box, ignore=None,
              motion_threshold: float = 0.3):
    """Lowest row (full-resolution pixels) of the moving ash connected to `box`.

    Returns (front_y, region) where region is a full-size bool mask of that
    ash (for drawing), or (nan, None) if there is none.
    """
    H, W = gray.shape
    h2, w2 = H // 2, W // 2
    x, y = max(0, box[0] // 2), max(0, box[1] // 2)
    w, h = max(1, box[2] // 2), max(1, box[3] // 2)
    m_ash = cv2.resize((ash > 0).astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    if ignore is not None:
        m_ash &= cv2.resize((ignore > 0).astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) == 0
    if not cv2.morphologyEx(m_ash.astype(np.uint8), cv2.MORPH_CLOSE, _K)[y:y + h, x:x + w].any():
        return np.nan, None
    a, b = cv2.resize(prev_gray, (w2, h2)), cv2.resize(gray, (w2, h2))
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    moving = np.hypot(f[..., 0], f[..., 1]) > motion_threshold / 2
    m = cv2.morphologyEx((m_ash & moving).astype(np.uint8), cv2.MORPH_CLOSE, _K)
    n, lab = cv2.connectedComponents(m)
    ids = np.unique(lab[y:y + h, x:x + w])
    ids = ids[ids != 0]
    if not len(ids):
        return np.nan, None
    keep = np.zeros(n, bool)
    keep[ids] = True
    reg = keep[lab]
    rows = reg.sum(1)
    ok = np.nonzero(rows >= 0.1 * rows.max())[0]
    front = float(ok.max() * 2 + 1)
    return front, cv2.resize(reg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


class ApproachWatcher:
    """Follows the front step by step, using only past steps (so the result
    video and the summary agree).

    The front's starting row is the median of its first `base_steps` plume
    steps; the advance is the median of the last `smooth` fronts minus that.
    The ash counts as coming closer once the advance has stayed at least
    max(12 px, 2.5% of the frame height) for `persist` plume steps in a row,
    and stops counting when it falls back below half of that.
    """

    def __init__(self, frame_height: int, smooth: int = 9, persist: int = 5, base_steps: int = 5):
        self.thr = max(12.0, 0.025 * frame_height)
        self.smooth, self.persist, self.base_steps = smooth, persist, base_steps
        self.reset()

    def reset(self):
        self._first, self._recent = [], []
        self._run = 0
        self.approaching = False

    def update(self, front_y: float, present: bool):
        """Returns (advance_px, approaching) for this step."""
        if not present:
            self.reset()
            return np.nan, False
        if np.isnan(front_y):
            return np.nan, self.approaching
        if len(self._first) < self.base_steps:
            self._first.append(front_y)
        self._recent = (self._recent + [front_y])[-self.smooth:]
        adv = float(np.median(self._recent) - np.median(self._first))
        self._run = self._run + 1 if adv >= self.thr else 0
        if self._run >= self.persist:
            self.approaching = True
        elif adv < self.thr / 2:
            self.approaching = False
        return adv, self.approaching


def summarise_approach(df: pd.DataFrame, frame_height: int, label_time) -> dict:
    out = {"checked": True, "detected": False}
    if "approaching" not in df or not df["approaching"].any():
        return out
    first = df[df["approaching"]].iloc[0]
    adv = float(df["front_advance_px"].max())
    out.update(detected=True, from_frame=int(first["frame"]), from_label=label_time(first),
               advance_px=round(adv, 1), advance_percent_of_height=round(adv / frame_height * 100, 1),
               percent_of_plume_time=round(float(df.loc[df["plume_present"], "approaching"].mean()) * 100, 1))
    return out
