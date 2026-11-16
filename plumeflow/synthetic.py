"""Synthetic volcanic-plume videos with known ground truth (for tests/validation).

The plume is made of textured puffs emitted from a vent; they rise and drift
with a programmed wind that reverses halfway through. Options add a delayed
eruption onset (to test the "plume present" check), random camera shake, and
a large white cumulus cloud beside the plume (to test that tracking does not
absorb clouds).

Truth CSV columns: frame, time_s, true_dx, true_dy (px/frame, +y down),
true_direction_deg (90 = up), plume_visible (bool), true_top_y (pixel row of
the highest visible ash, NaN if none).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import pandas as pd

W, H, FPS = 640, 400, 25
VENT = (320.0, 302.0)
DEFAULT_ROI = (180, 40, 340, 260)
VENT_ROI = (270, 230, 100, 70)   # small box just above the vent (for tracking)


def wind_at(t: float, duration: float):
    if t < duration / 2:
        return 1.2, -2.0      # rising, drifting right  -> ~59 deg
    return -1.0, -1.6         # rising, drifting left   -> ~122 deg


def _background(rng):
    sky = np.zeros((H, W, 3), np.float32)
    for yy in range(H):
        k = yy / H
        sky[yy] = (235 - 60 * k, 200 - 40 * k, 150 - 30 * k)
    poly = np.array([[180, H], [295, 305], [345, 305], [470, H]], np.int32)
    cv2.fillPoly(sky, [poly], (70, 80, 95))
    cv2.rectangle(sky, (0, H - 40), (W, H), (60, 85, 70), -1)
    noise = cv2.GaussianBlur(rng.normal(0, 30, (H, W)).astype(np.float32), (0, 0), 1.2)[..., None]
    ground = np.zeros((H, W, 1), np.float32)
    cv2.fillPoly(ground, [poly], 1)
    ground[H - 40:] = 1
    return sky + noise * ground


def generate(out: str, seconds: float = 16, shake: float = 0.0, seed: int = 7,
             onset_s: float = 0.0, white_cloud: bool = False,
             truth_csv: Optional[str] = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bg = _background(rng)
    n_frames = int(seconds * FPS)
    parts = []
    cloud_x = 520.0
    big_x = 470.0
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    tex = np.zeros((H, W), np.float32)
    for sig, amp in ((1.5, 0.5), (4, 0.8), (10, 1.0)):
        n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sig)
        tex += amp * n / n.std()
    tex = np.clip(1 + 0.35 * tex / tex.std(), 0.2, 1.8)
    ox = oy = 0.0
    truth = []
    for f in range(n_frames):
        t = f / FPS
        vx, vy = wind_at(t, seconds)
        if t >= onset_s:
            rate = 4.0 if ((t - onset_s) % 1.2) < 0.4 else 0.3
            for _ in range(rng.poisson(max(rate, 0.3))):
                parts.append([VENT[0] + rng.normal(0, 5), VENT[1] + rng.normal(0, 2),
                              rng.uniform(5, 13), rng.uniform(0.25, 1.0), 0])
        for p in parts:
            p[0] += vx + rng.normal(0, 0.15)
            p[1] += vy + rng.normal(0, 0.15)
            p[2] += 0.06
            p[4] += 1
        ox += vx
        oy += vy
        parts = [p for p in parts if -40 < p[1] < H and -40 < p[0] < W + 40 and p[4] < 220]

        layer = np.zeros((H, W), np.float32)
        for x, y, r, b, age in parts:
            cv2.circle(layer, (int(x), int(y)), int(r), 1.1 * b * max(0.0, 1 - age / 220), -1,
                       cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.5)
        layer *= cv2.warpAffine(tex, np.float32([[1, 0, ox], [0, 1, oy]]), (W, H),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        alpha = (1 - np.exp(-1.8 * layer))[..., None]
        shade = (205 - 55 * np.clip(layer, 0, 2.5))[..., None]

        cloud_x -= 0.4
        cloud = np.zeros((H, W), np.float32)
        for i in range(5):
            cv2.circle(cloud, (int(cloud_x + i * 22), 60 + (i % 2) * 10), 22, 0.6, -1)
        if white_cloud:
            big_x -= 0.15
            for i, (dx, dy, r) in enumerate([(0, 150, 45), (40, 120, 55), (85, 150, 50),
                                             (60, 185, 40), (20, 195, 35)]):
                cv2.circle(cloud, (int(big_x + dx), dy), r, 0.95, -1)
        cloud = np.clip(cv2.GaussianBlur(cloud, (0, 0), 6), 0, 1)[..., None]

        img = bg * (1 - cloud) + 245 * cloud
        img = img * (1 - alpha) + shade * alpha
        if shake > 0:
            sx, sy = rng.normal(0, shake, 2)
            img = cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (W, H),
                                 borderMode=cv2.BORDER_REFLECT)
        writer.write(np.clip(img, 0, 255).astype(np.uint8))

        vis = alpha[..., 0] > 0.25
        vis[int(VENT[1]) - 5:] = False
        rows = np.where(vis.any(axis=1))[0]
        truth.append({"frame": f, "time_s": t, "true_dx": vx, "true_dy": vy,
                      "true_direction_deg": (np.degrees(np.arctan2(-vy, vx)) + 360) % 360,
                      "plume_visible": bool(vis.sum() >= 150),
                      "true_top_y": float(rows[0]) if len(rows) else np.nan})
    writer.release()
    df = pd.DataFrame(truth)
    df.to_csv(truth_csv or out.rsplit(".", 1)[0] + "_truth.csv", index=False)
    return df
