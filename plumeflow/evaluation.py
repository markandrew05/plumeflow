"""Evaluation helpers: manual-label export/comparison, kymographs, presence scoring."""
from __future__ import annotations

import math
import os
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from .config import Rect
from .flow import angular_error, circular_mean_deg
from .video import clamp_rect, read_video_info, resize

COMPASS = {"right": 0, "up-right": 45, "up": 90, "up-left": 135, "left": 180,
           "down-left": 225, "down": 270, "down-right": 315}


def parse_label(v) -> Optional[float]:
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == "":
        return None
    s = str(v).strip().lower()
    if s in COMPASS:
        return float(COMPASS[s])
    try:
        return float(s) % 360
    except ValueError:
        return None


def export_sample_frames(path: str, out_dir: str, every_s: float = 4.0, gap_s: float = 4.0,
                         roi: Optional[Rect] = None, start_frame: int = 1,
                         end_frame: Optional[int] = None, max_width: int = 960) -> str:
    """Frame pairs `gap_s` apart every `every_s` seconds, for manual direction labels.

    Writes side-by-side pairs, red/cyan overlays (earlier = red, later = cyan:
    motion runs from cyan toward red fringes) and `manual_labels_template.csv`.
    Fill `manual_direction` with right, up-right, up, ... or degrees (90 = up).
    """
    os.makedirs(out_dir, exist_ok=True)
    info = read_video_info(path, max_width)
    gap = max(1, int(round(info.fps * gap_s)))
    step = max(1, int(round(info.fps * every_s)))
    last = min(info.frame_count, end_frame or info.frame_count)
    cap = cv2.VideoCapture(path)
    rows = []
    for f in range(max(1, start_frame), last - gap, step):
        frames = []
        for k in (f, f + gap):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, im = cap.read()
            if not ok:
                break
            im = resize(im, info)
            if roi:
                x, y, w, h = clamp_rect(roi, info.proc_width, info.proc_height)
                im = im[y:y + h, x:x + w]
            frames.append(im)
        if len(frames) < 2:
            break
        a, b = frames
        cv2.imwrite(os.path.join(out_dir, f"sample_frame{f:05d}.png"),
                    np.hstack([a, np.full((a.shape[0], 6, 3), 255, np.uint8), b]))
        ga = cv2.equalizeHist(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY))
        gb = cv2.equalizeHist(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
        cv2.imwrite(os.path.join(out_dir, f"overlay_frame{f:05d}.png"),
                    cv2.resize(np.dstack([gb, gb, ga]), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        rows.append({"frame": f, "time_s": round(f / info.fps, 3), "gap_frames": gap,
                     "image": f"sample_frame{f:05d}.png", "manual_direction": ""})
    cap.release()
    p = os.path.join(out_dir, "manual_labels_template.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def evaluate_against_labels(measurements_csv: str, labels_csv: str, tolerance_deg: float = 45.0,
                            window: int = 7) -> pd.DataFrame:
    """Angular error between manual labels and magnitude-weighted mean estimates
    inside each labelled interval (frame, frame + gap_frames]. Frames without a
    detected plume are ignored."""
    m = pd.read_csv(measurements_csv)
    lab = pd.read_csv(labels_csv)
    out = []
    for _, r in lab.iterrows():
        truth = parse_label(r.get("manual_direction"))
        if truth is None:
            continue
        w = int(r["gap_frames"]) if "gap_frames" in r and not pd.isna(r["gap_frames"]) else window
        near = m[(m["frame"] > r["frame"]) & (m["frame"] <= r["frame"] + w) & m["direction_deg"].notna()]
        if near.empty:
            continue
        est = circular_mean_deg(near["direction_deg"], near["median_mag_px"])
        err = float(angular_error(est, truth))
        out.append({"frame": r["frame"], "time_s": r["time_s"], "manual_deg": truth,
                    "estimated_deg": round(est, 1), "abs_error_deg": round(err, 1),
                    "agree": err <= tolerance_deg})
    return pd.DataFrame(out)


def score_presence(pred: pd.Series, truth: pd.Series) -> dict:
    """Precision / recall / accuracy of plume-present decisions."""
    p, t = pred.astype(bool).values, truth.astype(bool).values
    tp, fp = int((p & t).sum()), int((p & ~t).sum())
    fn, tn = int((~p & t).sum()), int((~p & ~t).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "accuracy": (tp + tn) / max(len(p), 1)}


def kymographs(path: str, roi: Rect, out_dir: str, start_frame: int = 0,
               end_frame: Optional[int] = None, every: int = 5, max_width: int = 960) -> dict:
    """Space-time images: a vertical strip (time left->right; streaks rising to
    the right = upward motion) and a horizontal strip (time top->bottom;
    streaks drifting left going down = leftward motion) through the ROI centre."""
    info = read_video_info(path, max_width)
    x, y, w, h = clamp_rect(roi, info.proc_width, info.proc_height)
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    vcols, hrows = [], []
    i, last = start_frame, end_frame or info.frame_count
    try:
        while i < last:
            if every <= 1 or (i - start_frame) % every == 0:
                ok, fr = cap.read()
                if not ok:
                    break
                g = cv2.cvtColor(resize(fr, info), cv2.COLOR_BGR2GRAY)
                cx, cy = x + w // 2, y + h // 2
                vcols.append(g[y:y + h, max(x, cx - w // 12):cx + w // 12 + 1].mean(axis=1))
                hrows.append(g[max(y, cy - h // 12):cy + h // 12 + 1, x:x + w].mean(axis=0))
            elif not cap.grab():
                break
            i += 1
    finally:
        cap.release()
    if not vcols:
        raise ValueError("No frames in the requested range")
    os.makedirs(out_dir, exist_ok=True)
    kv = cv2.equalizeHist(np.uint8(np.array(vcols).T))
    kh = cv2.equalizeHist(np.uint8(np.array(hrows)))
    pv, ph = os.path.join(out_dir, "kymograph_vertical.png"), os.path.join(out_dir, "kymograph_horizontal.png")
    cv2.imwrite(pv, cv2.resize(kv, (kv.shape[1] * 2, kv.shape[0] * 3), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(ph, cv2.resize(kh, (kh.shape[1] * 3, kh.shape[0]), interpolation=cv2.INTER_NEAREST))
    return {"vertical": pv, "horizontal": ph}
