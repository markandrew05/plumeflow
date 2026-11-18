"""Annotated frames and result graphs."""
from __future__ import annotations

import math
import os
from typing import Dict, Optional

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .flow import image_angle_deg  # noqa: E402


_ANGLE_BGR = [
    tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
    for h in range(180)
]


def _angle_to_bgr(deg: float):
    return _ANGLE_BGR[int(deg / 2) % 180]


def _draw_direction_arrows(img, box, stats, colour=(40, 40, 230), outline=(255, 255, 255)):
    """One arrow per main direction (several when the ash moves several ways);
    returns True if anything was drawn."""
    x, y, w, h = box
    modes = stats.get("_modes") or []
    L = max(25.0, min(w, h) * 0.35)
    if len(modes) == 1:
        a = math.radians(modes[0]["deg"])
        c = (x + w // 2, y + h // 2)
        e = (int(c[0] + math.cos(a) * L), int(c[1] - math.sin(a) * L))
        cv2.arrowedLine(img, c, e, outline, 7, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(img, c, e, colour, 4, cv2.LINE_AA, tipLength=0.3)
        return True
    if len(modes) >= 2:
        for m in modes:
            a = math.radians(m["deg"])
            length = L * (0.55 + 0.6 * m["share"])
            c = (int(x + np.clip(m["cx"], 0, w)), int(y + np.clip(m["cy"], 0, h)))
            e = (int(c[0] + math.cos(a) * length), int(c[1] - math.sin(a) * length))
            t = max(2, int(2 + 4 * m["share"]))
            cv2.arrowedLine(img, c, e, outline, t + 3, cv2.LINE_AA, tipLength=0.3)
            cv2.arrowedLine(img, c, e, colour, t, cv2.LINE_AA, tipLength=0.3)
        return True
    dx, dy = stats.get("dx_px"), stats.get("dy_px")
    if dx is None or np.isnan(dx) or math.hypot(dx, dy) <= 1e-6:
        return False
    n = math.hypot(dx, dy)
    c = (x + w // 2, y + h // 2)
    e = (int(c[0] + dx / n * L), int(c[1] + dy / n * L))
    cv2.arrowedLine(img, c, e, outline, 7, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(img, c, e, colour, 4, cv2.LINE_AA, tipLength=0.3)
    return True


def _draw_front(img, front, colour=(0, 215, 255)):
    """Ash front line with small arrows pointing down the picture (towards
    the camera) while the ash is coming closer; returns True if drawn."""
    if not front:
        return False
    y, region, approaching = front
    if not approaching or y is None or np.isnan(y):
        return False
    y = int(y)
    xs = np.nonzero(region[min(y, region.shape[0] - 1)])[0] if region is not None else []
    x0, x1 = (int(xs.min()), int(xs.max())) if len(xs) else (0, img.shape[1] - 1)
    cv2.line(img, (x0, y), (x1, y), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(img, (x0, y), (x1, y), colour, 2, cv2.LINE_AA)
    n = max(2, (x1 - x0) // 120)
    for k in range(n):
        x = int(x0 + (k + 0.5) * (x1 - x0) / n)
        cv2.arrowedLine(img, (x, y - 6), (x, y + 18), (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.45)
        cv2.arrowedLine(img, (x, y - 6), (x, y + 18), colour, 2, cv2.LINE_AA, tipLength=0.45)
    return True


def _label(img, text, org, scale=0.5, fg=(255, 255, 255), bg=(0, 0, 0)):
    """Text on a solid rounded-ish background; org = top-left corner."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y), (x + tw + 12, y + th + base + 8), bg, -1)
    cv2.putText(img, text, (x + 6, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)
    return tw + 12, th + base + 8


def _draw_tracking_box(img, box, colour, present: bool = True):
    """Draw a clean tracking box with corner brackets so it stands out from raw video."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return
    cv2.rectangle(img, (x, y), (x + w, y + h), colour, 1, cv2.LINE_AA)
    c_len = max(8, min(18, min(w, h) // 4))
    t = 3 if present else 2
    x2, y2 = x + w, y + h
    for (cx, cy), (dx, dy) in (
        ((x, y), (1, 1)),
        ((x2, y), (-1, 1)),
        ((x, y2), (1, -1)),
        ((x2, y2), (-1, -1)),
    ):
        cv2.line(img, (cx, cy), (cx + dx * c_len, cy), colour, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * c_len), colour, t, cv2.LINE_AA)


def _draw_local_vectors(img, box, flow_box, arrow_step=20, arrow_scale=6.0,
                        motion_threshold=0.3, flow_method="farneback"):
    x, y, w, h = box
    if flow_method == "lucas_kanade":
        mag = np.hypot(flow_box[..., 0], flow_box[..., 1])
        nz = (mag > 1e-6).astype(np.uint8)
        n_lbl, _, stats_cc, centroids = cv2.connectedComponentsWithStats(nz)
        feats = []
        for lbl in range(1, n_lbl):
            cx, cy = int(round(centroids[lbl][0])), int(round(centroids[lbl][1]))
            if 0 <= cx < w and 0 <= cy < h:
                fx, fy = float(flow_box[cy, cx, 0]), float(flow_box[cy, cx, 1])
                feats.append((cx, cy, fx, fy, math.hypot(fx, fy)))
        moving = [f[4] for f in feats if f[4] >= motion_threshold]
        ref = float(np.median(moving)) if moving else 1.0
        for cx, cy, fx, fy, m in feats:
            p0 = (x + cx, y + cy)
            if m < motion_threshold:
                cv2.circle(img, p0, 2, (200, 200, 200), -1, cv2.LINE_AA)
                continue
            col = _angle_to_bgr(image_angle_deg(fx, fy))
            L = float(np.clip(12.0 * m / ref, 5.0, 24.0))   # same readable scale as the dense grid
            p1 = (int(round(p0[0] + fx / m * L)), int(round(p0[1] + fy / m * L)))
            cv2.arrowedLine(img, p0, p1, (0, 0, 0), 3, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(img, p0, p1, col, 1, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(img, p0, 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p0, 2, col, -1, cv2.LINE_AA)
        return
    s = max(4, int(arrow_step))
    pts = []
    for yy in range(s // 2, h, s):
        for xx in range(s // 2, w, s):
            fx, fy = flow_box[yy, xx]
            m = math.hypot(fx, fy)
            if m >= motion_threshold:
                pts.append((xx, yy, float(fx), float(fy), m))
    if not pts:
        return
    # Arrow length is relative to the typical motion in this frame, so slow plumes
    # (under 1 px per step) still show a readable field; direction and the relative
    # length between arrows are kept.
    ref = float(np.median([p[4] for p in pts])) or 1.0
    for xx, yy, fx, fy, m in pts:
        L = float(np.clip(12.0 * m / ref, 5.0, 24.0))
        p0 = (x + xx, y + yy)
        p1 = (int(round(p0[0] + fx / m * L)), int(round(p0[1] + fy / m * L)))
        cv2.arrowedLine(img, p0, p1, (0, 0, 0), 3, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(img, p0, p1, _angle_to_bgr(image_angle_deg(fx, fy)), 1,
                        cv2.LINE_AA, tipLength=0.35)


def _draw_flow_hsv(img, box, flow_box, motion_threshold=0.3, alpha=0.45):
    """Blend an HSV colour-wheel optical flow map inside `box` (hue = direction, value = speed)."""
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return
    fx, fy = flow_box[..., 0], flow_box[..., 1]
    mag = np.hypot(fx, fy)
    active = mag > motion_threshold
    if not np.any(active):
        return
    ang = (np.degrees(np.arctan2(-fy, fx)) + 360.0) % 360.0
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2.0).astype(np.uint8) % 180
    hsv[..., 1] = 220
    hsv[..., 2] = np.clip(mag * 32.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    roi = img[y:y + h, x:x + w]
    blended = cv2.addWeighted(roi, 1.0 - alpha, bgr, alpha, 0)
    roi[active] = blended[active]


def _annotate_simple(frame, box, stats, row, ash_mask=None, front=None,
                     flow_box=None, arrow_step=20, arrow_scale=6.0,
                     motion_threshold=0.3, flow_viz="summary",
                     flow_method="farneback"):
    """Plain overlay for non-specialists: outline, box, one arrow, short labels."""
    img = frame.copy()
    H, W = img.shape[:2]
    present = bool(row.get("plume_present", True))
    x, y, w, h = box
    if present and flow_box is not None:
        if flow_viz == "hsv":
            _draw_flow_hsv(img, box, flow_box, motion_threshold)
        elif flow_viz == "vectors":
            _draw_local_vectors(img, box, flow_box, arrow_step, arrow_scale,
                                motion_threshold, flow_method=flow_method)
    if ash_mask is not None and present:
        cnts, _ = cv2.findContours((ash_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (255, 0, 255), 1, cv2.LINE_AA)
    colour = (60, 200, 70) if present else (170, 170, 170)
    _draw_tracking_box(img, box, colour, present)
    if present:
        _draw_direction_arrows(img, box, stats)
    closer = present and _draw_front(img, front)
    # labels: time, method, state, speed / height
    t = row.get("clock") or f"{int(row['time_s'] // 60)}:{int(row['time_s'] % 60):02d}"
    m_tag = "LK sparse" if flow_method == "lucas_kanade" else "Farneback dense"
    lines = [f"{t}  {m_tag}"]
    if not present:
        lines.append("No ash in the box")
    else:
        deg = stats.get("direction_deg", np.nan)
        mag_px = stats.get("median_mag_px", np.nan)
        sp = row.get("speed_m_s", np.nan)
        if sp is not None and not np.isnan(sp):
            lines.append(f"Moving {sp:.0f} m/s")
        elif mag_px is not None and not np.isnan(mag_px):
            lines.append(f"Flow {mag_px:.1f} px/step" + (f" ({deg:.0f} deg)" if not np.isnan(deg) else ""))
        hm = row.get("plume_top_height_m", np.nan)
        if hm is not None and not np.isnan(hm):
            lines.append(("Top above " if row.get("plume_top_clipped") else "Top ") + f"{hm:,.0f} m")
        if len(stats.get("_modes") or []) >= 2:
            lines.append(f"Moving {len(stats['_modes'])} ways")
        if closer:
            lines.append("Coming towards the camera")
        if len(lines) == 1:
            lines.append("Ash cloud")
    px = 8 if (x + w / 2) > W / 2 else W - 8 - max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 12 for s in lines)
    py = 8
    for i, s in enumerate(lines):
        bg = (40, 40, 40) if i == 0 else ((60, 140, 60) if present else (90, 90, 90))
        _, lh = _label(img, s, (px, py), bg=bg)
        py += lh + 3
    return img


def annotate(frame: np.ndarray, box, flow_box: Optional[np.ndarray], stats: dict, row: dict,
             ash_mask: Optional[np.ndarray] = None, ignore_regions=(), reference_roi=None,
             arrow_step: int = 20, arrow_scale: float = 6.0, motion_threshold: float = 0.3,
             draw_ash: bool = True, simple: bool = False, front=None,
             flow_viz: str = "summary", flow_method: str = "farneback") -> np.ndarray:
    """`front` = (front_y, region, approaching) from the approach check, or None."""
    if simple:
        return _annotate_simple(frame, box, stats, row, ash_mask if draw_ash else None, front,
                                flow_box=flow_box, arrow_step=arrow_step,
                                arrow_scale=arrow_scale, motion_threshold=motion_threshold,
                                flow_viz=flow_viz, flow_method=flow_method)
    img = frame.copy()
    present = bool(row.get("plume_present", True))
    x, y, w, h = box

    if draw_ash and ash_mask is not None and present:
        cnts, _ = cv2.findContours((ash_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (255, 0, 255), 1, cv2.LINE_AA)
    for rx, ry, rw, rh in ignore_regions:
        cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), (60, 60, 160), 1)
    if reference_roi:
        rx, ry, rw, rh = reference_roi
        cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), (255, 180, 0), 1)

    colour = (0, 255, 0) if present else (150, 150, 150)
    _draw_tracking_box(img, box, colour, present)

    if present and flow_box is not None:
        if flow_viz == "hsv":
            _draw_flow_hsv(img, box, flow_box, motion_threshold)
        elif flow_viz == "vectors":
            _draw_local_vectors(img, box, flow_box, arrow_step, arrow_scale,
                                motion_threshold, flow_method=flow_method)
        _draw_direction_arrows(img, box, stats, colour=(0, 0, 255), outline=(0, 0, 0))
        top = row.get("plume_top_y")
        if top is not None and not np.isnan(top):
            cv2.line(img, (x, int(top)), (x + w, int(top)), (255, 255, 0), 1, cv2.LINE_AA)
        _draw_front(img, front)

    # text panel
    t = row.get("clock") or f"t = {row['time_s']:6.2f} s"
    lines = [f"frame {row['frame']}   {t}"]
    if not present:
        lines.append(f"NO PLUME DETECTED (ash {100 * row.get('ash_fraction', 0):.1f}% of box)")
    else:
        unit = "px/step"
        lines += [f"dx = {stats['dx_px']:+.2f}  up = {stats['vertical_up_px']:+.2f} {unit}",
                  f"|v| median = {stats['median_mag_px']:.2f} {unit}",
                  f"direction = {stats['direction_deg']:5.1f} deg (90 = up)",
                  *([("directions: " + ", ".join(f"{m['deg']:.0f} deg {100 * m['share']:.0f}%"
                                                for m in stats["_modes"]))]
                    if len(stats.get("_modes") or []) >= 2 else []),
                  f"ash in box = {100 * row.get('ash_fraction', 1):.0f}%",
                  *([f"front {row['front_advance_px']:+.0f} px down" + (" -> COMING CLOSER" if row.get("approaching") else "")]
                    if not np.isnan(row.get("front_advance_px", np.nan)) else [])]
        if not np.isnan(row.get("speed_m_s", np.nan)):
            lines.append(f"speed approx. {row['speed_m_s']:.1f} m/s (calibrated)")
        if not np.isnan(row.get("plume_top_height_m", np.nan)):
            pre = ">=" if row.get("plume_top_clipped") else "approx."
            lines.append(f"top {pre} {row['plume_top_height_m']:.0f} m above vent")
    pad, lh = 8, 17
    bw = 10 + 7 * max(len(s) for s in lines)
    bh = pad * 2 + lh * len(lines)
    H, W = img.shape[:2]
    # put the panel in the top corner farthest from the box
    px = 5 if (x + w / 2) > W / 2 else W - bw - 5
    py = 5
    px0, py0 = max(0, px), max(0, py)
    px1, py1 = min(W, px + bw), min(H, py + bh)
    if px1 > px0 and py1 > py0:
        img[py0:py1, px0:px1] = (img[py0:py1, px0:px1] * 0.45).astype(np.uint8)
    for i, s in enumerate(lines):
        col = (80, 80, 255) if (not present and i == 1) else (255, 255, 255)
        cv2.putText(img, s, (px + pad, py + pad + lh * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, col, 1, cv2.LINE_AA)
    return img


def _shade_absent(ax, df: pd.DataFrame, x: str):
    if "plume_present" not in df or df["plume_present"].all():
        return
    absent = ~df["plume_present"].astype(bool).values
    t = df[x].values
    start = None
    for i, a in enumerate(absent):
        if a and start is None:
            start = t[i]
        if (not a or i == len(absent) - 1) and start is not None:
            ax.axvspan(start, t[i], color="#d5d8dc", alpha=0.6, lw=0)
            start = None


def make_plots(df: pd.DataFrame, out_dir: str, time_col: str = "time_s",
               time_label: str = "Video time (s)", speed_unit: str = "px/step") -> Dict[str, str]:
    out: Dict[str, str] = {}
    t = df[time_col]

    def save(fig, name):
        p = os.path.join(out_dir, name)
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        out[name[:-4]] = p

    note = " (grey = no plume detected)" if "plume_present" in df and not df["plume_present"].all() else ""

    fig, ax = plt.subplots(figsize=(8, 3.2))
    _shade_absent(ax, df, time_col)
    ax.plot(t, df["median_mag_px"], color="#9aa5b1", lw=0.8, label="per step")
    ax.plot(t, df["median_mag_px_smooth"], color="#c0392b", lw=2, label="smoothed")
    ax.set(xlabel=time_label, ylabel=f"Median displacement ({speed_unit})",
           title="Motion magnitude" + note)
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    save(fig, "plot_magnitude.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    _shade_absent(ax, df, time_col)
    ax.plot(t, df["dx_px_smooth"], color="#2471a3", lw=2, label="horizontal (+ right)")
    ax.plot(t, df["vertical_up_px_smooth"], color="#d68910", lw=2, label="vertical (+ up)")
    ax.plot(t, df["dx_px"], color="#2471a3", lw=0.6, alpha=0.35)
    ax.plot(t, df["vertical_up_px"], color="#d68910", lw=0.6, alpha=0.35)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel=time_label, ylabel=f"Displacement ({speed_unit})",
           title="Horizontal and vertical motion components" + note)
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    save(fig, "plot_components.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    _shade_absent(ax, df, time_col)
    ax.scatter(t, df["direction_deg"], s=4, color="#9aa5b1", label="per step")
    ax.plot(t, df["direction_deg_smooth"], color="#7d3c98", lw=2, label="smoothed")
    ax.set(xlabel=time_label, ylabel="Direction (deg, 90 = up)",
           title="Apparent motion direction" + note, ylim=(0, 360))
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    save(fig, "plot_direction.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    _shade_absent(ax, df, time_col)
    ax.plot(t, 100 * df["ash_fraction"], color="#117a65", lw=1.5, label="ash in box")
    ax.plot(t, 100 * df["active_fraction"], color="#9aa5b1", lw=1, label="moving pixels in box")
    ax.set(xlabel=time_label, ylabel="% of box", title="Plume presence and visible spread")
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    save(fig, "plot_presence.png")

    if df["plume_top_y"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 3.2))
        _shade_absent(ax, df, time_col)
        if df["plume_top_height_m"].notna().any():
            ax.plot(t, df["plume_top_height_m"], ".", color="#9aa5b1", ms=3)
            ax.plot(t, df["plume_top_height_m_smooth"], color="#117a65", lw=2)
            ax.set_ylabel("Plume top (m above vent, rough)")
        else:
            ax.plot(t, -df["plume_top_y"], ".", color="#9aa5b1", ms=3)
            ax.plot(t, -df["plume_top_y_smooth"], color="#117a65", lw=2)
            ax.set_ylabel("Plume top (-pixel row, up = higher)")
        ax.set(xlabel=time_label, title="Plume-top height (tracked edge)" + note)
        ax.grid(alpha=0.3)
        save(fig, "plot_plume_top.png")

    d = df[df["direction_deg"].notna()]
    if len(d):
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(111, projection="polar")
        ax.hist(np.radians(d["direction_deg"]), bins=np.linspace(0, 2 * np.pi, 25),
                weights=d["median_mag_px"], color="#c0392b", alpha=0.75)
        ax.set_title("Direction rose (weighted by magnitude)", fontsize=10)
        ax.set_yticklabels([])
        save(fig, "plot_direction_rose.png")
    return out
