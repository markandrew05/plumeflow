"""End-to-end analysis of one video."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd

from .calibration import Calibrator
from .config import AnalysisConfig, Rect
from .detection import AlwaysPresent, PresenceGate, build_detector
from .flow import (HIST_BINS, MAX_MODES, NAN_STATS, circular_mean_deg, compute_flow,
                   direction_histogram, direction_jitter, histogram_modes, phase_shift,
                   summarise_flow, texture_strength, to_gray)
from .tracking import PlumeTracker
from .video import (VideoInfo, clamp_rect, get_frame, iter_frames, preview_with_grid,
                    read_video_info, rect_mask)
from .approach import ApproachWatcher, ash_front, summarise_approach
from .directions import DirectionTracker
from .visualize import annotate, make_plots

log = logging.getLogger("plumeflow")


@dataclass
class AnalysisResult:
    info: VideoInfo
    config: AnalysisConfig
    table: pd.DataFrame
    summary: dict
    processing_time_s: float
    outputs: dict = field(default_factory=dict)


def _crop(a, r: Rect):
    x, y, w, h = r
    return a[y:y + h, x:x + w]


def _moving_ash_fraction(a, b, detector, ignore, box, cfg) -> float:
    ga, gb = to_gray(a, cfg.blur_ksize), to_gray(b, cfg.blur_ksize)
    fl = compute_flow(_crop(ga, box), _crop(gb, box), cfg)
    moving = np.hypot(fl[..., 0], fl[..., 1]) > cfg.motion_threshold
    if cfg.flow_method == "lucas_kanade":
        k_sp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        moving = cv2.dilate(moving.astype(np.uint8), k_sp) > 0
    ash = _crop(detector.mask(b, ignore), box) > 0
    return float((ash & moving & (_crop(ignore, box) == 0)).mean())


def _rolling_slope(t: np.ndarray, v: np.ndarray, win: int) -> np.ndarray:
    """Centred least-squares slope dv/dt over `win` valid samples (NaN-aware)."""
    out = np.full(len(v), np.nan)
    half = max(2, win // 2)
    for i in range(len(v)):
        if np.isnan(v[i]):
            continue
        lo, hi = max(0, i - half), min(len(v), i + half + 1)
        tt, vv = t[lo:hi], v[lo:hi]
        ok = ~np.isnan(vv)
        if ok.sum() >= 3:
            tk, vk = tt[ok], vv[ok]
            dt = tk - tk.mean()
            denom = float((dt * dt).sum())
            if denom > 0:
                out[i] = float((dt * (vk - vk.mean())).sum() / denom)
    return out


def analyze(video_path: str, cfg: AnalysisConfig, out_dir: str = "results",
            progress: Optional[Callable[[int, int], None]] = None) -> AnalysisResult:
    cfg.validate()
    os.makedirs(out_dir, exist_ok=True)
    info = read_video_info(video_path, cfg.max_width)
    W, H = info.proc_width, info.proc_height
    roi = clamp_rect(cfg.roi, W, H)
    ref_roi = clamp_rect(cfg.reference_roi, W, H) if cfg.reference_roi else None
    ignore_regions = [clamp_rect(r, W, H) for r in cfg.ignore_regions]
    ignore = rect_mask((H, W), ignore_regions)
    end = min(cfg.end_frame or info.frame_count, info.frame_count)

    detector = build_detector(cfg.detection, lambda i: get_frame(video_path, i, cfg.max_width),
                              cfg.start_frame, ignore)
    d = cfg.detection
    on_f, off_f = d.present_on_fraction, d.present_off_fraction
    baseline = None
    if detector and d.adaptive_presence and d.background_frames:
        fr = []
        for i in d.background_frames:
            a = get_frame(video_path, i, cfg.max_width)
            b = get_frame(video_path, min(i + cfg.frame_step, info.frame_count - 1), cfg.max_width)
            fr.append(_moving_ash_fraction(a, b, detector, ignore, roi, cfg))
        baseline = max(fr)
        on_f = max(on_f, 1.5 * baseline + 0.02)
        off_f = max(off_f, baseline + 0.01)
        log.info("presence baseline %.3f -> on %.3f / off %.3f", baseline, on_f, off_f)
    gate = PresenceGate(on_f, min(off_f, on_f), d.min_frames_on, d.min_frames_off) if detector else AlwaysPresent()
    tracker = PlumeTracker(roi, (H, W), cfg.tracking) if (cfg.tracking.enabled and detector) else None
    cal = Calibrator(cfg.calibration, info.fps, cfg.frame_step)
    log.info("video %s: %dx%d -> %dx%d, %.2f fps, %d frames", video_path, info.width, info.height,
             W, H, info.fps, info.frame_count)
    log.info("flow=%s detector=%s tracking=%s calibration(time=%s, space=%s)", cfg.flow_method,
             d.method, bool(tracker), cal.is_real_time, cal.has_space)

    writer = None
    video_out = os.path.join(out_dir, "annotated.mp4")
    if cfg.write_video:
        writer = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"),
                                 info.fps / cfg.frame_step, (W, H))

    frames = iter_frames(video_path, info, cfg.start_frame, end, cfg.frame_step)
    try:
        _, prev = next(frames)
    except StopIteration:
        raise ValueError("No frames in the requested range")
    prev_gray = to_gray(prev, cfg.blur_ksize)
    win = cfg.lk.win_size if cfg.flow_method == "lucas_kanade" else cfg.flow.winsize
    pad = win * 2
    n_total = max(1, (end - cfg.start_frame) // cfg.frame_step)
    rows = []
    run_hist = np.zeros(HIST_BINS)
    dtrack = DirectionTracker.for_step(cfg.frame_step)
    watcher = ApproachWatcher(H) if cfg.looking_down else None
    top_was_clipped = False
    absent_steps = 0
    prev_top_y = np.nan
    col_rise_px = 0.0
    is_sparse = cfg.flow_method == "lucas_kanade"
    k_sparse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)) if is_sparse else None
    t0 = time.perf_counter()

    for k, (idx, frame) in enumerate(frames):
        gray = to_gray(frame, cfg.blur_ksize)
        box = tracker.rect() if tracker else roi
        bx, by, bw, bh = box

        ash = detector.mask(frame, ignore) if detector else None

        cam_dx = cam_dy = 0.0
        if ref_roi:
            cam_dx, cam_dy, _ = phase_shift(_crop(prev_gray, ref_roi), _crop(gray, ref_roi))

        # flow on a padded window around the box
        wx0, wy0 = max(0, bx - pad), max(0, by - pad)
        wx1, wy1 = min(W, bx + bw + pad), min(H, by + bh + pad)
        flow_win = compute_flow(prev_gray[wy0:wy1, wx0:wx1], gray[wy0:wy1, wx0:wx1], cfg)
        flow_win[..., 0] -= cam_dx
        flow_win[..., 1] -= cam_dy
        flow_box = flow_win[by - wy0:by - wy0 + bh, bx - wx0:bx - wx0 + bw]

        # presence = share of the box that is ash AND moving (static terrain,
        # sky and text cannot trigger it)
        if ash is not None:
            moving = np.hypot(flow_box[..., 0], flow_box[..., 1]) > cfg.motion_threshold
            if is_sparse:
                moving = cv2.dilate(moving.astype(np.uint8), k_sparse) > 0
            ash_fraction = float(((_crop(ash, box) > 0) & moving & (_crop(ignore, box) == 0)).mean())
        else:
            ash_fraction = 1.0
        present = gate.update(ash_fraction)

        state = None
        if tracker is not None:
            if present:
                state = tracker.update(ash, flow_win, (wx0, wy0), sparse=is_sparse)
            elif absent_steps + 1 >= cfg.tracking.lost_after:
                tracker.reset()
        top_y, top_x = np.nan, np.nan
        if state is not None and state.tracked:
            top_y, top_x = state.top_y, state.top_x
        elif present and ash is not None:
            rows_with_ash = np.where((_crop(ash, box) > 0).any(axis=1))[0]
            if len(rows_with_ash):
                top_y = float(by + rows_with_ash[0])
                top_x = float(bx + np.nonzero(_crop(ash, box)[rows_with_ash[0]])[0].mean())
        # the top is "clipped" when it touches the frame edge or an ignore region
        top_clipped = False
        if not np.isnan(top_y):
            ty, tx = int(top_y), int(np.clip(top_x, 0, W - 1))
            above = ignore[max(0, ty - 3):ty, tx]
            top_clipped = ty <= 2 or bool((above > 0).any())
        # once the true top has left the view, any later "top" is only the
        # highest visible part: keep flagging it until the plume disappears
        if present and (top_clipped or top_was_clipped):
            top_clipped = top_was_clipped = True
        elif not present:
            top_was_clipped = False

        if present:
            absent_steps = 0
            if not np.isnan(top_y) and not np.isnan(prev_top_y) and not top_clipped:
                dh = max(0.0, prev_top_y - top_y)
                if dh > 0:
                    col_rise_px = 0.65 * col_rise_px + 0.35 * dh if col_rise_px > 0 else dh
            elif top_clipped and col_rise_px > 0:
                col_rise_px *= 0.992
            if not np.isnan(top_y):
                prev_top_y = top_y

            ash_box = (_crop(tracker.region, box).astype(np.uint8) * 255
                       if (tracker is not None and tracker.region is not None)
                       else (_crop(ash, box) if ash is not None else None))

            if col_rise_px > cfg.motion_threshold and ash_box is not None and not cfg.looking_down:
                rx0, _, rw, _ = roi
                sx0, sx1 = max(0, rx0 - bx), min(bw, rx0 + rw - bx)
                if sx1 > sx0:
                    stem_mag = np.hypot(flow_box[:, sx0:sx1, 0], flow_box[:, sx0:sx1, 1])
                    stem_sel = (ash_box[:, sx0:sx1] > 0) & (
                        stem_mag > (1e-6 if is_sparse else cfg.motion_threshold)
                    )
                    if stem_sel.any():
                        med_up = float(np.median(-flow_box[:, sx0:sx1, 1][stem_sel]))
                        if med_up < 0.5 * col_rise_px:
                            fy_stem = flow_box[:, sx0:sx1, 1]
                            fy_stem[stem_sel] = np.minimum(fy_stem[stem_sel], -col_rise_px)

            valid = _crop(ignore, box) == 0
            stats = summarise_flow(
                flow_box, cfg.motion_threshold,
                texture_strength(_crop(prev_gray, box)), cfg.texture_threshold,
                ash_box if (ash is not None and d.stats_on_ash_only) else None,
                valid)
            # steady directions: replace the frame-by-frame ones with the
            # tracked ones so arrows and dir* columns don't flicker
            modes = dtrack.update(flow_box, stats["_sel"], (bx, by))
            stats["_modes"] = [dict(m, cx=m["cx"] - bx, cy=m["cy"] - by) for m in modes]
            stats["n_directions"] = len(modes)
            for i in range(1, MAX_MODES + 1):
                m = modes[i - 1] if i <= len(modes) else None
                for key in ("deg", "share", "speed_px"):
                    stats[f"dir{i}_{key}"] = m[key] if m else np.nan
        else:
            absent_steps += 1
            stats = dict(NAN_STATS)
            if absent_steps >= cfg.tracking.lost_after:
                dtrack.reset()
                prev_top_y = np.nan
                col_rise_px = 0.0

        front_y, front_reg = np.nan, None
        if cfg.looking_down and present and ash is not None:
            front_y, front_reg = ash_front(prev_gray, gray, ash, box, ignore, cfg.motion_threshold)
        front_adv, approaching = watcher.update(front_y, present) if watcher else (np.nan, False)

        clock = cal.clock(idx)
        row = {
            "frame": idx, "time_s": round(idx / info.fps, 4),
            "real_time_s": round((idx - cfg.start_frame) * cal.seconds_per_frame, 3) if cal.is_real_time else np.nan,
            "clock": clock.strftime("%H:%M:%S") if clock is not None else "",
            "plume_present": bool(present), "ash_fraction": round(ash_fraction, 4),
            "box_x": bx, "box_y": by, "box_w": bw, "box_h": bh,
            "tracked": bool(state.tracked) if state is not None else False,
            "plume_top_y": top_y, "plume_top_clipped": top_clipped, "front_y": front_y,
            "front_advance_px": front_adv, "approaching": bool(approaching),
            **{k: v for k, v in stats.items() if not k.startswith("_")},
            "camera_dx_px": cam_dx, "camera_dy_px": cam_dy,
        }
        if present and "_hist" in stats:
            run_hist += stats["_hist"]
        if cal.has_space and present:
            row["speed_m_s"] = cal.speed_m_s(stats["median_mag_px"])
            row["dx_m_s"] = cal.speed_m_s(stats["dx_px"])
            row["up_m_s"] = cal.speed_m_s(stats["vertical_up_px"])
            for i in range(1, MAX_MODES + 1):
                v = stats.get(f"dir{i}_speed_px", np.nan)
                row[f"dir{i}_speed_m_s"] = cal.speed_m_s(v) if not np.isnan(v) else np.nan
        else:
            row["speed_m_s"] = row["dx_m_s"] = row["up_m_s"] = np.nan
            for i in range(1, MAX_MODES + 1):
                row[f"dir{i}_speed_m_s"] = np.nan
        row["plume_top_height_m"] = cal.height_above_vent(top_y) if (cal.has_space and not np.isnan(top_y)) else np.nan
        rows.append(row)

        if writer is not None:
            outline = tracker.region if (tracker is not None and tracker.region is not None and present) else ash
            writer.write(annotate(frame, box, flow_box, stats, row, outline, ignore_regions, ref_roi,
                                  cfg.arrow_step, cfg.arrow_scale, cfg.motion_threshold,
                                  cfg.draw_ash_outline, simple=cfg.overlay == "simple",
                                  front=(front_y, front_reg, approaching) if watcher else None,
                                  flow_viz=cfg.flow_viz, flow_method=cfg.flow_method))
        prev_gray = gray
        if progress:
            progress(k + 1, n_total)
        elif (k + 1) % 100 == 0:
            log.info("processed %d/%d steps", k + 1, n_total)

    elapsed = time.perf_counter() - t0
    if writer is not None:
        writer.release()
    if not rows:
        raise ValueError("Need at least two frames to compute motion")

    df = _postprocess(pd.DataFrame(rows), cfg, cal)
    csv_path = os.path.join(out_dir, "measurements.csv")
    df.to_csv(csv_path, index=False, float_format="%.4f")

    result = AnalysisResult(info=info, config=cfg, table=df, summary={}, processing_time_s=elapsed)
    result.summary = summarise(result, cal)
    result.summary.update(summarise_directions(result.table, run_hist))
    result.summary["approach"] = (summarise_approach(df, H, _label_time) if watcher
                                  else {"checked": False, "detected": False})
    result.summary["presence_thresholds"] = {"on": round(on_f, 4), "off": round(min(off_f, on_f), 4),
                                             "baseline": None if baseline is None else round(baseline, 4)}
    result.outputs["csv"] = csv_path
    if writer is not None:
        result.outputs["video"] = video_out
    time_col, time_label = ("real_time_s", "Real time since start (s)") if cal.is_real_time else ("time_s", "Video time (s)")
    result.outputs.update(make_plots(df, out_dir, time_col, time_label))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(result.summary, f, indent=2, default=str)
    cfg.save(os.path.join(out_dir, "config_used.json"))
    cv2.imwrite(os.path.join(out_dir, "roi_preview.png"),
                preview_with_grid(prev, [roi] + ([ref_roi] if ref_roi else []) + ignore_regions))
    result.outputs.update(summary=os.path.join(out_dir, "summary.json"),
                          config=os.path.join(out_dir, "config_used.json"))
    log.info("done in %.1f s (%.1f steps/s)", elapsed, len(df) / max(elapsed, 1e-9))
    return result


def _postprocess(df: pd.DataFrame, cfg: AnalysisConfig, cal: Calibrator) -> pd.DataFrame:
    win = max(1, cfg.smooth_window)
    df["median_mag_px_per_s"] = df["median_mag_px"] / cal.seconds_per_step
    for c in ["dx_px", "vertical_up_px", "median_mag_px", "active_fraction", "plume_top_y",
              "plume_top_height_m"]:
        df[c + "_smooth"] = df[c].rolling(win, center=True, min_periods=1).median()
        df.loc[df[c].isna(), c + "_smooth"] = np.nan
    dx_s = df["dx_px_smooth"].to_numpy()
    up_s = df["vertical_up_px_smooth"].to_numpy()
    valid = ~(np.isnan(dx_s) | np.isnan(up_s))
    dir_s = np.full(len(df), np.nan)
    dir_s[valid] = (np.degrees(np.arctan2(up_s[valid], dx_s[valid])) + 360.0) % 360.0
    df["direction_deg_smooth"] = dir_s
    t = (df["real_time_s"] if cal.is_real_time else df["time_s"]).values.astype(float)
    free = ~df["plume_top_clipped"].astype(bool).values   # tops at the frame edge are not real tops
    top_free = np.where(free, df["plume_top_y_smooth"].values.astype(float), np.nan)
    df["top_rise_px_per_s"] = -_rolling_slope(t, top_free, win)
    if cal.has_space:
        h_free = np.where(free, df["plume_top_height_m_smooth"].values.astype(float), np.nan)
        df["top_rise_m_s"] = _rolling_slope(t, h_free, win)
    else:
        df["top_rise_m_s"] = np.nan
    return df


MULTI_AT_ONCE_PERCENT = 25.0   # several directions in at least this share of plume steps


def _label_time(row) -> str:
    c = row.get("clock")
    if isinstance(c, str) and c:
        return c
    t = float(row["time_s"])
    return f"{int(t // 60)}:{int(t % 60):02d}"


def summarise_directions(df: pd.DataFrame, run_hist: np.ndarray) -> dict:
    """Describe how the plume's direction behaves.

    direction_pattern:
      "single"            - one main direction
      "several_at_once"   - at many moments the ash moves several ways at the
                            same time (e.g. a rising column with ash spreading
                            sideways); directions = typical set at such moments
      "changed_over_time" - one direction at a time, but it changed during the
                            video; directions are listed in time order with the
                            moment each became the main one
    """
    p = df[df["plume_present"]] if "plume_present" in df else df.iloc[0:0]
    out = {"direction_pattern": "single", "directions": [], "multi_direction_percent": None,
           "median_direction_spread": None}
    if not len(p) or "n_directions" not in p:
        return out
    multi = float((p["n_directions"] >= 2).mean()) * 100
    sp = p["direction_spread"].dropna()
    out["multi_direction_percent"] = round(multi, 1)
    out["median_direction_spread"] = round(float(sp.median()), 3) if len(sp) else None

    if multi >= MULTI_AT_ONCE_PERCENT:
        # directions that occur together: histogram of the per-step modes
        m = p[p["n_directions"] >= 2]
        ang, w = [], []
        for i in range(1, MAX_MODES + 1):
            ok = m[f"dir{i}_deg"].notna()
            ang += list(m.loc[ok, f"dir{i}_deg"]); w += list(m.loc[ok, f"dir{i}_share"])
        modes = histogram_modes(direction_histogram(np.array(ang), np.array(w)), min_share=0.15)
        if len(modes) >= 2:
            out["direction_pattern"] = "several_at_once"
            out["directions"] = [{"deg": round(d, 1), "share": round(sh, 3)} for d, sh in modes]
            return out

    modes = histogram_modes(run_hist, min_share=0.15, min_sep_deg=60.0)
    dirs = []
    for d, sh in modes:
        near = p[(np.abs((p["direction_deg"] - d + 180) % 360 - 180) < 30)]
        entry = {"deg": round(d, 1), "share": round(sh, 3)}
        if len(near):
            first = near.iloc[max(0, int(0.1 * len(near)) - 1)]   # robust "from" moment
            entry.update(from_frame=int(first["frame"]), from_label=_label_time(first),
                         order=float(near["frame"].median()))
        dirs.append(entry)
    if len(dirs) >= 2 and all("order" in d for d in dirs):
        dirs.sort(key=lambda d: d["order"])
        out["direction_pattern"] = "changed_over_time"
    for d in dirs:
        d.pop("order", None)
    out["directions"] = dirs
    return out


def summarise(res: AnalysisResult, cal: Optional[Calibrator] = None) -> dict:
    df, cfg = res.table, res.config
    cal = cal or Calibrator(cfg.calibration, res.info.fps, cfg.frame_step)
    p = df[df["plume_present"]]
    first = p.iloc[0] if len(p) else None

    def med(c):
        return round(float(p[c].median()), 3) if len(p) and p[c].notna().any() else None

    s = {
        "video": os.path.basename(res.info.path),
        "fps": round(res.info.fps, 3),
        "resolution_original": [res.info.width, res.info.height],
        "resolution_processed": [res.info.proc_width, res.info.proc_height],
        "frames_analysed": [cfg.start_frame, int(df["frame"].iloc[-1])],
        "frame_step": cfg.frame_step,
        "seconds_per_step": round(cal.seconds_per_step, 4),
        "time_base": "real (calibrated)" if cal.is_real_time else "video",
        "initial_roi_xywh": list(cfg.roi),
        "flow_method": cfg.flow_method,
        "detector": cfg.detection.method,
        "tracking": bool(cfg.tracking.enabled and cfg.detection.method != "none"),
        "steps_total": len(df),
        "steps_plume_present": int(len(p)),
        "plume_present_percent": round(100 * len(p) / max(len(df), 1), 1),
        "first_plume_frame": int(first["frame"]) if first is not None else None,
        "first_plume_time_s": float(first["time_s"]) if first is not None else None,
        "first_plume_clock": (first["clock"] or None) if first is not None else None,
        "median_dx_px_per_step": med("dx_px"),
        "median_up_px_per_step": med("vertical_up_px"),
        "median_magnitude_px_per_step": med("median_mag_px"),
        "mean_direction_deg": (round(circular_mean_deg(p["direction_deg"], p["median_mag_px"]), 1)
                               if len(p) else None),
        "direction_jitter_deg": round(direction_jitter(p["direction_deg"]), 2) if len(p) > 1 else None,
        "mean_ash_fraction_when_present": round(float(p["ash_fraction"].mean()), 3) if len(p) else None,
        "median_top_rise_px_per_s": med("top_rise_px_per_s"),
        "processing_time_s": round(res.processing_time_s, 2),
        "processing_steps_per_s": round(len(df) / max(res.processing_time_s, 1e-9), 1),
    }
    if cal.has_space:
        s.update({
            "metres_per_pixel": round(cal.metres_per_pixel, 2),
            "median_speed_m_s": med("speed_m_s"),
            "median_dx_m_s": med("dx_m_s"),
            "median_up_m_s": med("up_m_s"),
            "max_plume_top_m_above_vent": (round(float(p["plume_top_height_m"].max()), 0)
                                           if len(p) and p["plume_top_height_m"].notna().any() else None),
            "plume_top_left_frame": bool(p["plume_top_clipped"].any()) if len(p) else False,
            "plume_top_left_frame_clock": (p.loc[p["plume_top_clipped"], "clock"].iloc[0] or None)
                                          if len(p) and p["plume_top_clipped"].any() else None,
            "median_top_rise_m_s": med("top_rise_m_s"),
        })
    return s
