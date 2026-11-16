"""
Validate plumeflow on synthetic videos whose true motion is known.

Runs (fixed ROI unless stated):
  A  clean video, full method (motion + texture mask)
  B  clean video, ablation: no texture mask
  C  shaky camera (2 px jitter), no compensation
  D  shaky camera, reference-ROI shake compensation
  E  eruption onset at 3 s + white cumulus beside the plume, heuristic ash
     detection, presence check and plume tracking from a vent box

Writes results_validation/validation_summary.csv (+ per-run folders).
"""
import os

import numpy as np
import pandas as pd

from plumeflow import (AnalysisConfig, DetectionConfig, analyze, angular_error,
                       direction_jitter, score_presence)
from plumeflow.synthetic import DEFAULT_ROI, VENT_ROI, generate

OUT = "results_validation"
REF_ROI = (20, 362, 600, 34)  # static grassy foreground
VIDEOS = {
    "clean": ("sample_data/synthetic_plume.mp4", dict()),
    "shaky": ("sample_data/synthetic_plume_shaky.mp4", dict(shake=2.0)),
    "onset": ("sample_data/synthetic_onset_cloud.mp4", dict(onset_s=3.0, white_cloud=True)),
}


def score(res, truth, label):
    m = res.table.merge(truth, on="frame")
    scored = m[(m["frame"] > 40) & m["plume_present"]]
    err = angular_error(scored["direction_deg"], scored["true_direction_deg"])
    err_s = angular_error(scored["direction_deg_smooth"], scored["true_direction_deg"])
    true_mag = np.hypot(scored["true_dx"], scored["true_dy"])
    row = {
        "run": label, "steps_scored": len(scored),
        "dir_MAE_deg": round(float(err.mean()), 1),
        "dir_median_AE_deg": round(float(np.median(err)), 1),
        "dir_MAE_smoothed_deg": round(float(err_s.mean()), 1),
        "agree_within_22.5deg_%": round(100 * float((err <= 22.5).mean()), 1),
        "agree_within_45deg_%": round(100 * float((err <= 45).mean()), 1),
        "speed_ratio_median": round(float(np.median(scored["median_mag_px"] / true_mag)), 2),
        "dir_jitter_deg": round(direction_jitter(scored["direction_deg"]), 2),
        "processing_steps_per_s": round(len(res.table) / res.processing_time_s, 1),
    }
    if res.config.detection.method != "none":
        pres = score_presence(m["plume_present"], m["plume_visible"])
        onset = truth.loc[truth["plume_visible"], "time_s"].iloc[0]
        top = m[m["plume_top_y"].notna() & m["true_top_y"].notna() & ~m["plume_top_clipped"]
                & (m["true_top_y"] > 3)]
        row.update({
            "presence_precision": round(pres["precision"], 3),
            "presence_recall": round(pres["recall"], 3),
            "onset_true_s": round(float(onset), 2),
            "onset_detected_s": res.summary["first_plume_time_s"],
            "top_y_median_abs_err_px": round(float(np.median(np.abs(top["plume_top_y"] - top["true_top_y"]))), 1),
            "box_right_edge_max_px": int((m["box_x"] + m["box_w"]).max()),
        })
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    truths = {}
    for k, (path, kw) in VIDEOS.items():
        if not os.path.exists(path):
            generate(path, **kw)
        truths[k] = pd.read_csv(path.rsplit(".", 1)[0] + "_truth.csv")
    none = DetectionConfig(method="none")
    runs = [
        ("A_clean_full", "clean", AnalysisConfig(roi=DEFAULT_ROI, detection=none)),
        ("B_clean_no_texture_mask", "clean",
         AnalysisConfig(roi=DEFAULT_ROI, detection=none, texture_threshold=0, write_video=False)),
        ("C_shaky_uncompensated", "shaky", AnalysisConfig(roi=DEFAULT_ROI, detection=none, write_video=False)),
        ("D_shaky_ref_compensated", "shaky",
         AnalysisConfig(roi=DEFAULT_ROI, detection=none, reference_roi=REF_ROI)),
        ("E_onset_cloud_tracking", "onset",
         AnalysisConfig(roi=VENT_ROI, detection=DetectionConfig(method="heuristic", background_frames=[5, 20]))),
    ]
    rows = []
    for name, vid, cfg in runs:
        res = analyze(VIDEOS[vid][0], cfg, os.path.join(OUT, name))
        rows.append(score(res, truths[vid], name))
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "validation_summary.csv"), index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
