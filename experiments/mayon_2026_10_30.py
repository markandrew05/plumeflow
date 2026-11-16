"""Reproduce the Mayon 30 Oct 2026 experiment (PHIVOLCS Lignon Hill camera).

    python experiments/mayon_2026_10_30.py

Runs the tracked plume analysis (configs/mayon_2026-10-30.json), a cloud-only
comparison region, and draws results_mayon_2026-10-30/experiment_overview.png
comparing the results with the PHIVOLCS report (plume ~3,000 m above the
crater, drifting west-southwest).
"""
import json
import os
import sys

import cv2
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plumeflow import AnalysisConfig, DetectionConfig, TrackingConfig, analyze  # noqa: E402

VIDEO = "sample_data/mayon_2026-10-30/mayon_eruption_2026-10-30_inquirer.mp4"
OUT = "results_mayon_2026-10-30"
CLOUD_ROI = (5, 100, 95, 65)          # cumulus only, left of the plume


def main():
    cfg = AnalysisConfig.load("configs/mayon_2026-10-30.json")
    res = analyze(VIDEO, cfg, OUT)
    ccfg = AnalysisConfig.load("configs/mayon_2026-10-30.json")
    ccfg.roi = CLOUD_ROI
    ccfg.detection = DetectionConfig(method="none")
    ccfg.tracking = TrackingConfig(enabled=False)
    ccfg.write_video = False
    cloud = analyze(VIDEO, ccfg, os.path.join(OUT, "cloud_roi"))

    df = res.table.copy()
    df["t"] = pd.to_datetime("2026-10-30 " + df["clock"])
    cdf = cloud.table.copy()
    cdf["t"] = pd.to_datetime("2026-10-30 " + cdf["clock"])
    p = df[df["plume_present"]]
    free = p[~p["plume_top_clipped"]]
    cross = free[free["plume_top_height_m_smooth"] >= 3000]
    crossed = cross["clock"].iloc[0] if len(cross) else None

    cap = cv2.VideoCapture(os.path.join(OUT, "annotated.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 170)
    _, frame = cap.read()

    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])
    ax = fig.add_subplot(gs[0, 0:2]); ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title("Tracked plume (green box, magenta outline), PHIVOLCS Lignon Hill camera, 30 Oct 2026",
                 fontsize=10, fontweight="bold")
    ax = fig.add_subplot(gs[0, 2]); ax.axis("off")
    s = res.summary
    txt = (f"Camera 12 km SSE of summit, looking NNW\n"
           f"  screen LEFT = WSW, screen RIGHT = ENE\n\n"
           f"PHIVOLCS: plume ~3,000 m above crater,\n  drifting WEST-SOUTHWEST\n\n"
           f"plumeflow:\n"
           f"  plume first detected  {s['first_plume_clock']}\n"
           f"  direction             {s['mean_direction_deg']:.0f} deg (left = WSW)\n"
           f"  drift toward WSW      {abs(s['median_dx_m_s']):.1f} m/s\n"
           f"  top rise rate         {s['median_top_rise_m_s']:.1f} m/s\n"
           f"  top passed 3,000 m    {crossed}\n"
           f"  top left the frame    {s['plume_top_left_frame_clock']}\n"
           f"                        (>= {s['max_plume_top_m_above_vent']:.0f} m)\n"
           f"  cloud-only region     {cloud.summary['mean_direction_deg']:.0f} deg")
    ax.text(0, 1, txt, va="top", fontsize=9.2, family="monospace")

    def shade(ax_):
        absent = ~df["plume_present"].values
        for i in range(len(df)):
            if absent[i]:
                ax_.axvspan(df["t"].iloc[i], df["t"].iloc[min(i + 1, len(df) - 1)], color="#d5d8dc", lw=0)

    ax = fig.add_subplot(gs[1, 0]); shade(ax)
    ax.plot(df["t"], df["direction_deg_smooth"], c="#7d3c98", lw=2, label="tracked plume")
    ax.plot(cdf["t"], cdf["direction_deg_smooth"], c="#7f8c8d", lw=1.2, label="cloud-only region")
    ax.axhline(180, c="k", ls="--", lw=1); ax.text(df["t"].iloc[0], 185, "WSW drift = 180 deg", fontsize=8)
    ax.set(ylim=(90, 270), ylabel="Direction (deg, 90 = up)", title="(a) Direction vs. PHIVOLCS")
    ax.legend(fontsize=7, frameon=False, loc="lower right"); ax.grid(alpha=.3)
    ax = fig.add_subplot(gs[1, 1]); shade(ax)
    ax.plot(df["t"], df["dx_px_smooth"] / res.summary["seconds_per_step"] * s["metres_per_pixel"],
            c="#2471a3", lw=2, label="horizontal (- = toward WSW)")
    ax.plot(df["t"], df["top_rise_m_s"], c="#117a65", lw=1.5, label="plume-top rise rate")
    ax.axhline(0, c="k", lw=.5); ax.set(ylabel="m/s (rough)", title="(b) Drift and rise speed")
    ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.3)
    ax = fig.add_subplot(gs[1, 2]); shade(ax)
    ax.plot(free["t"], free["plume_top_height_m_smooth"], "-", c="#117a65", lw=2, label="tracked top")
    clip = p[p["plume_top_clipped"]]
    ax.plot(clip["t"], clip["plume_top_height_m"], ".", c="#c0392b", ms=3,
            label="top outside frame (lower bound)")
    ax.axhline(3000, c="k", ls="--", lw=1); ax.text(df["t"].iloc[0], 3080, "PHIVOLCS ~3,000 m", fontsize=8)
    ax.set(ylabel="m above vent (rough)", title="(c) Plume-top height"); ax.grid(alpha=.3)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    for a in fig.axes[2:]:
        a.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        a.set_xlabel("Camera clock (PHT); grey = no plume")
        plt.setp(a.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "experiment_overview.png"), dpi=130)
    summary = {**s, "top_passed_3000m_clock": crossed, "cloud_only_direction_deg": cloud.summary["mean_direction_deg"],
               "phivolcs_reference": "plume ~3,000 m above crater, drifting WSW; onset ~11:53 PHT",
               "camera_geometry": "Lignon Hill, 12 km SSE of summit; screen-left = WSW"}
    with open(os.path.join(OUT, "experiment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ["first_plume_clock", "mean_direction_deg", "median_dx_m_s",
                                              "median_top_rise_m_s", "top_passed_3000m_clock",
                                              "plume_top_left_frame_clock", "cloud_only_direction_deg"]}, indent=2))


if __name__ == "__main__":
    main()
