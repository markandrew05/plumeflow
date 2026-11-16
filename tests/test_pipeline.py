"""End-to-end tests on synthetic videos with known truth."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from plumeflow import AnalysisConfig, DetectionConfig, analyze, angular_error, score_presence
from plumeflow.cli import main as cli_main
from plumeflow.synthetic import DEFAULT_ROI, VENT_ROI


def test_presence_tracking_and_direction(synthetic_video, tmp_path):
    path, truth = synthetic_video
    cfg = AnalysisConfig(roi=VENT_ROI, detection=DetectionConfig(method="heuristic",
                                                                 background_frames=[5, 20]))
    res = analyze(path, cfg, str(tmp_path))
    df = res.table.merge(truth, on="frame")

    # presence: nothing before the 2-s onset, plume detected soon after
    pres = score_presence(df["plume_present"], df["plume_visible"])
    assert pres["precision"] >= 0.98 and pres["recall"] >= 0.95
    assert 2.0 <= res.summary["first_plume_time_s"] <= 2.6
    absent = df[~df["plume_present"]]
    assert absent["direction_deg"].isna().all(), "statistics must be NaN when no plume"

    # direction while present. Per-step values are noisy right after onset
    # (new puffs appearing at the vent look like motion); smoothed values are
    # what the graphs and summaries use.
    p = df[df["plume_present"]]
    err = angular_error(p["direction_deg"], p["true_direction_deg"])
    err_s = angular_error(p["direction_deg_smooth"], p["true_direction_deg"])
    assert np.median(err) < 15
    assert np.median(err_s) < 10

    # plume-top tracking (while the top is inside the frame)
    t = df[df["plume_top_y"].notna() & df["true_top_y"].notna() & ~df["plume_top_clipped"]
           & (df["true_top_y"] > 3)]
    assert len(t) > 50
    assert np.median(np.abs(t["plume_top_y"] - t["true_top_y"])) <= 6

    # the white cloud sits right of x=470; the box must not swallow it
    assert (df["box_x"] + df["box_w"]).max() < 560

    # outputs
    for k in ("csv", "video", "summary", "config", "plot_direction", "plot_presence", "plot_plume_top"):
        assert os.path.exists(res.outputs[k]), k
    s = json.load(open(res.outputs["summary"]))
    assert s["steps_plume_present"] == int(df["plume_present"].sum())


def test_fixed_roi_without_detection_matches_truth(steady_video, tmp_path):
    path, truth = steady_video
    cfg = AnalysisConfig(roi=DEFAULT_ROI, detection=DetectionConfig(method="none"), write_video=False)
    res = analyze(path, cfg, str(tmp_path))
    df = res.table.merge(truth, on="frame")
    df = df[df["frame"] > 40]
    assert df["plume_present"].all()
    err = angular_error(df["direction_deg"], df["true_direction_deg"])
    assert err.mean() < 8
    ratio = np.median(df["median_mag_px"] / np.hypot(df["true_dx"], df["true_dy"]))
    assert 0.75 < ratio < 1.15


def test_frame_range_and_step(steady_video, tmp_path):
    path, _ = steady_video
    cfg = AnalysisConfig(roi=DEFAULT_ROI, detection=DetectionConfig(method="none"),
                         start_frame=20, end_frame=80, frame_step=3, write_video=False)
    df = analyze(path, cfg, str(tmp_path)).table
    assert df["frame"].iloc[0] == 23 and df["frame"].iloc[-1] <= 79
    assert set(np.diff(df["frame"])) == {3}


def test_bad_inputs_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze(str(tmp_path / "missing.mp4"), AnalysisConfig(), str(tmp_path))


def test_cli_end_to_end(steady_video, tmp_path):
    path, _ = steady_video
    cfgp = str(tmp_path / "c.json")
    assert cli_main(["init-config", cfgp]) == 0
    out = str(tmp_path / "out")
    assert cli_main(["analyze", path, "--config", cfgp, "--roi", *map(str, DEFAULT_ROI),
                     "--detector", "none", "--no-video", "--end", "60", "--out", out]) == 0
    assert os.path.exists(os.path.join(out, "measurements.csv"))
    assert cli_main(["analyze", str(tmp_path / "nope.mp4"), "--out", out]) == 2


def test_get_frame_clamps_and_kymographs_empty_raises(steady_video, tmp_path):
    from plumeflow import get_frame, kymographs
    path, _ = steady_video
    frame = get_frame(path, 999999)
    assert frame.shape[:2] == (400, 640)
    with pytest.raises(ValueError):
        kymographs(path, DEFAULT_ROI, str(tmp_path), start_frame=100, end_frame=100)
