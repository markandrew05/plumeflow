"""Command-line interface:  python -m plumeflow <command> ...

  init-config  write a default JSON config to edit
  preview      save a frame with a pixel grid (to read ROI coordinates)
  analyze      run the full analysis
  samples      export frame pairs + label template for manual evaluation
  evaluate     compare manual labels with measurements
  kymograph    save space-time images for an ROI
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import cv2

from .config import AnalysisConfig
from .evaluation import evaluate_against_labels, export_sample_frames, kymographs
from .pipeline import analyze
from .video import get_frame, preview_with_grid


def _rect(v):
    return tuple(int(x) for x in v) if v else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="plumeflow", description="Volcanic plume motion analysis")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init-config", help="write a default config file")
    s.add_argument("out")

    s = sub.add_parser("preview", help="frame with pixel grid")
    s.add_argument("video"); s.add_argument("--frame", type=int, default=0)
    s.add_argument("--rect", nargs=4, type=int, action="append", metavar=("X", "Y", "W", "H"))
    s.add_argument("--out", default="preview.png"); s.add_argument("--max-width", type=int, default=960)

    s = sub.add_parser("analyze", help="run the analysis")
    s.add_argument("video"); s.add_argument("--config", help="JSON config (flags override it)")
    s.add_argument("--out", default="results")
    s.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    s.add_argument("--ref-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    s.add_argument("--ignore", nargs=4, type=int, action="append", metavar=("X", "Y", "W", "H"),
                   help="region to ignore (timestamps, logos); repeatable")
    s.add_argument("--step", type=int); s.add_argument("--start", type=int); s.add_argument("--end", type=int)
    s.add_argument("--detector", choices=["none", "heuristic", "colour"])
    s.add_argument("--ash-sample", nargs=5, type=int, metavar=("FRAME", "X", "Y", "W", "H"),
                   help="ash colour sample for the colour detector")
    s.add_argument("--background-frame", type=int, action="append",
                   help="plume-free frame(s) for the colour detector; repeatable")
    s.add_argument("--no-tracking", action="store_true")
    s.add_argument("--no-video", action="store_true")
    s.add_argument("--looking-down", action="store_true", help="camera looks down on flat vent ground")
    s.add_argument("--overlay", choices=["full", "simple"], help="video annotation style")
    s.add_argument("--seconds-per-frame", type=float, help="real seconds between frames (timelapse)")

    s = sub.add_parser("samples", help="export frames for manual labelling")
    s.add_argument("video"); s.add_argument("--roi", nargs=4, type=int, required=True)
    s.add_argument("--every", type=float, default=4.0); s.add_argument("--gap", type=float, default=4.0)
    s.add_argument("--start", type=int, default=1); s.add_argument("--end", type=int)
    s.add_argument("--out", default="samples")

    s = sub.add_parser("evaluate", help="compare manual labels with measurements")
    s.add_argument("measurements"); s.add_argument("labels")
    s.add_argument("--tolerance", type=float, default=45.0); s.add_argument("--out")

    s = sub.add_parser("kymograph", help="space-time images")
    s.add_argument("video"); s.add_argument("--roi", nargs=4, type=int, required=True)
    s.add_argument("--start", type=int, default=0); s.add_argument("--end", type=int)
    s.add_argument("--every", type=int, default=5); s.add_argument("--out", default="kymographs")
    return ap


def config_from_args(a) -> AnalysisConfig:
    cfg = AnalysisConfig.load(a.config) if a.config else AnalysisConfig()
    if a.roi: cfg.roi = _rect(a.roi)
    if a.ref_roi: cfg.reference_roi = _rect(a.ref_roi)
    if a.ignore: cfg.ignore_regions = [_rect(r) for r in a.ignore]
    if a.step is not None: cfg.frame_step = a.step
    if a.start is not None: cfg.start_frame = a.start
    if a.end is not None: cfg.end_frame = a.end
    if a.detector: cfg.detection.method = a.detector
    if a.ash_sample:
        cfg.detection.method = "colour"
        cfg.detection.ash_sample_frame = a.ash_sample[0]
        cfg.detection.ash_sample_rect = tuple(a.ash_sample[1:])
    if a.background_frame: cfg.detection.background_frames = a.background_frame
    if a.no_tracking: cfg.tracking.enabled = False
    if a.no_video: cfg.write_video = False
    if a.looking_down: cfg.looking_down = True
    if a.overlay: cfg.overlay = a.overlay
    if a.seconds_per_frame is not None: cfg.calibration.seconds_per_frame = a.seconds_per_frame
    return cfg


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    try:
        if a.cmd == "init-config":
            AnalysisConfig().save(a.out); print("wrote", a.out)
        elif a.cmd == "preview":
            img = preview_with_grid(get_frame(a.video, a.frame, a.max_width), a.rect)
            cv2.imwrite(a.out, img); print("wrote", a.out)
        elif a.cmd == "analyze":
            res = analyze(a.video, config_from_args(a), a.out)
            print(json.dumps(res.summary, indent=2, default=str))
        elif a.cmd == "samples":
            print("wrote", export_sample_frames(a.video, a.out, a.every, a.gap, _rect(a.roi), a.start, a.end))
        elif a.cmd == "evaluate":
            ev = evaluate_against_labels(a.measurements, a.labels, a.tolerance)
            if ev.empty:
                print("no labelled samples"); return 1
            print(ev.to_string(index=False))
            print(f"\nlabelled: {len(ev)}  MAE: {ev.abs_error_deg.mean():.1f} deg  "
                  f"agreement within ±{a.tolerance:.0f} deg: {100 * ev.agree.mean():.1f}%")
            if a.out: ev.to_csv(a.out, index=False)
        elif a.cmd == "kymograph":
            print(kymographs(a.video, _rect(a.roi), a.out, a.start, a.end, a.every))
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
