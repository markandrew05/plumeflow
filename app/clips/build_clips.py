"""Cut the downloaded eruption videos into short sample clips for the UI.

    .venv/bin/python app/clips/build_clips.py

Sources (all PHIVOLCS-DOST footage on Wikimedia Commons, public domain) are in
app/downloads/. Each clip is cut to the eruption, scaled to <= 960 px wide
(the analysis width, so box coordinates are the same in clip and config) and
written as browser-playable H.264 next to a JSON config.
"""
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from plumeflow import AnalysisConfig  # noqa: E402

DL = os.path.join(ROOT, "app", "downloads")

CLIPS = {
    "kanlaon_2025-04-08": dict(
        src="kanlaon_2025-04-08.webm", start=0, end=1500,
        config={
            "roi": [450, 330, 120, 100],
            "ignore_regions": [[0, 0, 80, 50], [640, 0, 320, 50], [60, 585, 430, 100]],
            "frame_step": 3,
            "detection": {"method": "colour", "ash_sample_frame": 600,
                          "ash_sample_rect": [430, 160, 80, 150], "background_frames": [0, 30, 60]},
            "tracking": {"anchor_bottom": True},
            # camera timestamps: 05:50:00 at frame 0, 05:59:05 at frame 1363
            "calibration": {"seconds_per_frame": 0.4, "clock_ref_frame": 0,
                            "clock_ref_time": "2025-04-08 05:50:00"},
        }),
    "kanlaon_2024-12-09": dict(
        src="kanlaon_2024-12-09.webm", start=0, end=751,
        config={
            "roi": [465, 160, 120, 80],
            "ignore_regions": [[0, 0, 440, 22], [10, 455, 475, 100], [895, 0, 65, 611]],
            "frame_step": 2,
            "detection": {"method": "heuristic", "background_frames": [0, 20]},
            "tracking": {"anchor_bottom": True},
        }),
    "taal_2021-07-01": dict(
        src="taal_2021-07-01.webm", start=0, end=1000,
        config={
            "roi": [380, 200, 200, 210],
            "ignore_regions": [[0, 0, 320, 25], [30, 575, 160, 142]],
            "frame_step": 2,
            "detection": {"method": "heuristic"},
            "tracking": {"anchor_bottom": True},
            "looking_down": True,
        }),
}


def cut(src, dst, start, end, max_width=960):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_width / w)
    size = (int(round(w * s)), int(round(h * s)))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    i = n = 0
    while i < end:
        ok, f = cap.read()
        if not ok:
            break
        if i >= start:
            out.write(f if s == 1.0 else cv2.resize(f, size, interpolation=cv2.INTER_AREA))
            n += 1
        i += 1
    out.release()
    return n, size


def main(only=None):
    for name, c in CLIPS.items():
        if only and name not in only:
            continue
        dst = os.path.join(HERE, name + ".mp4")
        n, size = cut(os.path.join(DL, c["src"]), dst, c["start"], c["end"])
        cfg = AnalysisConfig.from_dict(c["config"])
        cfg.validate()
        cfg.save(os.path.join(HERE, name + ".json"))
        print(f"{name}: {n} frames, {size[0]}x{size[1]}")


if __name__ == "__main__":
    main(sys.argv[1:])
