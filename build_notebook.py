"""Builds Volcanic_Plume_Movement_Analysis.ipynb, a self-contained Colab notebook
that writes the plumeflow package into the Colab workspace and runs it."""
import glob
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Volcanic Plume Movement Analysis — `plumeflow`
Optical-flow (Farnebäck) analysis of volcanic plume video with automatic plume detection,
a "plume present" check, a tracking box that follows the plume, and optional calibration to metres/seconds.

**Workflow:** upload video → choose the vent box → (optional) ash colour sample, ignore zones, calibration →
analyse → annotated video, graphs, CSV → evaluation.

> ⚠️ Without calibration, results are apparent image motion in **pixels**. Calibrated values are rough estimates.
> This tool does **not** predict eruptions or replace official monitoring (PHIVOLCS, USGS, INGV).
""")

md("## 0 · Install and write the `plumeflow` package")
code("""
!pip -q install opencv-python-headless pandas matplotlib ipywidgets
import os; os.makedirs("plumeflow", exist_ok=True)
""")
for path in sorted(glob.glob("plumeflow/*.py")):
    code(f"%%writefile {path}\n" + open(path).read())
code("""
import sys, json, base64, subprocess
import cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import HTML, Image, display
for m in [k for k in sys.modules if k.startswith("plumeflow")]: del sys.modules[m]
import plumeflow as pf
print("plumeflow", pf.__version__, "| OpenCV", cv2.__version__)
""")

md("""
## 1 · Load a video
Set `USE_UPLOAD = True` to upload your own footage (fixed camera, daytime, plume visible).
Otherwise a synthetic demo video with a delayed eruption onset is generated.
""")
code("""
USE_UPLOAD = False
VIDEO = None
if USE_UPLOAD:
    from google.colab import files
    VIDEO = list(files.upload().keys())[0]
if not VIDEO:
    from plumeflow.synthetic import generate
    generate("demo_plume.mp4", seconds=12, onset_s=2.0, white_cloud=True)
    VIDEO = "demo_plume.mp4"
info = pf.read_video_info(VIDEO)
print(f"{VIDEO}: {info.fps:.2f} fps, {info.frame_count} frames, {info.duration_s:.1f} s, "
      f"{info.width}x{info.height} -> processed {info.proc_width}x{info.proc_height}")
""")

md("""
## 2 · Choose the **vent box** (initial ROI)
Put the box over the vent / base of the column. When tracking is on, the box grows and follows
the plume from there; ash appearing inside this box always counts as plume.
""")
code("""
import ipywidgets as W
PREVIEW = min(info.frame_count - 1, int(info.fps * 4))
frame_slider = W.IntSlider(value=PREVIEW, min=0, max=info.frame_count - 1, description="frame")
Wd, Hd = info.proc_width, info.proc_height
sx = W.IntSlider(value=int(Wd*0.42), min=0, max=Wd-10, description="x")
sy = W.IntSlider(value=int(Hd*0.57), min=0, max=Hd-10, description="y")
sw = W.IntSlider(value=int(Wd*0.16), min=10, max=Wd, description="width")
sh = W.IntSlider(value=int(Hd*0.18), min=10, max=Hd, description="height")
out = W.Output()
def draw(*_):
    with out:
        out.clear_output(wait=True)
        f = pf.get_frame(VIDEO, frame_slider.value)
        plt.figure(figsize=(10, 6)); plt.axis("off")
        plt.imshow(cv2.cvtColor(pf.preview_with_grid(f, (sx.value, sy.value, sw.value, sh.value)), cv2.COLOR_BGR2RGB))
        plt.show()
for s in (frame_slider, sx, sy, sw, sh): s.observe(draw, "value")
display(W.VBox([frame_slider, W.HBox([sx, sy]), W.HBox([sw, sh]), out])); draw()
""")
code("""
VENT_BOX = (sx.value, sy.value, sw.value, sh.value)
if VIDEO == "demo_plume.mp4":
    from plumeflow.synthetic import VENT_ROI; VENT_BOX = VENT_ROI
print("VENT_BOX =", VENT_BOX)
""")

md("""
## 3 · Settings
* **DETECTOR** — `"heuristic"` (no setup; dark ash against sky), `"colour"` (recommended for real footage:
  give an ash sample rectangle on a frame where the plume is clearly visible), or `"none"` (fixed box, no presence check).
* **BACKGROUND_FRAMES** — frames *before* the plume appears; used to learn the background and to set the
  presence threshold above the false-alarm level.
* **IGNORE** — rectangles to ignore: timestamps, logos, news captions.
* **Calibration** (optional) — real seconds per frame (timelapse), and camera distance + a reference point of
  known height to convert pixels into metres.
""")
code("""
DETECTOR = "heuristic"
ASH_SAMPLE = None            # e.g. (300, 245, 40, 40, 60) = (frame, x, y, w, h) for DETECTOR="colour"
BACKGROUND_FRAMES = [5, 20]  # plume-free frames
IGNORE = []                  # e.g. [(0, 0, 210, 13), (15, 285, 610, 75)]
FRAME_STEP, START, END = 1, 0, None
TRACKING = True

cfg = pf.AnalysisConfig(roi=VENT_BOX, ignore_regions=IGNORE, frame_step=FRAME_STEP,
                        start_frame=START, end_frame=END)
cfg.detection.method = DETECTOR
cfg.detection.background_frames = BACKGROUND_FRAMES
if ASH_SAMPLE:
    cfg.detection.ash_sample_frame, cfg.detection.ash_sample_rect = ASH_SAMPLE[0], tuple(ASH_SAMPLE[1:])
cfg.tracking.enabled = TRACKING
# --- optional calibration (example values for the PHIVOLCS Lignon Hill camera) ---
# cfg.calibration = pf.Calibration(seconds_per_frame=0.676, clock_ref_frame=150,
#     clock_ref_time="2026-10-30 11:54:57", distance_m=12000, horizon_y=242, ref_y=150,
#     ref_height_m=2313, vent_height_m=2313)
cfg.save("config.json"); print("saved config.json")
""")

md("## 4 · Analyse")
code("""
result = pf.analyze(VIDEO, cfg, "results")
print(json.dumps(result.summary, indent=2, default=str))
""")

md("## 5 · Annotated video\nGreen box = plume tracked (grey = no plume), magenta = plume outline, red arrow = overall motion, cyan line = plume top.")
code("""
src = "results/annotated.mp4"
try:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p", "results/annotated_h264.mp4"], check=True)
    src = "results/annotated_h264.mp4"
except Exception as e:
    print("ffmpeg not available:", e)
HTML(f'<video width=800 controls><source src="data:video/mp4;base64,{base64.b64encode(open(src,"rb").read()).decode()}" type="video/mp4"></video>')
""")

md("## 6 · Graphs (grey bands = no plume detected)")
code("""
for k in ["plot_presence", "plot_components", "plot_direction", "plot_magnitude", "plot_plume_top", "plot_direction_rose"]:
    if k in result.outputs: display(Image(filename=result.outputs[k]))
""")

md("## 7 · Export")
code("""
cols = ["frame", "time_s", "clock", "plume_present", "ash_fraction", "box_x", "box_y", "box_w", "box_h",
        "dx_px", "vertical_up_px", "median_mag_px", "direction_deg", "plume_top_y", "plume_top_clipped"]
display(result.table[cols].head(10))
subprocess.run(["zip", "-qr", "results.zip", "results"])
try:
    from google.colab import files; files.download("results.zip")
except Exception:
    print("results saved in ./results and results.zip")
""")

md("""
## 8 · Evaluation
**Manual direction labels:** the next cell exports frame pairs and red/cyan overlays (earlier frame red, later cyan;
motion runs from cyan toward red; red fringes from ash simply *appearing* are not motion). Fill
`manual_direction` (right, up-right, up, …, or degrees) and run the comparison cell.
""")
code("""
tmpl = pf.export_sample_frames(VIDEO, "results/samples", every_s=2.0, gap_s=1.0,
                               roi=tuple(result.table[["box_x","box_y","box_w","box_h"]].median().astype(int)),
                               start_frame=max(1, cfg.start_frame), end_frame=cfg.end_frame)
print("template:", tmpl)
""")
code("""
lab = pd.read_csv("results/samples/manual_labels_template.csv")
if lab["manual_direction"].notna().any():
    ev = pf.evaluate_against_labels("results/measurements.csv", "results/samples/manual_labels_template.csv")
    display(ev); print(f"agreement within ±45°: {100*ev.agree.mean():.1f}%")
else:
    print("fill in manual_direction first")
""")
md("**Kymographs:** space–time strips through the plume; sloping streaks show motion.")
code("""
box = tuple(result.table[["box_x","box_y","box_w","box_h"]].median().astype(int))
k = pf.kymographs(VIDEO, box, "results", start_frame=cfg.start_frame, end_frame=cfg.end_frame, every=2)
display(Image(filename=k["vertical"])); display(Image(filename=k["horizontal"]))
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "name": "Volcanic_Plume_Movement_Analysis.ipynb"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("Volcanic_Plume_Movement_Analysis.ipynb", "w"), indent=1)
print("wrote Volcanic_Plume_Movement_Analysis.ipynb with", len(cells), "cells")
