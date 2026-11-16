# plumeflow — Volcanic Plume Movement Analysis

Optical-flow analysis of volcanic plume video. For every analysed frame it decides whether a plume is
present, tracks it with a box that follows the column, measures its apparent motion (Farnebäck dense
optical flow) and the height of its top, and writes an annotated video, graphs, a CSV and a JSON summary.

> Without calibration all values are apparent image motion in **pixels**. Calibrated metres/seconds are
> rough estimates. This tool does not predict eruptions or replace official monitoring (e.g. PHIVOLCS).

## What it does

| Stage | How |
|---|---|
| Ash detection | `heuristic` (grey, non-vegetation, darker than clouds, not blue sky) or `colour` (Bayesian Lab-histogram model from an ash sample + plume-free background frames) |
| Plume present? | share of the box that is ash **and moving**, with hysteresis; thresholds raised automatically above the false-alarm level measured on plume-free frames |
| Tracking | plume region carried forward with optical flow, may grow only `growth_px` per step, re-seeded from the vent box, slow pixels (static clouds/terrain) released; box = padded region bounds, always keeps the vent |
| Motion | Farnebäck flow; median over ash ∧ moving ∧ textured pixels; optional camera-shake compensation (phase correlation on a static reference region) |
| Several directions | per step, the speed-weighted direction histogram of the plume pixels is split into up to 3 main directions (`dir1..3_deg/share/speed_px`, `n_directions`, `direction_spread`); directions are followed over time (`plumeflow/directions.py`): a new one is shown only after it lasts a few steps and is still visible in the current step, and angles/positions are eased, so arrows don't flicker; the summary's `direction_pattern` says whether the plume moved one way, several ways at once (e.g. a rising column with ash spreading or falling back), or changed direction over time |
| Coming towards the camera | only with `"looking_down": true` (camera higher than the vent, vent on flat ground, e.g. Taal's crater lake seen from the rim): the lower edge of the moving ash connected to the vent box (the *front*) is followed over the whole frame; on flat ground seen from above, lower in the picture = closer, so a front that keeps moving down means the ash is coming towards the camera (`front_y`, `front_advance_px`, `approaching`, summary `approach`). Do not enable it when the camera looks up at a summit: ash flowing down the slopes would look the same |
| Plume top | highest pixel of the tracked region; flagged *clipped* (lower bound only) once it leaves the view |
| Calibration | real seconds per frame (timelapse), wall clock from the camera timestamp, pixels → metres from camera distance + one reference point of known height |
| Ignore zones | timestamps, logos, news captions are removed from detection and statistics |

## Install and run

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/plumeflow preview VIDEO.mp4 --frame 300 --out preview.png
```

```bash
.venv/bin/plumeflow analyze VIDEO.mp4 --roi 260 60 110 90 --ash-sample 300 245 40 40 60 --background-frame 60 --ignore 0 0 210 13 --step 2 --out results
```

```bash
.venv/bin/plumeflow analyze VIDEO.mp4 --config configs/mayon_2026-10-30.json --out results
```

Web UI (local, no extra packages):

```bash
.venv/bin/python app/server.py
```

Then open http://localhost:8765. Pick a sample video (or upload your own), drag a box on
the frame, and press **Run analysis**. You get the annotated video, the key numbers, the graphs and
CSV/JSON downloads. The samples and their settings are listed in `app/samples.json`; runs are saved in `app/runs/`.

Sample clips (`app/clips/`, cut to the eruption, each with a ready config):

| Clip | Source |
|---|---|
| Mayon, 30 Oct 2026 | PHIVOLCS Lignon Hill camera via news broadcast (frames 60–660 of `sample_data/mayon_2026-10-30/`) |
| Kanlaon, 8 Apr 2025 | PHIVOLCS-DOST, public domain, Wikimedia Commons: "An explosive eruption occurred at Kanlaon Volcano on April 8, 2025 (full view)" |
| Kanlaon, 9 Dec 2024 | PHIVOLCS-DOST, public domain, Wikimedia Commons: "An explosive eruption occurred at Kanlaon Volcano on December 9, 2024" |
| Taal, 1 Jul 2021 | PHIVOLCS-DOST, public domain, Wikimedia Commons: "Taal volcano 2021 eruption captured using IP camera" |

The Commons originals are in `app/downloads/`; `app/clips/build_clips.py` re-cuts them.

Python:

```python
from plumeflow import AnalysisConfig, analyze
cfg = AnalysisConfig.load("configs/mayon_2026-10-30.json")
result = analyze("video.mp4", cfg, "results")
print(result.summary)
```

Colab: upload `Volcanic_Plume_Movement_Analysis.ipynb` and run all cells (it writes the package itself).

Outputs in the results folder: `annotated.mp4`, `measurements.csv` (one row per step: presence, box,
dx/dy, speed, direction, plume top, calibrated values), `summary.json`, `config_used.json`, `plot_*.png`.

## Tests and validation

```bash
.venv/bin/python -m pytest
```

```bash
.venv/bin/python validate_synthetic.py
```

42 tests (units + end-to-end on synthetic videos with known truth). `validate_synthetic.py` results
(`results_validation/validation_summary.csv`):

| Run | Direction error (median) | Other |
|---|---|---|
| A clean, fixed box | 2.3° | speed ratio 0.91 |
| B no texture mask | 2.1° | speed ratio 0.55 |
| C 2-px camera shake | 50.4° | — |
| D shake compensated | 7.5° | speed ratio 0.92 |
| E onset at 3 s + white cloud, tracking | 3.5° | presence precision 1.00 / recall 0.99, onset found at 3.16 s, plume-top error 4 px, cloud not absorbed |

## Real-footage experiment: Mayon, 30 Oct 2026

```bash
.venv/bin/python experiments/mayon_2026_10_30.py
```

PHIVOLCS Lignon Hill camera (12 km SSE of the summit, so screen-left = west-southwest). PHIVOLCS reported
a plume ~3,000 m above the crater drifting west-southwest. plumeflow: plume detected 11:54:38, direction
170° (left = WSW), drift ≈ 9.4 m/s, top rise ≈ 16 m/s, top passed 3,000 m at 11:56:08 and left the frame at
11:57:21. See `results_mayon_2026-10-30/experiment_overview.png`.

## Known limitations

* Colour alone cannot always separate ash from shaded cumulus; tracking constraints limit the damage, but
  after a plume leaves the view the box can drift onto clouds.
* Ash appearing at the vent (new pulses) is seen as motion by optical flow; per-step direction is noisy right
  after onset — use the smoothed series.
* Optical flow under-reports the column's rise; use the plume-top rise rate for vertical speed.
* Motion straight towards or away from the camera is invisible to optical flow. Approach is only detected for look-down views (see above), and without calibration it is a yes/no with a start time, not a speed.
* Calibration assumes a level horizon, a known distance and motion across the line of sight.

## Layout

```
plumeflow/      config, video, flow, detection, tracking, calibration, visualize, evaluation, pipeline, cli, synthetic
tests/          pytest suite
configs/        saved run configurations
experiments/    reproducible real-footage experiments
paper/          mini paper (not yet updated for plumeflow 1.0)
```
