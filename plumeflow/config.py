"""Configuration objects for a plume analysis run.

Every setting lives in one `AnalysisConfig`, which can be saved to / loaded
from JSON so that a run is fully reproducible:

    cfg = AnalysisConfig(roi=(110, 14, 300, 150))
    cfg.save("run.json")
    cfg = AnalysisConfig.load("run.json")
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import List, Optional, Tuple

Rect = Tuple[int, int, int, int]  # x, y, w, h in processed-frame pixels


@dataclass
class FarnebackParams:
    pyr_scale: float = 0.5
    levels: int = 4
    winsize: int = 21
    iterations: int = 3
    poly_n: int = 7
    poly_sigma: float = 1.5


@dataclass
class LucasKanadeParams:
    max_corners: int = 400
    quality_level: float = 0.01
    min_distance: int = 8
    win_size: int = 21
    max_level: int = 3


@dataclass
class DetectionConfig:
    """Ash detection and the "plume present" check.

    method:
      "none"      - no ash detection; every frame counts as plume-present.
      "heuristic" - grey, non-vegetation pixels clearly darker than the
                    brightest clouds in the frame. No setup needed; works for
                    dark plumes against sky, fails when clouds are grey.
      "colour"    - Bayesian colour model learned from an ash sample
                    rectangle and a plume-free background frame (recommended).
    """
    method: str = "heuristic"
    # colour model
    ash_sample_frame: Optional[int] = None
    ash_sample_rect: Optional[Rect] = None
    extra_ash_samples: List[Tuple[int, int, int, int, int]] = field(default_factory=list)  # (frame,x,y,w,h)
    background_frames: List[int] = field(default_factory=list)  # default: start frame
    histogram_bins: int = 16
    probability_threshold: float = 0.6
    # heuristic
    max_saturation: int = 90
    darkness_delta: int = 35
    # mask clean-up
    min_component_px: int = 30
    # presence gate (hysteresis): fraction of the tracking box covered by ash
    present_on_fraction: float = 0.04
    present_off_fraction: float = 0.02
    min_frames_on: int = 3
    min_frames_off: int = 3
    # raise the on/off thresholds above the false-alarm level measured in the
    # initial box on the plume-free `background_frames` (only if they are given)
    adaptive_presence: bool = True
    # use only ash pixels for motion statistics when enough are available
    stats_on_ash_only: bool = True


@dataclass
class TrackingConfig:
    enabled: bool = True
    growth_px: int = 3             # max plume-region growth per step beyond flow-predicted motion
    min_fragment_px: int = 40      # drop region fragments smaller than this
    min_motion: float = 0.05       # px/step absolute floor for plume pixels ...
    min_motion_fraction: float = 0.3  # ... and at least this fraction of the plume's median speed
    reseed_from_source: bool = True  # initial box = source (vent): ash there always joins the plume
    lost_after: int = 5            # steps without plume pixels before re-initialising
    padding: float = 0.08          # padding added around tracked ash (fraction of size)
    smoothing: float = 0.35        # 0..1, weight of the new measurement per update
    max_side_step: float = 0.12    # max move of each box side per update (fraction of size) ...
    max_side_step_px: int = 12     # ... plus this many pixels
    min_size: Tuple[int, int] = (40, 40)
    max_size_fraction: float = 0.7  # of frame width / height
    anchor_bottom: bool = False    # keep box bottom fixed (vent stays inside box)


@dataclass
class Calibration:
    """Optional conversion of pixels / frames into metres / seconds.

    Time: `seconds_per_frame` is the REAL time between video frames (needed for
    timelapse or sped-up footage). `clock_ref_frame` + `clock_ref_time` pin a
    frame to a wall-clock time (e.g. read from the camera's timestamp).

    Space (pinhole camera, level horizon): `distance_m` from camera to the
    plume plane, `horizon_y` = pixel row of the horizon, and one reference
    point of known height: pixel row `ref_y` that is `ref_height_m` above the
    camera (e.g. the volcano summit). `vent_height_m` (height of the vent above
    the camera) is used for "height above vent"; defaults to `ref_height_m`.
    """
    seconds_per_frame: Optional[float] = None
    clock_ref_frame: Optional[int] = None
    clock_ref_time: Optional[str] = None
    distance_m: Optional[float] = None
    horizon_y: Optional[float] = None
    ref_y: Optional[float] = None
    ref_height_m: Optional[float] = None
    vent_height_m: Optional[float] = None


@dataclass
class AnalysisConfig:
    roi: Rect = (0, 0, 0, 0)               # initial box; (0,0,0,0) = whole frame
    reference_roi: Optional[Rect] = None   # static scenery for camera-shake compensation
    ignore_regions: List[Rect] = field(default_factory=list)  # timestamps, logos, captions

    max_width: int = 960
    blur_ksize: int = 5
    frame_step: int = 1
    start_frame: int = 0
    end_frame: Optional[int] = None

    flow_method: str = "farneback"          # "farneback" (dense) or "lucas_kanade" (sparse)
    flow: FarnebackParams = field(default_factory=FarnebackParams)
    lk: LucasKanadeParams = field(default_factory=LucasKanadeParams)
    motion_threshold: float = 0.3          # px per analysed step
    texture_threshold: float = 4.0         # grey levels / px
    smooth_window: int = 9

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    calibration: Calibration = field(default_factory=Calibration)

    write_video: bool = True
    draw_ash_outline: bool = True
    arrow_step: int = 20
    arrow_scale: float = 6.0
    overlay: str = "full"               # "full" (all numbers) or "simple" (plain labels)
    flow_viz: str = "summary"           # "summary", "vectors", or "hsv"
    # the camera looks DOWN on a vent on flat ground (e.g. a crater lake seen
    # from the rim): enables the "coming towards the camera" check
    looking_down: bool = False

    # ------------------------------------------------------------------ io --
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisConfig":
        return _from_dict(cls, d)

    @classmethod
    def load(cls, path: str) -> "AnalysisConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def validate(self) -> None:
        if self.start_frame < 0:
            raise ValueError("start_frame must be >= 0")
        if self.frame_step < 1:
            raise ValueError("frame_step must be >= 1")
        if self.end_frame is not None and self.end_frame <= self.start_frame:
            raise ValueError("end_frame must be greater than start_frame")
        if self.flow_method not in ("farneback", "lucas_kanade"):
            raise ValueError(f"unknown flow_method {self.flow_method!r}")
        if self.overlay not in ("full", "simple"):
            raise ValueError(f"unknown overlay {self.overlay!r}")
        if self.flow_viz not in ("summary", "vectors", "hsv"):
            raise ValueError(f"unknown flow_viz {self.flow_viz!r}")
        if self.detection.method not in ("none", "heuristic", "colour"):
            raise ValueError(f"unknown detection method {self.detection.method!r}")
        if self.detection.method == "colour" and (
                self.detection.ash_sample_frame is None or self.detection.ash_sample_rect is None):
            raise ValueError("colour detection needs ash_sample_frame and ash_sample_rect")
        if self.detection.present_off_fraction > self.detection.present_on_fraction:
            raise ValueError("present_off_fraction must be <= present_on_fraction")
        if self.calibration.seconds_per_frame is not None and self.calibration.seconds_per_frame <= 0:
            raise ValueError("seconds_per_frame must be > 0")
        if self.calibration.distance_m is not None and self.calibration.distance_m <= 0:
            raise ValueError("distance_m must be > 0")


def _from_dict(cls, d):
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        ftype = f.type if not isinstance(f.type, str) else _NESTED.get(f.name)
        if ftype is not None and is_dataclass(ftype) and isinstance(v, dict):
            v = _from_dict(ftype, v)
        elif f.name == "roi" and v is None:
            v = (0, 0, 0, 0)
        elif isinstance(v, list) and f.name in _TUPLES:
            v = tuple(v)
        elif f.name in ("ignore_regions", "extra_ash_samples"):
            v = [tuple(r) for r in v]
        elif f.name in ("reference_roi", "ash_sample_rect") and v is not None:
            v = tuple(v)
        kwargs[f.name] = v
    return cls(**kwargs)


_NESTED = {"flow": FarnebackParams, "lk": LucasKanadeParams,
           "detection": DetectionConfig, "tracking": TrackingConfig,
           "calibration": Calibration}
_TUPLES = {"roi", "min_size"}
