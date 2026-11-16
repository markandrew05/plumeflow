"""Pixel -> metre and frame -> second conversions (see config.Calibration)."""
from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from .config import Calibration


class Calibrator:
    def __init__(self, cal: Calibration, fps: float, frame_step: int):
        self.cal = cal
        self.fps = fps
        self.frame_step = frame_step

    # ---------------------------------------------------------------- time --
    @property
    def seconds_per_frame(self) -> float:
        return self.cal.seconds_per_frame or 1.0 / self.fps

    @property
    def is_real_time(self) -> bool:
        return self.cal.seconds_per_frame is not None

    @property
    def seconds_per_step(self) -> float:
        return self.seconds_per_frame * self.frame_step

    def clock(self, frame: int) -> Optional[pd.Timestamp]:
        c = self.cal
        if c.clock_ref_frame is None or not c.clock_ref_time:
            return None
        return pd.Timestamp(c.clock_ref_time) + pd.Timedelta(
            seconds=(frame - c.clock_ref_frame) * self.seconds_per_frame)

    # --------------------------------------------------------------- space --
    @property
    def has_space(self) -> bool:
        c = self.cal
        return None not in (c.distance_m, c.horizon_y, c.ref_y, c.ref_height_m) and c.horizon_y != c.ref_y

    @property
    def px_per_degree(self) -> float:
        c = self.cal
        ang = math.degrees(math.atan2(c.ref_height_m, c.distance_m))
        return (c.horizon_y - c.ref_y) / ang

    @property
    def metres_per_pixel(self) -> float:
        """Scale at the plume distance (valid for motion across the line of sight)."""
        return self.cal.distance_m * math.tan(math.radians(1.0 / self.px_per_degree))

    def height_above_camera(self, y: float) -> float:
        return self.cal.distance_m * math.tan(math.radians((self.cal.horizon_y - y) / self.px_per_degree))

    def height_above_vent(self, y: float) -> float:
        vent = self.cal.vent_height_m if self.cal.vent_height_m is not None else self.cal.ref_height_m
        return self.height_above_camera(y) - vent

    def speed_m_s(self, px_per_step: float) -> float:
        return px_per_step / self.seconds_per_step * self.metres_per_pixel
