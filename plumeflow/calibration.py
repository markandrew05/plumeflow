"""Pixel -> metre and frame -> second conversions (see config.Calibration)."""
from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from .config import Calibration


def calibration_from_points(distance_m: float, summit_y: float, foot_y: float,
                            summit_elev_m: float, foot_elev_m: float,
                            camera_elev_m: Optional[float] = None) -> dict:
    """Spatial calibration from two marked points on the volcano's outline.

    The user gives the camera-to-summit distance and marks the summit and the
    foot of one flank (on the outline, so both sit at roughly the same
    distance). Their known elevations fix the picture's scale (pixels per
    degree) and where the camera's eye level falls, so no horizon guess is
    needed. Returns the fields of `Calibration` it sets.
    """
    if distance_m is None or distance_m <= 0:
        raise ValueError("distance to the volcano must be > 0")
    if foot_y - summit_y < 5:
        raise ValueError("the foot must be clearly below the summit in the picture")
    if summit_elev_m <= foot_elev_m:
        raise ValueError("the summit must be higher than the foot")
    cam = foot_elev_m if camera_elev_m is None else camera_elev_m
    a_summit = math.degrees(math.atan2(summit_elev_m - cam, distance_m))
    a_foot = math.degrees(math.atan2(foot_elev_m - cam, distance_m))
    px_per_deg = (foot_y - summit_y) / (a_summit - a_foot)
    return {
        "distance_m": float(distance_m),
        "horizon_y": float(summit_y + a_summit * px_per_deg),
        "ref_y": float(summit_y),
        "ref_height_m": float(summit_elev_m - cam),
        "vent_height_m": float(summit_elev_m - cam),
    }


class Calibrator:
    def __init__(self, cal: Calibration, fps: float, frame_step: int):
        self.cal = cal
        self.fps = fps
        self.frame_step = frame_step
        self._ref_ts = (pd.Timestamp(cal.clock_ref_time)
                        if (cal.clock_ref_frame is not None and cal.clock_ref_time) else None)
        if self.has_space:
            ang = math.degrees(math.atan2(cal.ref_height_m, cal.distance_m))
            self._px_per_deg = (cal.horizon_y - cal.ref_y) / ang
            self._m_per_px = cal.distance_m * math.tan(math.radians(1.0 / self._px_per_deg))
        else:
            self._px_per_deg = None
            self._m_per_px = None

    # ---------------------------------------------------------------- time --
    @property
    def seconds_per_frame(self) -> float:
        return self.cal.seconds_per_frame or 1.0 / (self.fps or 30.0)

    @property
    def is_real_time(self) -> bool:
        return self.cal.seconds_per_frame is not None

    @property
    def seconds_per_step(self) -> float:
        return self.seconds_per_frame * self.frame_step

    def clock(self, frame: int) -> Optional[pd.Timestamp]:
        if self._ref_ts is None:
            return None
        return self._ref_ts + pd.Timedelta(
            seconds=(frame - self.cal.clock_ref_frame) * self.seconds_per_frame)

    # --------------------------------------------------------------- space --
    @property
    def has_space(self) -> bool:
        c = self.cal
        return None not in (c.distance_m, c.horizon_y, c.ref_y, c.ref_height_m) and c.horizon_y != c.ref_y

    @property
    def px_per_degree(self) -> float:
        if self._px_per_deg is not None:
            return self._px_per_deg
        c = self.cal
        ang = math.degrees(math.atan2(c.ref_height_m, c.distance_m))
        return (c.horizon_y - c.ref_y) / ang

    @property
    def metres_per_pixel(self) -> float:
        """Scale at the plume distance (valid for motion across the line of sight)."""
        if self._m_per_px is not None:
            return self._m_per_px
        return self.cal.distance_m * math.tan(math.radians(1.0 / self.px_per_degree))

    def height_above_camera(self, y: float) -> float:
        return self.cal.distance_m * math.tan(math.radians((self.cal.horizon_y - y) / self.px_per_degree))

    def height_above_vent(self, y: float) -> float:
        vent = self.cal.vent_height_m if self.cal.vent_height_m is not None else self.cal.ref_height_m
        return self.height_above_camera(y) - vent

    def speed_m_s(self, px_per_step: float) -> float:
        return px_per_step / self.seconds_per_step * self.metres_per_pixel
