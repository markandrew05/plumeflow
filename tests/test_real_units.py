"""Real units from two marked points, and the automatic summit/foot finder."""
import math
import os
import sys

import cv2
import numpy as np
import pytest

from plumeflow import Calibration, Calibrator
from plumeflow.calibration import calibration_from_points
from plumeflow.landmarks import find_summit_and_foot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_two_points_reproduce_level_foot_setup():
    # foot at camera height -> its row is the camera's eye level (the old hand-set Mayon values)
    c = calibration_from_points(12000, summit_y=150, foot_y=242, summit_elev_m=2462, foot_elev_m=149)
    assert c["horizon_y"] == pytest.approx(242)
    assert c["ref_y"] == 150 and c["ref_height_m"] == pytest.approx(2313)


def test_two_points_recover_a_known_camera():
    # a camera 15 km away, 100 m above the foot, 20 px per degree, eye level at row 300
    D, cam, foot, summit, ppd, horizon = 15000.0, 500.0, 400.0, 2400.0, 20.0, 300.0
    row = lambda elev: horizon - math.degrees(math.atan2(elev - cam, D)) * ppd
    c = calibration_from_points(D, row(summit), row(foot), summit, foot, camera_elev_m=cam)
    assert c["horizon_y"] == pytest.approx(horizon, abs=1e-6)
    cal = Calibrator(Calibration(**c), fps=25, frame_step=1)
    assert cal.px_per_degree == pytest.approx(ppd, rel=1e-6)
    # a point 1,000 m above the summit lands where the true camera would put it
    assert cal.height_above_vent(row(summit + 1000)) == pytest.approx(1000, rel=1e-6)


@pytest.mark.parametrize("kw", [
    dict(distance_m=0, summit_y=100, foot_y=200, summit_elev_m=2000, foot_elev_m=100),
    dict(distance_m=9000, summit_y=200, foot_y=198, summit_elev_m=2000, foot_elev_m=100),
    dict(distance_m=9000, summit_y=100, foot_y=200, summit_elev_m=100, foot_elev_m=2000),
])
def test_two_points_reject_impossible_input(kw):
    with pytest.raises(ValueError):
        calibration_from_points(**kw)


def _cone_scene(W=640, H=360, apex=(330, 120), base_y=260, half_width=260):
    """Blue gradient sky over a grey-green cone and a flat green plain."""
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        img[y] = (235 - y // 4, 190 - y // 6, 120)                   # BGR: blue sky
    img[base_y:] = (60, 120, 70)                                    # plain
    cone = np.array([[apex[0] - half_width, base_y], apex, [apex[0] + half_width, base_y]], np.int32)
    cv2.fillPoly(img, [cone], (90, 105, 95))
    return img


def test_finder_locates_summit_and_a_foot_on_a_clear_cone():
    img = _cone_scene()
    r = find_summit_and_foot(img, roi=(290, 40, 80, 80))
    sx, sy = r["summit"]
    assert abs(sx - 330) <= 6 and abs(sy - 120) <= 6
    fx, fy = r["foot"]
    assert fy >= 240 and abs(fx - 330) >= 150          # far down one flank
    assert r["confidence"] == "good"


def _server():
    sys.path.insert(0, os.path.join(ROOT, "app"))
    import server
    return server


def test_runs_without_real_units_ignore_preset_distances():
    server = _server()
    base = {"calibration": {"distance_m": 12000, "horizon_y": 242, "ref_y": 150,
                            "ref_height_m": 2313, "seconds_per_frame": 0.676}}
    cfg = server.build_config(base, {})
    assert cfg.calibration.distance_m is None and cfg.calibration.horizon_y is None
    assert cfg.calibration.seconds_per_frame == pytest.approx(0.676)   # clock timing is kept


def test_runs_with_real_units_use_the_marked_points():
    server = _server()
    cal = {"distance_m": 12000, "summit_elev_m": 2462, "foot_elev_m": 149,
           "summit": [335, 150], "foot": [130, 242]}
    cfg = server.build_config(None, {"calibration": cal})
    assert cfg.calibration.distance_m == 12000
    assert cfg.calibration.horizon_y == pytest.approx(242)
    assert Calibrator(cfg.calibration, 25, 1).has_space
