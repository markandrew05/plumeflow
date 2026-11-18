"""Fast unit tests for the building blocks."""
import math

import numpy as np
import pytest

from plumeflow import (AnalysisConfig, Calibration, Calibrator, DetectionConfig, PlumeTracker,
                       PresenceGate, TrackingConfig, angular_error, circular_mean_deg,
                       direction_jitter, image_angle_deg)
from plumeflow.config import FarnebackParams, LucasKanadeParams
from plumeflow.detection import ColourModelAshDetector, HeuristicAshDetector
from plumeflow.evaluation import parse_label
from plumeflow.flow import compute_flow, direction_modes, farneback, histogram_modes, lucas_kanade, summarise_flow


# ----------------------------------------------------------------- config --
def test_config_roundtrip(tmp_path):
    cfg = AnalysisConfig(roi=(1, 2, 30, 40), ignore_regions=[(0, 0, 5, 5)],
                         detection=DetectionConfig(method="colour", ash_sample_frame=3,
                                                   ash_sample_rect=(1, 1, 4, 4),
                                                   extra_ash_samples=[(5, 1, 1, 2, 2)]),
                         calibration=Calibration(seconds_per_frame=0.5))
    p = tmp_path / "c.json"
    cfg.save(str(p))
    back = AnalysisConfig.load(str(p))
    assert back == cfg
    assert isinstance(back.roi, tuple) and isinstance(back.ignore_regions[0], tuple)


@pytest.mark.parametrize("kw", [dict(frame_step=0), dict(start_frame=-1), dict(start_frame=10, end_frame=5),
                                dict(detection=DetectionConfig(method="colour")),
                                dict(detection=DetectionConfig(method="magic")),
                                dict(calibration=Calibration(seconds_per_frame=0)),
                                dict(calibration=Calibration(distance_m=-5))])
def test_config_validation_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        AnalysisConfig(**kw).validate()


def test_config_from_dict_null_roi():
    cfg = AnalysisConfig.from_dict({"roi": None})
    assert cfg.roi == (0, 0, 0, 0)


# ------------------------------------------------------------------ angles --
@pytest.mark.parametrize("dx,dy,deg", [(1, 0, 0), (0, -1, 90), (-1, 0, 180), (0, 1, 270),
                                       (1, -1, 45)])
def test_image_angle_convention(dx, dy, deg):
    assert image_angle_deg(dx, dy) == pytest.approx(deg)


def test_circular_helpers_handle_wraparound_and_nan():
    assert circular_mean_deg([350, 10]) == pytest.approx(0, abs=1e-6) or \
        circular_mean_deg([350, 10]) == pytest.approx(360, abs=1e-6)
    assert math.isnan(circular_mean_deg([np.nan]))
    assert direction_jitter([350, 10, np.nan, 30]) == pytest.approx(20)
    assert angular_error(359, 1) == pytest.approx(2)
    assert parse_label("up-left") == 135 and parse_label("") is None and parse_label("400") == 40


# -------------------------------------------------------------------- flow --
def test_farneback_recovers_known_translation():
    rng = np.random.default_rng(0)
    import cv2
    img = cv2.GaussianBlur((rng.random((200, 260)) * 255).astype(np.uint8), (0, 0), 2)
    M = np.float32([[1, 0, 1.5], [0, 1, -2.0]])
    moved = cv2.warpAffine(img, M, (260, 200), borderMode=cv2.BORDER_REFLECT)
    flow = farneback(img, moved, FarnebackParams())
    s = summarise_flow(flow[30:-30, 30:-30], 0.3)
    assert s["dx_px"] == pytest.approx(1.5, abs=0.15)
    assert s["vertical_up_px"] == pytest.approx(2.0, abs=0.15)
    assert s["direction_deg"] == pytest.approx(image_angle_deg(1.5, -2.0), abs=3)


def test_lucas_kanade_recovers_known_translation():
    rng = np.random.default_rng(1)
    import cv2
    img = cv2.GaussianBlur((rng.random((200, 260)) * 255).astype(np.uint8), (0, 0), 2)
    M = np.float32([[1, 0, 2.0], [0, 1, -1.5]])
    moved = cv2.warpAffine(img, M, (260, 200), borderMode=cv2.BORDER_REFLECT)
    flow = lucas_kanade(img, moved, LucasKanadeParams())
    s = summarise_flow(flow[30:-30, 30:-30], 0.3)
    assert s["dx_px"] == pytest.approx(2.0, abs=0.25)
    assert s["vertical_up_px"] == pytest.approx(1.5, abs=0.25)
    assert s["direction_deg"] == pytest.approx(image_angle_deg(2.0, -1.5), abs=5)


def test_compute_flow_dispatches_and_validates():
    cfg = AnalysisConfig(flow_method="lucas_kanade")
    cfg.validate()
    a = np.zeros((40, 40), np.uint8)
    assert compute_flow(a, a, cfg).shape == (40, 40, 2)
    with pytest.raises(ValueError):
        AnalysisConfig(flow_method="unknown").validate()
    with pytest.raises(ValueError):
        AnalysisConfig(flow_viz="unknown").validate()


def test_annotate_flow_viz_modes():
    from plumeflow.visualize import annotate
    frame = np.zeros((60, 80, 3), np.uint8)
    flow_box = np.full((30, 40, 2), 2.0, np.float32)
    stats = {"dx_px": 2.0, "dy_px": 2.0, "vertical_up_px": -2.0, "median_mag_px": 2.8, "direction_deg": 315.0}
    row = {"frame": 1, "time_s": 0.1, "plume_present": True}
    for mode in ("summary", "vectors", "hsv"):
        out = annotate(frame, (10, 10, 40, 30), flow_box, stats, row, simple=True, flow_viz=mode)
        assert out.shape == frame.shape


def test_summarise_prefers_ash_pixels_and_respects_valid_mask():
    flow = np.zeros((50, 50, 2), np.float32)
    flow[:25, :, 0] = -1.0            # top half: "plume" moving left
    flow[25:, :, 0] = 2.0             # bottom half: "cloud" moving right
    ash = np.zeros((50, 50), np.uint8); ash[:25] = 255
    s = summarise_flow(flow, 0.3, ash=ash)
    assert s["pixel_source"] == "ash" and s["dx_px"] == pytest.approx(-1.0)
    valid = np.zeros((50, 50), bool)  # nothing valid -> NaN stats
    assert math.isnan(summarise_flow(flow, 0.3, valid=valid)["dx_px"])



# ------------------------------------------------------- several directions --
def _noisy(flow, seed=0, sd=0.15):
    return flow + np.random.default_rng(seed).normal(0, sd, flow.shape).astype(np.float32)


def test_one_direction_gives_one_mode_and_low_spread():
    flow = np.zeros((60, 60, 2), np.float32)
    flow[..., 1] = -1.5                                   # everything rises
    s = summarise_flow(_noisy(flow), 0.3)
    assert s["n_directions"] == 1
    assert s["dir1_deg"] == pytest.approx(90, abs=5) and s["dir1_share"] == pytest.approx(1.0)
    assert s["direction_spread"] < 0.1


def test_column_rising_while_ash_spreads_both_ways():
    """Taal-like: centre rises, left part spreads left, right part spreads right.
    The single median says 'up'; the modes must find all three."""
    flow = np.zeros((60, 90, 2), np.float32)
    flow[:, :30, 0] = -2.0                                # left third moves left
    flow[:, 30:60, 1] = -2.0                              # middle rises
    flow[:, 60:, 0] = 2.0                                 # right third moves right
    s = summarise_flow(_noisy(flow, 1), 0.3)
    assert s["n_directions"] == 3
    degs = sorted(round(s[f"dir{i}_deg"] / 90) * 90 % 360 for i in (1, 2, 3))
    assert degs == [0, 90, 180]
    assert all(s[f"dir{i}_share"] == pytest.approx(1 / 3, abs=0.06) for i in (1, 2, 3))
    modes = s["_modes"]
    left = next(m for m in modes if abs(m["deg"] - 180) < 30)
    right = next(m for m in modes if m["deg"] < 30 or m["deg"] > 330)
    assert left["cx"] < 30 < 60 < right["cx"]             # arrows start where that ash is
    assert s["direction_spread"] > 0.5


def test_small_side_motion_is_not_reported_as_a_direction():
    flow = np.zeros((60, 60, 2), np.float32)
    flow[..., 1] = -2.0
    flow[:4, :, 0], flow[:4, :, 1] = 2.0, 0.0             # ~7% of pixels move right
    s = summarise_flow(_noisy(flow, 2), 0.3)
    assert s["n_directions"] == 1 and s["dir1_deg"] == pytest.approx(90, abs=8)


def test_histogram_modes_wraparound_and_empty():
    h = np.zeros(36); h[0] = h[35] = 5.0; h[18] = 4.0     # around 0/360 and 180
    m = histogram_modes(h)
    assert len(m) == 2
    assert min(abs(m[0][0]), abs(360 - m[0][0])) < 10 and m[0][1] == pytest.approx(10 / 14, abs=0.01)
    assert histogram_modes(np.zeros(36)) == []
    modes, hist, spread = direction_modes(np.zeros((5, 5, 2), np.float32), np.zeros((5, 5), bool))
    assert modes == [] and math.isnan(spread)


# --------------------------------------------------------------- presence --
def test_presence_gate_hysteresis():
    g = PresenceGate(on_fraction=0.1, off_fraction=0.05, min_on=3, min_off=2)
    seq = [0.2, 0.2, 0.0, 0.2, 0.2, 0.2, 0.07, 0.01, 0.2, 0.01, 0.01]
    states = [g.update(v) for v in seq]
    assert states == [False, False, False, False, False, True, True, True, True, True, False]


# -------------------------------------------------------------- detectors --
def _scene():
    img = np.zeros((100, 160, 3), np.uint8)
    img[:] = (200, 160, 110)                      # blue sky (BGR)
    img[20:60, 100:150] = (245, 245, 245)         # white cloud
    img[40:80, 30:70] = (120, 120, 125)           # grey ash
    return img


def test_heuristic_detector_finds_ash_not_sky_or_cloud():
    m = HeuristicAshDetector(min_component_px=10).mask(_scene())
    assert m[45:75, 35:65].mean() > 200
    assert m[0:15].mean() == 0 and m[25:55, 105:145].mean() == 0


def test_colour_model_detector():
    img = _scene()
    bg = img.copy(); bg[40:80, 30:70] = (200, 160, 110)
    det = ColourModelAshDetector(bins=16, threshold=0.6, min_component_px=10).fit(
        [(img, (35, 45, 30, 30))], [bg])
    m = det.mask(img)
    assert m[45:75, 35:65].mean() > 200 and m[25:55, 105:145].mean() == 0


# ---------------------------------------------------------------- tracker --
def test_tracker_follows_rising_blob_and_ignores_static_cloud():
    H, W = 200, 200
    tr = PlumeTracker((80, 140, 40, 40), (H, W), TrackingConfig(growth_px=4, padding=0.0))
    cloud = np.zeros((H, W), np.uint8); cloud[60:120, 130:190] = 255  # static, touches later
    for k in range(40):
        ash = cloud.copy()
        top = 160 - 3 * k
        ash[max(0, top):170, 90:110] = 255       # column growing upward from the vent
        flow = np.zeros((H, W, 2), np.float32)
        flow[max(0, top):170, 90:110, 1] = -3.0  # column moves up, cloud is static
        if k > 15:
            ash[top:top + 10, 110:135] = 255     # a bridge that touches the cloud
            flow[top:top + 10, 110:135, 1] = -3.0
        st = tr.update(ash, flow)
    assert st.tracked
    assert st.top_y == pytest.approx(160 - 3 * 39, abs=4)
    x, y, w, h = tr.rect()
    assert x + w < 150, "tracker absorbed the static cloud"


# ------------------------------------------------------------ calibration --
def test_calibration_reference_point_and_scale():
    cal = Calibrator(Calibration(seconds_per_frame=0.5, distance_m=12000, horizon_y=242,
                                 ref_y=150, ref_height_m=2313, vent_height_m=2313,
                                 clock_ref_frame=10, clock_ref_time="2026-10-30 11:00:00"),
                     fps=30, frame_step=2)
    assert cal.height_above_camera(150) == pytest.approx(2313, rel=1e-6)
    assert cal.height_above_vent(150) == pytest.approx(0, abs=1e-6)
    assert cal.height_above_camera(242) == pytest.approx(0, abs=1e-6)
    assert cal.metres_per_pixel == pytest.approx(24.8, abs=0.3)
    assert cal.seconds_per_step == 1.0
    assert cal.speed_m_s(1.0) == pytest.approx(cal.metres_per_pixel)
    assert str(cal.clock(14)) == "2026-10-30 11:00:02"


# ------------------------------------------------------ steady directions --
from plumeflow.directions import DirectionTracker  # noqa: E402


def _field(parts, h=60, w=60, noise=0.2, seed=0):
    """Flow field split into vertical strips, one (dx, dy) per strip."""
    rng = np.random.default_rng(seed)
    f = np.zeros((h, w, 2), np.float32)
    edges = np.linspace(0, w, len(parts) + 1).astype(int)
    for (dx, dy), a, b in zip(parts, edges[:-1], edges[1:]):
        f[:, a:b] = (dx, dy)
    f += rng.normal(0, noise, f.shape).astype(np.float32)
    return f, np.ones((h, w), bool)


def test_tracker_ignores_one_step_flashes():
    """A second direction that appears for single steps must not flicker in."""
    tr = DirectionTracker.for_step(2)
    counts = []
    for k in range(40):
        parts = [(0, -2)] * 3 + ([(2, 0)] if k % 7 == 3 else [(0, -2)])
        counts.append(len(tr.update(*_field(parts, seed=k))))
    assert counts[5:] == [1] * 35


def test_tracker_keeps_two_real_directions_steady():
    tr = DirectionTracker.for_step(2)
    out = [tr.update(*_field([(-2, 0), (-2, 0), (0, -2)], seed=k)) for k in range(30)]
    later = out[6:]
    assert all(len(o) == 2 for o in later)
    for o in later:
        assert o[0]["deg"] == pytest.approx(180, abs=6) and o[1]["deg"] == pytest.approx(90, abs=6)
        assert o[0]["share"] == pytest.approx(2 / 3, abs=0.08)
    # left strip is on the left of the right strip
    assert later[-1][0]["cx"] < later[-1][1]["cx"]


def test_tracker_follows_a_change_without_a_ghost_arrow():
    tr = DirectionTracker.for_step(2)
    out = [tr.update(*_field([(2, -1)], seed=k)) for k in range(20)]
    out += [tr.update(*_field([(-2, -1)], seed=100 + k)) for k in range(20)]
    after = out[20:]
    assert all(len(o) == 1 for o in after)            # never two arrows at the switch
    assert after[3][0]["deg"] == pytest.approx(153, abs=15)   # turned within a few steps


def test_tracker_holds_arrows_on_a_repeated_frame():
    tr = DirectionTracker.for_step(2)
    for k in range(10):
        before = tr.update(*_field([(0, -2)], seed=k))
    still = tr.update(np.zeros((60, 60, 2), np.float32), np.zeros((60, 60), bool))
    assert len(still) == 1 and still[0]["deg"] == pytest.approx(before[0]["deg"])
    tr.reset()
    assert tr.update(np.zeros((60, 60, 2), np.float32), np.zeros((60, 60), bool)) == []


# ------------------------------------------------- coming towards camera --
import cv2  # noqa: E402
from plumeflow.approach import ApproachWatcher, ash_front  # noqa: E402


def _surge_frames(front_rows, seed=0):
    """Grey textured blob from the vent box down to `front_row`, on flat ground."""
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (240, 320)).astype(np.uint8), (0, 0), 2)
    out = []
    for k, fr in enumerate(front_rows):
        g = np.full((240, 320), 90, np.uint8)
        ash = np.zeros((240, 320), np.uint8)
        ash[60:fr, 100:220] = 1
        shifted = np.roll(tex, k * 2, axis=1)       # texture moves -> flow
        g[ash > 0] = shifted[ash > 0]
        out.append((g, ash))
    return out


def test_ash_front_finds_the_lower_edge_of_the_plume_blob():
    (a, _), (b, ash) = _surge_frames([150, 150])
    y, region = ash_front(a, b, ash, (130, 60, 60, 40))
    assert y == pytest.approx(150, abs=4)
    assert region[100, 150] and not region[200, 150]
    # nothing connected to the box -> no front
    y, region = ash_front(a, b, ash, (0, 200, 30, 30))
    assert math.isnan(y) and region is None


def test_watcher_flags_a_front_that_keeps_moving_down():
    w = ApproachWatcher(frame_height=400)            # threshold 12 px
    res = [w.update(200 + 2 * k, True) for k in range(30)]
    flags = [a for _, a in res]
    assert not any(flags[:8]) and all(flags[20:])
    assert res[-1][0] > 30


def test_watcher_ignores_a_steady_or_jittery_front_and_resets_without_plume():
    rng = np.random.default_rng(1)
    w = ApproachWatcher(frame_height=400)
    assert not any(w.update(200 + rng.normal(0, 4), True)[1] for _ in range(60))
    for k in range(30):
        w.update(200 + 2 * k, True)
    assert w.approaching
    assert w.update(np.nan, False) == (pytest.approx(np.nan, nan_ok=True), False)
    assert not w.approaching


def test_tracker_flow_origin_matches_full_flow():
    H, W = 120, 120
    tr_full = PlumeTracker((40, 60, 30, 30), (H, W), TrackingConfig(growth_px=3, padding=0.0))
    tr_win = PlumeTracker((40, 60, 30, 30), (H, W), TrackingConfig(growth_px=3, padding=0.0))
    wx0, wy0, wx1, wy1 = 20, 20, 100, 110
    for k in range(10):
        ash = np.zeros((H, W), np.uint8)
        top = 70 - 2 * k
        ash[top:85, 45:65] = 255
        flow_full = np.full((H, W, 2), np.nan, np.float32)
        flow_full[wy0:wy1, wx0:wx1] = 0.0
        flow_full[top:85, 45:65, 1] = -2.0
        s1 = tr_full.update(ash, flow_full)
        s2 = tr_win.update(ash, flow_full[wy0:wy1, wx0:wx1], (wx0, wy0))
        assert s1 == s2


def test_calibrator_handles_zero_fps_and_cli_flags():
    from plumeflow.cli import build_parser, config_from_args
    cal = Calibrator(Calibration(), fps=0.0, frame_step=1)
    assert cal.seconds_per_frame > 0
    args = build_parser().parse_args(["analyze", "v.mp4", "--step", "0", "--looking-down", "--overlay", "simple"])
    cfg = config_from_args(args)
    assert cfg.frame_step == 0 and cfg.looking_down and cfg.overlay == "simple"
    with pytest.raises(ValueError):
        cfg.validate()


def test_ash_front_negative_box_and_no_ash():
    (a, _), (b, ash) = _surge_frames([150, 150])
    y, region = ash_front(a, b, np.zeros_like(ash), (-10, -10, 20, 20))
    assert math.isnan(y) and region is None


def test_tracker_sparse_flow_bridges_gaps():
    H, W = 160, 160
    tr = PlumeTracker((60, 110, 40, 40), (H, W), TrackingConfig(growth_px=4, padding=0.0))
    for k in range(20):
        ash = np.zeros((H, W), np.uint8)
        top = 120 - 3 * k
        ash[top:145, 70:90] = 255
        flow = np.zeros((H, W, 2), np.float32)
        fy = np.zeros((H, W), np.float32)
        for yy in range(top + 4, 145, 16):
            cv2.circle(fy, (80, yy), 4, -3.0, -1)
        flow[..., 1] = fy
        st = tr.update(ash, flow, sparse=True)
    assert st.tracked
    assert st.top_y <= 70
