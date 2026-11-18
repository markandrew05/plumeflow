"""Small local web UI for plumeflow.

    .venv/bin/python app/server.py            # then open http://localhost:8765

Only the standard library is used for the server; analysis runs through
plumeflow.analyze in a background thread, one job at a time.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import sys
import threading
import traceback
import uuid
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

APP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP)
sys.path.insert(0, ROOT)

from plumeflow import AnalysisConfig, analyze, get_frame, read_video_info  # noqa: E402
from plumeflow.calibration import calibration_from_points  # noqa: E402
from plumeflow.detection import HeuristicAshDetector  # noqa: E402
from plumeflow.landmarks import find_summit_and_foot  # noqa: E402

SPACE_FIELDS = ("distance_m", "horizon_y", "ref_y", "ref_height_m", "vent_height_m")

STATIC = os.path.join(APP, "static")
SAMPLES_DIR = os.path.join(APP, "samples")
UPLOADS = os.path.join(APP, "uploads")
RUNS = os.path.join(APP, "runs")
MAX_WIDTH = 960
MAX_UPLOAD = 500 * 1024 * 1024
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")

for d in (SAMPLES_DIR, UPLOADS, RUNS):
    os.makedirs(d, exist_ok=True)


# ----------------------------------------------------------------- videos --
def to_h264(src: str, dst: str) -> bool:
    """Re-encode a video so browsers can play it (OpenCV's mp4v output can't be)."""
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = dst + ".part.mp4"
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    written = 0
    try:
        if not out.isOpened():
            return False
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.write(frame)
            written += 1
    except cv2.error:
        written = 0
    finally:
        cap.release()
        out.release()
        if not written and os.path.exists(tmp):
            os.remove(tmp)
    if not written:
        return False
    os.replace(tmp, dst)
    return True


def load_samples() -> list:
    with open(os.path.join(APP, "samples.json")) as f:
        samples = json.load(f)
    for s in samples:
        s["path"] = os.path.join(ROOT, s["video"])
        if not os.path.exists(s["path"]):
            s["missing"] = True
            continue
        if isinstance(s.get("config"), str):
            with open(os.path.join(ROOT, s["config"])) as f:
                s["config"] = json.load(f)
        cfg = AnalysisConfig.from_dict(s["config"]).to_dict()
        s["config"] = cfg
        play = os.path.join(SAMPLES_DIR, s["id"] + ".mp4")
        thumb = os.path.join(SAMPLES_DIR, s["id"] + ".jpg")
        if not os.path.exists(play):
            print(f"  preparing sample {s['id']} ...", flush=True)
            if not to_h264(s["path"], play):
                shutil.copy(s["path"], play)
        if not os.path.exists(thumb):
            i = s.get("thumb_frame", cfg["start_frame"])
            img = get_frame(s["path"], i, MAX_WIDTH)
            img = cv2.resize(img, (320, int(round(320 * img.shape[0] / img.shape[1]))),
                             interpolation=cv2.INTER_AREA)
            cv2.imwrite(thumb, img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        s["play_url"] = f"/samples/{s['id']}.mp4"
        s["thumb_url"] = f"/samples/{s['id']}.jpg"
        s["info"] = info_dict(s["path"])
    return [s for s in samples if not s.get("missing")]


SAMPLES: list = []
UPLOADED: dict = {}   # id -> path


def video_path(vid: str) -> str:
    if vid.startswith("s:"):
        for s in SAMPLES:
            if s["id"] == vid[2:]:
                return s["path"]
    elif vid.startswith("u:"):
        uid = vid[2:]
        if uid in UPLOADED:
            return UPLOADED[uid]
        # the server may have restarted since the upload: look for the file on disk
        if re.fullmatch(r"[0-9a-f]{10}", uid):
            for ext in VIDEO_EXT:
                p = os.path.join(UPLOADS, uid + ext)
                if os.path.isfile(p):
                    UPLOADED[uid] = p
                    return p
    raise FileNotFoundError("unknown video")


def info_dict(path: str) -> dict:
    i = read_video_info(path, MAX_WIDTH)
    return {"fps": round(i.fps, 3), "frames": i.frame_count, "duration_s": round(i.duration_s, 2),
            "width": i.proc_width, "height": i.proc_height}


def auto_detect_roi(path: str) -> list[int]:
    """Place the crater box at the base of the plume, where the ash comes out.

    Across the clip, keep pixels that are both moving (frame difference) and
    ash-coloured (grey, not green trees or blue sky). Leaves move but are green;
    white clouds are bright but barely move between nearby frames. The biggest
    such region is the plume; the vent is its lowest part, so the box sits there.
    """
    info = read_video_info(path, MAX_WIDTH)
    W, H = info.proc_width, info.proc_height
    n = max(1, info.frame_count)
    bw = int(W * 0.16)
    fallback = [W // 2 - bw // 2, H // 3, bw, int(bw * 0.85)]
    if n < 3:
        return fallback
    step = max(2, min(8, n // 30))
    indices = sorted({max(0, min(n - step - 1, int(n * f))) for f in np.linspace(0.05, 0.9, 10)})
    det = HeuristicAshDetector()
    acc = np.zeros((H, W), np.float32)
    for idx in indices:
        fa, fb = get_frame(path, idx, MAX_WIDTH), get_frame(path, idx + step, MAX_WIDTH)
        a = cv2.GaussianBlur(cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        b = cv2.GaussianBlur(cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        moving = cv2.absdiff(a, b) > 10
        acc += (moving & (det.mask(fb) > 0)).astype(np.float32)
    mask = (acc >= max(1.0, len(indices) * 0.2)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        return fallback
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < 0.001 * W * H:
        return fallback
    ys, xs = np.nonzero(labels == best)
    bottom = int(np.percentile(ys, 97))
    base = xs[ys >= bottom - max(6, int(0.05 * H))]          # columns of the plume's lowest part
    cx = float(np.median(base))
    w = int(np.clip(1.6 * (np.percentile(base, 90) - np.percentile(base, 10)), 0.10 * W, 0.22 * W))
    h = int(0.85 * w)
    x = int(np.clip(cx - w / 2, 0, W - w))
    y = int(np.clip(bottom - h, 0, H - h))
    return [x, y, w, h]


def best_landmarks(path: str, current: int, roi) -> dict:
    """Summit and foot from the clearest frame: the clip's start (often before the ash
    hides the peak), then the frame on screen, then a few more. First confident result wins."""
    n = max(1, read_video_info(path, MAX_WIDTH).frame_count)
    frames = list(dict.fromkeys([0, max(0, current), int(n * 0.1), int(n * 0.5), n - 1]))
    first = None
    for i in frames:
        try:
            r = find_summit_and_foot(get_frame(path, i, MAX_WIDTH), roi)
        except ValueError:
            continue
        r["frame"] = i
        if r["confidence"] == "good":
            return r
        first = first or r
    if first is None:
        raise ValueError("could not find the volcano's outline")
    return first


def json_safe(obj):
    """Replace NaN/inf (and numpy scalars) so the browser can parse the JSON."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):  # numpy scalar
        try:
            obj = obj.item()
        except (TypeError, ValueError):
            pass
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ------------------------------------------------------------------- jobs --
JOBS: dict = {}
KEEP_RUNS = 20


def prune_runs(keep: int = KEEP_RUNS) -> None:
    """Delete all but the newest `keep` finished result folders."""
    active = {j for j, job in JOBS.items() if job["status"] in ("queued", "running", "encoding")}
    dirs = [d for d in glob.glob(os.path.join(RUNS, "*"))
            if os.path.isdir(d) and os.path.basename(d) not in active]
    dirs.sort(key=os.path.getmtime, reverse=True)
    for d in dirs[keep:]:
        shutil.rmtree(d, ignore_errors=True)
        JOBS.pop(os.path.basename(d), None)
RUN_LOCK = threading.Lock()


def _method_metrics(summary: dict) -> dict:
    return {
        "processing_time_s": summary.get("processing_time_s"),
        "processing_steps_per_s": summary.get("processing_steps_per_s"),
        "median_magnitude_px_per_step": summary.get("median_magnitude_px_per_step"),
        "median_speed_m_s": summary.get("median_speed_m_s"),
        "median_dx_m_s": summary.get("median_dx_m_s"),
        "metres_per_pixel": summary.get("metres_per_pixel"),
        "mean_direction_deg": summary.get("mean_direction_deg"),
        "direction_jitter_deg": summary.get("direction_jitter_deg"),
        "plume_present_percent": summary.get("plume_present_percent"),
        "directions": summary.get("directions"),
        "direction_pattern": summary.get("direction_pattern"),
        "max_plume_top_m_above_vent": summary.get("max_plume_top_m_above_vent"),
        "median_top_rise_px_per_s": summary.get("median_top_rise_px_per_s"),
        "seconds_per_step": summary.get("seconds_per_step"),
    }


def run_job(job_id: str, path: str, cfg: AnalysisConfig, compare: bool = False) -> None:
    job = JOBS[job_id]
    out = os.path.join(RUNS, job_id)

    def progress(k, n):
        scale = 0.42 if compare else 0.95
        job["progress"] = min(scale, k / max(n, 1) * scale)

    with RUN_LOCK:
        job["status"] = "running"
        try:
            if compare and cfg.flow_viz == "summary":
                cfg.flow_viz = "vectors"
            res = analyze(path, cfg, out, progress=progress)
            comparison = None
            other_dir = None
            other_method = None
            if compare:
                other_method = "lucas_kanade" if cfg.flow_method == "farneback" else "farneback"
                other_cfg = AnalysisConfig.from_dict(cfg.to_dict())
                other_cfg.flow_method = other_method
                other_cfg.write_video = True
                other_dir = os.path.join(out, f"compare_{other_method}")

                def progress2(k, n):
                    job["progress"] = min(0.84, 0.42 + k / max(n, 1) * 0.42)

                other_res = analyze(path, other_cfg, other_dir, progress=progress2)
                by_method = {
                    cfg.flow_method: _method_metrics(res.summary),
                    other_method: _method_metrics(other_res.summary),
                }
                fb, lk = by_method["farneback"], by_method["lucas_kanade"]
                d1, d2 = fb["mean_direction_deg"], lk["mean_direction_deg"]
                dir_diff = round(abs((d1 - d2 + 180.0) % 360.0 - 180.0), 1) if (d1 is not None and d2 is not None) else None
                fb_sps = fb["processing_steps_per_s"] or 0
                lk_sps = lk["processing_steps_per_s"] or 0
                t1, t2 = res.table, other_res.table
                both_pres = (t1["plume_present"] == True) & (t2["plume_present"] == True)  # noqa: E712
                step_dir_mae = None
                if both_pres.any():
                    a1 = t1.loc[both_pres, "direction_deg_smooth"].to_numpy(float)
                    a2 = t2.loc[both_pres, "direction_deg_smooth"].to_numpy(float)
                    ok = ~(np.isnan(a1) | np.isnan(a2))
                    if ok.any():
                        step_dir_mae = round(float(np.median(np.abs((a1[ok] - a2[ok] + 180.0) % 360.0 - 180.0))), 1)
                pres_agree = round(float((t1["plume_present"] == t2["plume_present"]).mean() * 100.0), 1) if len(t1) else None
                comparison = {
                    "primary": cfg.flow_method,
                    "farneback": fb,
                    "lucas_kanade": lk,
                    "direction_diff_deg": dir_diff,
                    "step_direction_mae_deg": step_dir_mae,
                    "presence_agreement_percent": pres_agree,
                    "speed_ratio": round(lk_sps / fb_sps, 2) if fb_sps > 0 else None,
                }
            job["status"] = "encoding"
            files = {}
            raw = os.path.join(out, "annotated.mp4")
            if os.path.exists(raw):
                # fall back to the raw file if the browser-friendly copy can't be made
                web = "annotated_web.mp4" if to_h264(raw, os.path.join(out, "annotated_web.mp4")) else "annotated.mp4"
                files["video"] = f"/runs/{job_id}/{web}"
            if compare and other_dir:
                other_raw = os.path.join(other_dir, "annotated.mp4")
                if os.path.exists(other_raw):
                    other_web = "annotated_web.mp4" if to_h264(other_raw, os.path.join(other_dir, "annotated_web.mp4")) else "annotated.mp4"
                    other_url = f"/runs/{job_id}/compare_{other_method}/{other_web}"
                    files[f"{other_method}_video"] = other_url
                if "video" in files:
                    files[f"{cfg.flow_method}_video"] = files["video"]
                files[f"{cfg.flow_method}_csv"] = f"/runs/{job_id}/measurements.csv"
                files[f"{other_method}_csv"] = f"/runs/{job_id}/compare_{other_method}/measurements.csv"
            files["csv"] = f"/runs/{job_id}/measurements.csv"
            files["summary"] = f"/runs/{job_id}/summary.json"
            files["config"] = f"/runs/{job_id}/config_used.json"
            files["plots"] = [f"/runs/{job_id}/{os.path.basename(p)}"
                              for p in sorted(glob.glob(os.path.join(out, "plot_*.png")))]
            job.update(status="done", progress=1.0, summary=res.summary, files=files, comparison=comparison)
        except Exception as e:  # report any failure to the page
            traceback.print_exc()
            job.update(status="error", error=str(e) or e.__class__.__name__)


def build_config(base: dict, opts: dict) -> AnalysisConfig:
    cfg = AnalysisConfig.from_dict(base) if base else AnalysisConfig()
    cfg.max_width = MAX_WIDTH
    if opts.get("roi"):
        cfg.roi = tuple(int(v) for v in opts["roi"])
    if opts.get("step"):
        cfg.frame_step = max(1, int(opts["step"]))
    if opts.get("start") is not None:
        cfg.start_frame = max(0, int(opts["start"]))
    end = opts.get("end")
    cfg.end_frame = int(end) if end not in (None, "", 0) else None
    if opts.get("flow_method"):
        cfg.flow_method = opts["flow_method"]
    if opts.get("detector"):
        cfg.detection.method = opts["detector"]
    cfg.tracking.enabled = bool(opts.get("tracking", True))
    cfg.overlay = "full" if opts.get("overlay") == "full" else "simple"
    if opts.get("flow_viz") in ("summary", "vectors", "hsv"):
        cfg.flow_viz = opts["flow_viz"]
    if "looking_down" in opts:
        cfg.looking_down = bool(opts["looking_down"])
    if "seconds_per_frame" in opts:  # otherwise keep the preset's timelapse setting
        spf = opts["seconds_per_frame"]
        cfg.calibration.seconds_per_frame = float(spf) if spf not in (None, "", 0) else None
    # Real units: only when the user gives the camera distance and marks the summit and foot.
    # Nothing spatial comes from presets; without it the run reports direction and motion only.
    for f in SPACE_FIELDS:
        setattr(cfg.calibration, f, None)
    cal = opts.get("calibration")
    if cal:
        fields = calibration_from_points(
            distance_m=float(cal["distance_m"]), summit_y=float(cal["summit"][1]), foot_y=float(cal["foot"][1]),
            summit_elev_m=float(cal["summit_elev_m"]), foot_elev_m=float(cal["foot_elev_m"]),
            camera_elev_m=float(cal["camera_elev_m"]) if cal.get("camera_elev_m") not in (None, "") else None)
        for k, v in fields.items():
            setattr(cfg.calibration, k, v)
    if not base and cfg.detection.method != "none":
        # an uploaded video has no known plume-free frames; use the first one
        cfg.detection.background_frames = [cfg.start_frame]
    return cfg


# ---------------------------------------------------------------- server --
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=STATIC, **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if "/api/jobs/" not in str(args[0] if args else ""):
            sys.stderr.write("  " + fmt % args + "\n")

    # helpers
    def send_json(self, obj, code=200):
        body = json.dumps(json_safe(obj), default=str, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, ctype=None):
        if not os.path.isfile(path):
            return self.send_error(HTTPStatus.NOT_FOUND)
        ctype = ctype or self.guess_type(path)
        size = os.path.getsize(path)
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and size > 0:
            a, _, b = rng[6:].split(",")[0].strip().partition("-")
            try:
                if a:
                    start = int(a)
                    end = min(int(b), size - 1) if b else end
                else:
                    start = max(0, size - int(b))
                valid = 0 <= start <= end
            except ValueError:
                valid = False
            if not valid:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if path.endswith((".csv", ".json")) and "download" in self.path:
            self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(path)}"')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def safe_join(self, base, rel):
        p = os.path.realpath(os.path.join(base, rel))
        return p if p.startswith(os.path.realpath(base) + os.sep) else None

    # routes
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/samples":
                return self.send_json([{k: v for k, v in s.items() if k != "path"} for s in SAMPLES])
            if u.path == "/api/auto-roi":
                path = video_path(q["video"][0])
                return self.send_json({"roi": auto_detect_roi(path)})
            if u.path == "/api/landmarks":
                path = video_path(q["video"][0])
                roi = [float(v) for v in q["roi"][0].split(",")] if q.get("roi") else None
                return self.send_json(best_landmarks(path, int(q.get("i", ["0"])[0]), roi))
            if u.path == "/api/frame":
                path = video_path(q["video"][0])
                i = int(q.get("i", ["0"])[0])
                img = get_frame(path, max(0, i), MAX_WIDTH)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise ValueError("could not encode frame")
                body = buf.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            if u.path.startswith("/api/jobs/"):
                job = JOBS.get(u.path.rsplit("/", 1)[-1])
                return self.send_json(job) if job else self.send_json({"error": "no such job"}, 404)
            for prefix, base in (("/samples/", SAMPLES_DIR), ("/runs/", RUNS)):
                if u.path.startswith(prefix):
                    p = self.safe_join(base, u.path[len(prefix):])
                    return self.send_file(p) if p else self.send_error(HTTPStatus.NOT_FOUND)
        except (FileNotFoundError, ValueError, KeyError) as e:
            return self.send_json({"error": str(e)}, 400)
        if u.path in ("/", ""):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if u.path == "/api/upload":
                name = os.path.basename(parse_qs(u.query).get("name", ["video.mp4"])[0])
                ext = os.path.splitext(name)[1].lower()
                if ext not in VIDEO_EXT:
                    return self.send_json({"error": f"unsupported file type {ext or '(none)'}"}, 400)
                if length <= 0 or length > MAX_UPLOAD:
                    return self.send_json({"error": "file is empty or larger than 500 MB"}, 400)
                uid = uuid.uuid4().hex[:10]
                path = os.path.join(UPLOADS, uid + ext)
                with open(path, "wb") as f:
                    left = length
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                try:
                    info = info_dict(path)
                except Exception:
                    os.remove(path)
                    return self.send_json({"error": "could not read that video"}, 400)
                UPLOADED[uid] = path
                return self.send_json({"id": "u:" + uid, "name": name, "info": info})
            if u.path == "/api/run":
                body = json.loads(self.rfile.read(length) or b"{}")
                path = video_path(body["video"])
                base = None
                if body["video"].startswith("s:"):
                    base = next(s["config"] for s in SAMPLES if s["id"] == body["video"][2:])
                cfg = build_config(base, body.get("options", {}))
                cfg.validate()
                prune_runs()
                compare = bool(body.get("options", {}).get("compare", False))
                job_id = uuid.uuid4().hex[:10]
                JOBS[job_id] = {"id": job_id, "status": "queued", "progress": 0.0}
                threading.Thread(target=run_job, args=(job_id, path, cfg, compare), daemon=True).start()
                return self.send_json({"job": job_id})
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
            return self.send_json({"error": str(e)}, 400)
        self.send_error(HTTPStatus.NOT_FOUND)


def main():
    global SAMPLES
    port = int(os.environ.get("PORT", "8765"))
    print("plumeflow UI - loading samples")
    SAMPLES = load_samples()
    prune_runs()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"ready: http://localhost:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
