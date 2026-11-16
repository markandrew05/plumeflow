"""Video reading helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from .config import Rect


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float
    scale: float = 1.0
    proc_width: int = 0
    proc_height: int = 0


def read_video_info(path: str, max_width: int = 960) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        raise ValueError(f"Video has invalid size: {path}")
    scale = min(1.0, max_width / float(w)) if max_width else 1.0
    return VideoInfo(path=path, fps=float(fps), frame_count=n, width=w, height=h,
                     duration_s=n / fps if fps else 0.0, scale=scale,
                     proc_width=int(round(w * scale)), proc_height=int(round(h * scale)))


def resize(frame: np.ndarray, info: VideoInfo) -> np.ndarray:
    if info.scale == 1.0:
        return frame
    return cv2.resize(frame, (info.proc_width, info.proc_height), interpolation=cv2.INTER_AREA)


def get_frame(path: str, index: int = 0, max_width: int = 960) -> np.ndarray:
    """One resized BGR frame (for previews / choosing ROIs / sampling colours)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            raise ValueError(f"Video has invalid size: {path}")
        target = max(0, min(index, n - 1)) if n > 0 else max(0, index)
        if target > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"Could not read frame {index} of {path}")
    scale = min(1.0, max_width / float(w)) if max_width else 1.0
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def iter_frames(path: str, info: VideoInfo, start: int = 0, end: Optional[int] = None,
                step: int = 1) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, resized BGR frame) for start, start+step, ... < end."""
    cap = cv2.VideoCapture(path)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start
    last = end if end is not None else info.frame_count
    try:
        while idx < last:
            if step == 1 or (idx - start) % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, resize(frame, info)
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()


def clamp_rect(r: Rect, width: int, height: int) -> Rect:
    x, y, w, h = [int(round(v)) for v in r]
    if w <= 0 or h <= 0:
        return 0, 0, width, height
    x = max(0, min(x, width - 2))
    y = max(0, min(y, height - 2))
    w = max(2, min(w, width - x))
    h = max(2, min(h, height - y))
    return x, y, w, h


def rect_mask(shape: Tuple[int, int], rects) -> np.ndarray:
    """uint8 mask (255 inside any rect)."""
    m = np.zeros(shape, np.uint8)
    for x, y, w, h in rects or []:
        m[max(0, y):y + h, max(0, x):x + w] = 255
    return m


def preview_with_grid(frame: np.ndarray, rects=None, grid: int = 50) -> np.ndarray:
    """Labelled pixel grid (and optional rectangles) to help choose coordinates."""
    img = frame.copy()
    h, w = img.shape[:2]
    for x in range(0, w, grid):
        cv2.line(img, (x, 0), (x, h), (200, 200, 200), 1)
        if x % (grid * 2) == 0:
            cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (0, 255, 255), 1, cv2.LINE_AA)
    for y in range(0, h, grid):
        cv2.line(img, (0, y), (w, y), (200, 200, 200), 1)
        if y % (grid * 2) == 0:
            cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (0, 255, 255), 1, cv2.LINE_AA)
    if rects is not None and len(rects) == 4 and np.isscalar(rects[0]):
        rects = [rects]
    colours = [(0, 255, 0), (255, 180, 0), (0, 0, 255), (255, 0, 255)]
    for i, r in enumerate(rects or []):
        x, y, rw, rh = r
        cv2.rectangle(img, (x, y), (x + rw, y + rh), colours[i % len(colours)], 2)
    return img
