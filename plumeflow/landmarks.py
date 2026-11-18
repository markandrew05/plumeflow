"""Find the volcano's summit and the foot of one flank by tracing its outline.

Used to suggest the two calibration points; the user drags them if they are off.

    colour edges (Lab, Gaussian blur, vertical Sobel)
      -> start just below the crater box, which sits on the vent
      -> follow the strongest edge sideways, column by column, keeping it
         continuous (the mountain's outline against the sky)
      -> summit: highest point of the traced outline near the box
      -> foot:   walk down each flank until it levels off; keep the longer drop
"""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np


def edge_strength(frame: np.ndarray) -> np.ndarray:
    """Vertical colour-edge strength: large where sky meets land (either brighter or darker)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    e = np.zeros(frame.shape[:2], np.float32)
    for c, w in ((0, 1.0), (1, 1.5), (2, 1.5)):   # a and b weigh more: blue sky vs warm/green land
        e += w * np.abs(cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3))
    e = cv2.GaussianBlur(e, (1, 5), 0)
    # a mountain outline has land below it; the top of a cloud has white cloud below it
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cloud = ((hsv[..., 1] < 45) & (hsv[..., 2] > 165)).astype(np.float32)
    below = cv2.blur(cloud, (5, 10), anchor=(2, 0))          # mean over the 10 rows under each pixel
    below = np.roll(below, -3, axis=0)
    return e * (1.0 - 0.85 * below)


def _trace(edge: np.ndarray, x0: int, y0: int, step: int, up: int = 3, down: int = 5,
           min_frac: float = 0.25, patience: int = 6) -> list:
    """Follow the outline from (x0, y0) one column at a time in direction `step`."""
    H, W = edge.shape
    ref = max(float(edge[y0, x0]), 1e-3)
    pts, y, weak, x = [], y0, 0, x0 + step
    while 0 <= x < W:
        lo, hi = max(0, y - up), min(H, y + down + 1)
        col = edge[lo:hi, x]
        y_new = lo + int(np.argmax(col))
        if col.max() < min_frac * ref:
            weak += 1
            if weak >= patience:
                break
        else:
            weak = 0
        y = y_new
        pts.append((x, y))
        x += step
    return pts[: max(0, len(pts) - weak)]


def _foot(points: list, summit_y: int, win: int = 25, flat: float = 0.05,
          rise: int = 8) -> Optional[tuple]:
    """Lowest point of a traced flank before it levels off or climbs again (or its end)."""
    if len(points) < win + 1:
        return None
    low = points[0]
    for i in range(0, len(points) - win):
        x, y = points[i]
        if y > low[1]:
            low = points[i]
        if y < low[1] - rise:           # outline climbs again: another hill or trees
            break
        if y - summit_y >= 10 and (points[i + win][1] - y) / win < flat:
            break                       # nearly level: the slope has ended
    else:
        if points[-1][1] > low[1]:
            low = points[-1]
    return low


def _roughness(points: list) -> float:
    """Mean jaggedness (|second difference|): tree lines are rough, mountain flanks smooth."""
    if len(points) < 3:
        return 0.0
    y = np.array([p[1] for p in points], float)
    return float(np.mean(np.abs(np.diff(y, 2))))


def _looks_like_mountain_top(frame: np.ndarray, x: int, y: int) -> bool:
    """Below a real summit there is rock, darker than the sky above it and not green trees.
    The top of a cloud fails (white below), and so does a tree line (green below)."""
    H, W = frame.shape[:2]
    x0, x1 = max(0, x - 8), min(W, x + 9)
    above = frame[max(0, y - 25):max(0, y - 5), x0:x1]
    below = frame[min(H, y + 5):min(H, y + 25), x0:x1]
    if above.size == 0 or below.size == 0:
        return False
    hsv_a = cv2.cvtColor(above, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    hsv_b = cv2.cvtColor(below, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    darker = hsv_b[:, 2].mean() <= hsv_a[:, 2].mean() - 10
    green = ((hsv_b[:, 0] > 25) & (hsv_b[:, 0] < 95) & (hsv_b[:, 1] > 60)).mean() > 0.5
    return bool(darker and not green)


def find_summit_and_foot(frame: np.ndarray, roi: Optional[Sequence[float]] = None) -> dict:
    """Suggest the summit and a foot point (pixel coordinates in `frame`).

    `roi` (x, y, w, h) is the crater box; its bottom edge should sit on the vent.
    Returns {"summit": [x, y], "foot": [x, y], "confidence": "good" | "low"}.
    """
    H, W = frame.shape[:2]
    edge = edge_strength(frame)
    if roi is not None and roi[2] > 0 and roi[3] > 0:
        cx, by, bw, bh = roi[0] + roi[2] / 2, roi[1] + roi[3], roi[2], roi[3]
    else:
        cx, by, bw, bh = W / 2, H / 2, W / 4, H / 4
    # start: the strongest edge in a window around the box's bottom centre
    x0 = int(min(W - 1, max(0, cx)))
    lo, hi = int(max(0, by - 0.6 * bh)), int(min(H, by + 0.6 * bh))
    if hi - lo < 3:
        raise ValueError("crater box is outside the picture")
    y0 = lo + int(np.argmax(edge[lo:hi, x0]))
    left = _trace(edge, x0, y0, -1)[::-1]
    right = _trace(edge, x0, y0, +1)
    outline = left + [(x0, y0)] + right
    # the summit is under the vent box, not up in the plume rising out of it
    near = [(x, y) for x, y in outline if abs(x - cx) <= 0.75 * bw and y >= by - 0.5 * bh]
    if not near:
        raise ValueError("no outline under the crater box")
    sx, sy = min(near, key=lambda p: p[1])
    i = outline.index((sx, sy))
    sides = []
    for flank in (outline[:i + 1][::-1], outline[i:]):
        f = _foot(flank, sy)
        if f:
            part = flank[: flank.index(f) + 1]
            sides.append((f, (f[1] - sy) / (1.0 + 2.0 * _roughness(part))))
    if not sides:
        raise ValueError("could not follow the volcano's outline")
    fx, fy = max(sides, key=lambda s: s[1])[0]
    drop = fy - sy
    confidence = ("good" if drop >= max(15, 0.12 * H) and abs(fx - sx) >= drop
                  and _looks_like_mountain_top(frame, sx, sy) else "low")
    if confidence == "low":
        # outline hidden (cloud, trees): the vent sits on the summit, so start the summit at the
        # bottom of the crater box, and the foot clearly down-left of it, easy to grab and drag
        sx, sy = int(min(W - 1, max(0, cx))), int(min(H - 1, max(0, by)))
        fx = int(max(10, sx - 0.25 * W))
        fy = int(min(H - 10, sy + 0.18 * H))
    return {"summit": [int(sx), int(sy)], "foot": [int(fx), int(fy)], "confidence": confidence,
            "outline": [[int(x), int(y)] for x, y in outline[:: max(1, len(outline) // 200)]]}
