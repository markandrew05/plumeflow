"""Steady main directions over time.

A single flow field is noisy: judged frame by frame, the main directions of a
plume appear, vanish and swap places from one step to the next, so arrows
drawn from them flicker. `DirectionTracker` keeps a decaying memory of the
recent motion (per 10-degree direction bin: weight, summed motion and pixel
positions), finds the main directions in that memory, and follows each one
as a track with an identity:

* a new direction is shown only after it has been found `confirm` steps in a
  row, and with at least `appear_share` of the motion;
* a shown direction survives short gaps (`hold` steps) and is dropped only
  when it fades below `vanish_share` or stays missing;
* its angle, share, speed and position are eased, not jumped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .flow import HIST_BINS, MAX_MODES, _circ_dist, histogram_modes, image_angle_deg

_CENTRES = (np.arange(HIST_BINS) + 0.5) * (360.0 / HIST_BINS)


@dataclass
class _Track:
    deg: float
    share: float
    speed_px: float
    cx: float
    cy: float
    age: int = 1          # consecutive steps found
    missed: int = 0       # consecutive steps not found
    shown: bool = False   # confirmed
    visible: bool = False  # drawn this step


def _blend_deg(a: float, b: float, k: float) -> float:
    """Move angle a towards b by fraction k (shortest way round)."""
    d = (b - a + 180.0) % 360.0 - 180.0
    return (a + k * d) % 360.0


@dataclass
class DirectionTracker:
    half_life: float = 4.0       # steps for the memory to halve
    confirm: int = 3             # steps a new direction must last before it is shown
    hold: int = 3                # steps a shown direction may go missing
    appear_share: float = 0.22   # share needed to start showing a direction
    vanish_share: float = 0.12   # share below which a shown direction is dropped
    min_sep_deg: float = 60.0
    match_deg: float = 50.0      # how far a direction may turn between steps and stay the same track
    live_share: float = 0.06     # a direction must hold this share of the current step's motion too
    ease: float = 0.35           # fraction of the gap closed per step for displayed values
    _mem: Optional[np.ndarray] = field(default=None, repr=False)
    _now: Optional[np.ndarray] = field(default=None, repr=False)
    _last: list = field(default_factory=list, repr=False)
    _tracks: List[_Track] = field(default_factory=list, repr=False)

    @classmethod
    def for_step(cls, frame_step: int) -> "DirectionTracker":
        """Settings that cover about the same stretch of video for any frame step."""
        s = max(1, int(frame_step))
        return cls(half_life=max(1.5, 8.0 / s), confirm=max(3, round(6 / s)), hold=max(2, round(6 / s)))

    def reset(self) -> None:
        self._mem = None
        self._now = None
        self._last = []
        self._tracks = []

    # -- memory --------------------------------------------------------------
    def _observe(self, flow: np.ndarray, sel: np.ndarray, origin) -> None:
        """Add one step of flow (pixels `sel` of `flow`, placed at `origin`)."""
        fx, fy = flow[..., 0][sel], flow[..., 1][sel]
        ys, xs = np.nonzero(sel)
        mem = np.zeros((6, HIST_BINS))
        if fx.size:
            mag = np.hypot(fx, fy)
            ang = (np.degrees(np.arctan2(-fy, fx)) + 360.0) % 360.0
            idx = (ang // (360.0 / HIST_BINS)).astype(int) % HIST_BINS
            # per bin: speed weight, summed motion (x, y), speed-weighted
            # position (x, y), pixel count
            for r, w in enumerate((mag, fx, fy, mag * (xs + origin[0]), mag * (ys + origin[1]))):
                mem[r] = np.bincount(idx, weights=w, minlength=HIST_BINS)
            mem[5] = np.bincount(idx, minlength=HIST_BINS)
        self._now = mem[0]
        a = 0.5 ** (1.0 / self.half_life)
        self._mem = mem if self._mem is None else a * self._mem + (1 - a) * mem

    def _candidates(self) -> list:
        w, sfx, sfy, sx, sy, n = self._mem
        total = w.sum()
        if not total > 0:
            return []
        found = histogram_modes(w, min_share=self.vanish_share, min_sep_deg=self.min_sep_deg,
                                max_modes=HIST_BINS)
        if not found:
            return []
        owner = np.argmin(np.stack([_circ_dist(_CENTRES, c) for c, _ in found]), axis=0)
        now_total = self._now.sum()
        out = []
        for k, (c, share) in enumerate(found):
            m = owner == k
            wm = w[m].sum()
            # remembered but no longer happening (e.g. the old wind after a
            # change): not a candidate, so its track fades out
            if wm <= 0 or not now_total > 0 or self._now[m].sum() / now_total < self.live_share:
                continue
            out.append({"deg": image_angle_deg(sfx[m].sum(), sfy[m].sum()), "share": float(share),
                        "speed_px": float(wm / max(n[m].sum(), 1e-9)),
                        "cx": float(sx[m].sum() / wm), "cy": float(sy[m].sum() / wm)})
        return out

    # -- tracks --------------------------------------------------------------
    def update(self, flow: np.ndarray, sel: np.ndarray, origin=(0, 0)) -> list:
        """Feed one step; returns the directions to show now, largest first:
        [{deg, share, speed_px, cx, cy}] with (cx, cy) in the same frame as
        `origin` (use the box's top-left to get image coordinates)."""
        if not np.any(sel) and self._last:
            # nothing moved at all - typically a repeated video frame: keep
            # the arrows as they were instead of blanking them for a step
            return [dict(m) for m in self._last]
        self._observe(flow, sel, origin)
        cands = self._candidates()
        # greedy matching, closest pairs first
        pairs = sorted(((float(_circ_dist(t.deg, c["deg"])), i, j)
                        for i, t in enumerate(self._tracks) for j, c in enumerate(cands)))
        used_t, used_c = set(), set()
        for d, i, j in pairs:
            if d > self.match_deg or i in used_t or j in used_c:
                continue
            used_t.add(i); used_c.add(j)
            t, c = self._tracks[i], cands[j]
            k = self.ease
            t.deg = _blend_deg(t.deg, c["deg"], k)
            t.share += k * (c["share"] - t.share)
            t.speed_px += k * (c["speed_px"] - t.speed_px)
            t.cx += k * (c["cx"] - t.cx)
            t.cy += k * (c["cy"] - t.cy)
            t.age += 1
            t.missed = 0
        for i, t in enumerate(self._tracks):
            if i not in used_t:
                t.missed += 1
                t.age = 0 if not t.shown else t.age
                t.share *= 0.7
        for j, c in enumerate(cands):
            if j not in used_c:
                self._tracks.append(_Track(**c))
        keep = []
        for t in self._tracks:
            if t.shown:
                if t.missed > self.hold or (t.missed == 0 and t.share < self.vanish_share):
                    continue
                t.visible = t.missed <= 1   # a one-step gap is bridged; longer gaps hide it
            else:
                if t.missed > 0:
                    continue
                if t.age >= self.confirm and t.share >= self.appear_share:
                    t.shown = True
                t.visible = t.shown
            keep.append(t)
        # two tracks that drifted onto the same direction become one
        keep.sort(key=lambda t: (not t.shown, -t.share))
        merged: List[_Track] = []
        for t in keep:
            if any(_circ_dist(t.deg, o.deg) < self.min_sep_deg * 0.6 for o in merged):
                continue
            merged.append(t)
        self._tracks = merged
        shown = [t for t in merged if t.visible][:MAX_MODES]
        live = [t for t in merged if t.missed == 0]
        if not shown and live:
            # nothing confirmed (start of the plume, or right after the
            # direction changed): show the strongest current direction
            shown = [max(live, key=lambda t: t.share)]
        tot = sum(t.share for t in shown) or 1.0
        self._last = [{"deg": t.deg, "share": t.share / tot, "speed_px": t.speed_px, "cx": t.cx, "cy": t.cy}
                      for t in sorted(shown, key=lambda t: -t.share)]
        return [dict(m) for m in self._last]
