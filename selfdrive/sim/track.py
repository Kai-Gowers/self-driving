"""Closed-loop circuit defined by a smooth centerline on the x/z ground plane."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from importlib.resources.abc import Traversable

import numpy as np

from .trackdata import load_csv, prepare_centerline, resample_closed, silverstone_resource

# The original made-up loop (x, z) in metres: small and fast, kept for tests.
TEST_LOOP_CONTROL_POINTS = [
    (0, -80), (60, -90), (110, -60), (120, 0), (90, 40), (100, 90),
    (50, 120), (-10, 100), (-40, 50), (-90, 60), (-120, 10),
    (-100, -50), (-50, -70),
]


@dataclass(frozen=True)
class Projection:
    s: float  # distance along the centerline from the start, [0, length)
    lateral: float  # signed offset from centerline, positive = right of travel direction
    heading: float  # road direction at this point (same convention as car yaw)
    index: int  # nearest centerline segment (points[index] -> points[index + 1])
    width_left: float  # track width left of the centerline here, m
    width_right: float  # track width right of the centerline here, m


def _catmull_rom_closed(ctrl: np.ndarray, samples_per_seg: int) -> np.ndarray:
    n = len(ctrl)
    t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = ctrl[i - 1], ctrl[i], ctrl[(i + 1) % n], ctrl[(i + 2) % n]
        out.append(
            0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                   + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3)
        )
    return np.concatenate(out)


class Track:
    """A closed circuit.

    ``points`` is the evenly spaced centerline (N, 2); ``width_left`` and
    ``width_right`` (N,) are the track's extent either side of it, in metres.
    """

    def __init__(self, points: np.ndarray, width_left: np.ndarray | float,
                 width_right: np.ndarray | float):
        self.points = np.asarray(points, dtype=float)
        n = len(self.points)
        self.width_left = np.broadcast_to(np.asarray(width_left, float), (n,)).copy()
        self.width_right = np.broadcast_to(np.asarray(width_right, float), (n,)).copy()

        nxt = np.roll(self.points, -1, axis=0)
        self._seg_vec = nxt - self.points
        self._seg_len = np.linalg.norm(self._seg_vec, axis=1)
        self._cum_closed = np.concatenate([[0.0], np.cumsum(self._seg_len)])
        self.cum_length = self._cum_closed[:-1]
        self.length = float(self._cum_closed[-1])
        self._seg_heading = np.arctan2(self._seg_vec[:, 0], self._seg_vec[:, 1])
        # Plain-float copies for the per-step windowed search (faster than numpy
        # on a few dozen segments).
        self._px, self._pz = self.points[:, 0].tolist(), self.points[:, 1].tolist()
        self._vx, self._vz = self._seg_vec[:, 0].tolist(), self._seg_vec[:, 1].tolist()
        self._len2 = (self._seg_len**2).tolist()
        # Bounding circles over runs of CHUNK segments, so a full search can skip
        # the parts of the lap that can't hold the nearest point.
        starts = np.arange(0, n, self.CHUNK)
        centres, radii = [], []
        for a in starts:
            pts = self.points[np.arange(a, min(a + self.CHUNK, n) + 1) % n]
            c = pts.mean(axis=0)
            centres.append(c)
            radii.append(np.linalg.norm(pts - c, axis=1).max())
        self._chunk_start = starts
        self._chunk_centre = np.array(centres)
        self._chunk_radius = np.array(radii)

        # Smooth per-point tangents/normals (central difference) for meshes.
        tangent = nxt - np.roll(self.points, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangents = tangent
        self.right_normals = np.column_stack([tangent[:, 1], -tangent[:, 0]])

    @classmethod
    def from_csv(cls, source: str | os.PathLike | Traversable) -> "Track":
        """A circuit from a TUMFTM racetrack-database CSV, smoothed and at 1 m spacing."""
        return cls(*prepare_centerline(*load_csv(source)))

    @classmethod
    def silverstone(cls) -> "Track":
        return cls.from_csv(silverstone_resource())

    @classmethod
    def default(cls) -> "Track":
        return cls.silverstone()

    @classmethod
    def test_loop(cls) -> "Track":
        """The original 753 m made-up loop, 10 m wide."""
        dense = _catmull_rom_closed(np.asarray(TEST_LOOP_CONTROL_POINTS, float), 60)
        return cls(resample_closed(dense, 1.0), 5.0, 5.0)

    # Windowed search around a hint: segments hint-BACK .. hint+AHEAD. If the
    # nearest one there is further than FALLBACK metres away (stale hint, car far
    # off the circuit), search the whole track instead.
    WINDOW_BACK = 10
    WINDOW_AHEAD = 30
    FALLBACK = 20.0
    CHUNK = 32

    def project(self, x: float, z: float, hint: int | None = None) -> Projection:
        """Nearest point on the centerline to (x, z).

        ``hint`` is the segment index of a recent projection (e.g. the previous
        step's ``Projection.index``); it makes the search local and fast.
        """
        best_i, best_d2 = 0, math.inf
        if hint is not None:
            best_i, best_d2 = self._nearest_in_range(
                x, z, hint - self.WINDOW_BACK, hint + self.WINDOW_AHEAD + 1)
            if best_d2 <= self.FALLBACK**2:
                return self._projection(x, z, best_i)
        # Full search: visit chunks nearest-first, skipping any whose bounding
        # circle is further away than the best segment found so far.
        gap = np.hypot(self._chunk_centre[:, 0] - x, self._chunk_centre[:, 1] - z) - self._chunk_radius
        for c in np.argsort(gap):
            g = gap[c]
            if g > 0 and g * g > best_d2:
                break
            a = int(self._chunk_start[c])
            i, d2 = self._nearest_in_range(x, z, a, min(a + self.CHUNK, len(self._px)))
            if d2 < best_d2:
                best_i, best_d2 = i, d2
        return self._projection(x, z, best_i)

    def project_near(self, x: float, z: float, index: int, back: int = 4,
                     ahead: int = 8) -> Projection:
        """Nearest centerline point among segments index-back .. index+ahead only.

        No fallback: for points known to be close to ``index`` (e.g. the car's tyres).
        """
        i, _ = self._nearest_in_range(x, z, index - back, index + ahead + 1)
        return self._projection(x, z, i)

    def _nearest_in_range(self, x: float, z: float, start: int, stop: int) -> tuple[int, float]:
        """Nearest segment among indices start..stop-1 (wrapping) and its squared distance."""
        n = len(self._px)
        px, pz, vx, vz, len2 = self._px, self._pz, self._vx, self._vz, self._len2
        best_i, best_d2 = start % n, math.inf
        for k in range(start, stop):
            i = k % n
            rx, rz = x - px[i], z - pz[i]
            t = (rx * vx[i] + rz * vz[i]) / len2[i]
            t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
            ex, ez = rx - vx[i] * t, rz - vz[i] * t
            d2 = ex * ex + ez * ez
            if d2 < best_d2:
                best_i, best_d2 = i, d2
        return best_i, best_d2

    def _projection(self, x: float, z: float, i: int) -> Projection:
        # Recompute t here in plain floats so windowed and full searches agree exactly.
        vx, vz, length = self._vx[i], self._vz[i], self._seg_len[i]
        t = ((x - self._px[i]) * vx + (z - self._pz[i]) * vz) / self._len2[i]
        t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
        dx, dz = vx / length, vz / length
        ox = x - (self._px[i] + vx * t)
        oz = z - (self._pz[i] + vz * t)
        j = (i + 1) % len(self.points)
        return Projection(
            s=float(self._cum_closed[i] + t * self._seg_len[i]) % self.length,
            lateral=float(ox * dz - oz * dx),  # dot with right normal (dz, -dx)
            heading=math.atan2(dx, dz),
            index=i,
            width_left=float(self.width_left[i] + t * (self.width_left[j] - self.width_left[i])),
            width_right=float(self.width_right[i] + t * (self.width_right[j] - self.width_right[i])),
        )

    @staticmethod
    def on_road(p: Projection) -> bool:
        return -p.width_left <= p.lateral <= p.width_right

    def is_on_road(self, x: float, z: float) -> bool:
        return self.on_road(self.project(x, z))

    def curvature(self, smoothing: int = 11) -> np.ndarray:
        """Signed curvature per point (rad of heading per metre, + = right-hand bend),
        averaged over ``smoothing`` neighbouring points around the loop."""
        h = np.unwrap(np.arctan2(self.tangents[:, 0], self.tangents[:, 1]))
        step = np.linalg.norm(np.roll(self.points, -1, axis=0) - self.points, axis=1)
        k = np.gradient(h) / step
        w = smoothing
        before, after = w // 2, w - 1 - w // 2  # any window size, odd or even
        padded = np.concatenate([k[len(k) - before:], k, k[:after]])
        return np.convolve(padded, np.ones(w) / w, mode="valid")

    def heading_at(self, s: float) -> float:
        """Road heading at arc length ``s`` (wraps around the lap)."""
        i = int(np.searchsorted(self._cum_closed, s % self.length, side="right")) - 1
        return float(self._seg_heading[min(i, len(self.points) - 1)])

    def start_pose(self) -> tuple[float, float, float]:
        """(x, z, yaw) on the centerline at the start/finish line (point 0)."""
        x, z = self.points[0]
        return float(x), float(z), float(self._seg_heading[0])
