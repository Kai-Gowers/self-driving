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

    def project(self, x: float, z: float) -> Projection:
        p = np.array([x, z])
        rel = p - self.points
        t = np.clip(np.einsum("ij,ij->i", rel, self._seg_vec) / self._seg_len**2, 0.0, 1.0)
        closest = self.points + self._seg_vec * t[:, None]
        i = int(np.argmin(np.einsum("ij,ij->i", p - closest, p - closest)))
        return self._projection(x, z, i, float(t[i]))

    def _projection(self, x: float, z: float, i: int, t: float) -> Projection:
        dx, dz = self._seg_vec[i] / self._seg_len[i]
        ox = x - (self.points[i, 0] + self._seg_vec[i, 0] * t)
        oz = z - (self.points[i, 1] + self._seg_vec[i, 1] * t)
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

    def heading_at(self, s: float) -> float:
        """Road heading at arc length ``s`` (wraps around the lap)."""
        i = int(np.searchsorted(self._cum_closed, s % self.length, side="right")) - 1
        return float(self._seg_heading[min(i, len(self.points) - 1)])

    def start_pose(self) -> tuple[float, float, float]:
        """(x, z, yaw) on the centerline at the start/finish line (point 0)."""
        x, z = self.points[0]
        return float(x), float(z), float(self._seg_heading[0])
