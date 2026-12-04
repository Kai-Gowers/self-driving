"""Closed-loop road defined by a smooth centerline on the x/z ground plane."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# A curvy, non-self-intersecting loop (x, z) in metres.
DEFAULT_CONTROL_POINTS = [
    (0, -80), (60, -90), (110, -60), (120, 0), (90, 40), (100, 90),
    (50, 120), (-10, 100), (-40, 50), (-90, 60), (-120, 10),
    (-100, -50), (-50, -70),
]


@dataclass(frozen=True)
class Projection:
    s: float  # distance along the centerline from the start, [0, length)
    lateral: float  # signed offset from centerline, positive = right of travel direction
    heading: float  # road direction at this point (same convention as car yaw)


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


def _resample_closed(dense: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([dense, dense[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(8, int(round(cum[-1] / spacing)))
    targets = np.linspace(0, cum[-1], n, endpoint=False)
    return np.column_stack([np.interp(targets, cum, closed[:, 0]),
                            np.interp(targets, cum, closed[:, 1])])


class Track:
    """A closed two-lane road. ``points`` is the evenly spaced centerline."""

    def __init__(self, control_points, width: float = 10.0, lanes: int = 2,
                 spacing: float = 1.0):
        ctrl = np.asarray(control_points, dtype=float)
        self.width = width
        self.lanes = lanes
        self.lane_width = width / lanes
        self.points = _resample_closed(_catmull_rom_closed(ctrl, 60), spacing)

        nxt = np.roll(self.points, -1, axis=0)
        self._seg_vec = nxt - self.points
        self._seg_len = np.linalg.norm(self._seg_vec, axis=1)
        self._cum_closed = np.concatenate([[0.0], np.cumsum(self._seg_len)])
        self.cum_length = self._cum_closed[:-1]
        self.length = float(self._cum_closed[-1])

        # Smooth per-point tangents/normals (central difference) for meshes.
        tangent = nxt - np.roll(self.points, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangents = tangent
        self.right_normals = np.column_stack([tangent[:, 1], -tangent[:, 0]])

    @classmethod
    def default(cls) -> "Track":
        return cls(DEFAULT_CONTROL_POINTS)

    def project(self, x: float, z: float) -> Projection:
        p = np.array([x, z])
        rel = p - self.points
        t = np.clip(np.einsum("ij,ij->i", rel, self._seg_vec) / self._seg_len**2, 0.0, 1.0)
        closest = self.points + self._seg_vec * t[:, None]
        i = int(np.argmin(np.einsum("ij,ij->i", p - closest, p - closest)))

        dx, dz = self._seg_vec[i] / self._seg_len[i]
        off = p - closest[i]
        lateral = float(off[0] * dz - off[1] * dx)  # dot with right normal (dz, -dx)
        s = float(self._cum_closed[i] + t[i] * self._seg_len[i]) % self.length
        return Projection(s=s, lateral=lateral, heading=math.atan2(dx, dz))

    def is_on_road(self, x: float, z: float) -> bool:
        return abs(self.project(x, z).lateral) <= self.width / 2

    def start_pose(self) -> tuple[float, float, float]:
        """(x, z, yaw) at the start line, centred in the right-hand lane."""
        offset = self.right_normals[0] * self.lane_width / 2
        x, z = self.points[0] + offset
        dx, dz = self._seg_vec[0]
        return float(x), float(z), math.atan2(dx, dz)
