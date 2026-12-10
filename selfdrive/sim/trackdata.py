"""Loading and preparing real circuit data.

Circuits come from TU Munich's racetrack-database
(https://github.com/TUMFTM/racetrack-database, LGPL-3.0; see
``tracks/LICENSE-racetrack-database``). Each CSV row is a centre-line point
``x_m, y_m, w_tr_right_m, w_tr_left_m`` in metres, about 5 m apart, as a
closed loop in racing direction. Data ``(x, y)`` maps to sim ``(x, z)``.
"""

from __future__ import annotations

import os
from importlib import resources
from importlib.resources.abc import Traversable

import numpy as np


def silverstone_resource() -> Traversable:
    return resources.files("selfdrive.sim.tracks") / "silverstone.csv"


def load_csv(source: str | os.PathLike | Traversable) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw ``(points (N,2), width_left (N,), width_right (N,))`` in file order."""
    with (source.open("r") if isinstance(source, Traversable) else open(source)) as f:
        data = np.loadtxt(f, delimiter=",", comments="#", ndmin=2)
    return data[:, :2].copy(), data[:, 3].copy(), data[:, 2].copy()


def _arc_lengths_closed(points: np.ndarray) -> np.ndarray:
    """Cumulative length at each point plus the total, for the closed loop."""
    closed = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _resample_closed_with(points: np.ndarray, extra: np.ndarray, spacing: float):
    """Resample a closed loop (and per-point columns ``extra`` (N,k)) by arc length."""
    cum = _arc_lengths_closed(points)
    n = max(8, int(round(cum[-1] / spacing)))
    targets = np.linspace(0.0, cum[-1], n, endpoint=False)
    cols = np.column_stack([points, extra])
    cols = np.vstack([cols, cols[:1]])
    out = np.column_stack([np.interp(targets, cum, cols[:, j]) for j in range(cols.shape[1])])
    return out[:, :2], out[:, 2:]


def resample_closed(points: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly spaced points (about ``spacing`` apart) along a closed polyline."""
    return _resample_closed_with(points, np.empty((len(points), 0)), spacing)[0]


def _circular_gaussian(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter along axis 0, wrapping around (``sigma`` in samples)."""
    half = int(np.ceil(4 * sigma))
    offsets = np.arange(-half, half + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    out = np.zeros_like(values)
    for k, w in zip(offsets, weights):
        out += w * np.roll(values, -k, axis=0)
    return out


def prepare_centerline(points: np.ndarray, width_left: np.ndarray, width_right: np.ndarray,
                       spacing: float = 1.0, sigma: float = 2.5):
    """Smooth and resample a closed centre line and its widths.

    Densifies to ``spacing``, applies a circular Gaussian of ``sigma`` metres
    (0 = none) to positions and widths, then resamples to ``spacing`` by arc
    length. Point 0 stays at the start of the input loop.
    """
    widths = np.column_stack([width_left, width_right])
    pts, w = _resample_closed_with(np.asarray(points, float), widths, spacing)
    if sigma > 0:
        smoothed = _circular_gaussian(np.column_stack([pts, w]), sigma / spacing)
        pts, w = _resample_closed_with(smoothed[:, :2], smoothed[:, 2:], spacing)
    return pts, w[:, 0].copy(), w[:, 1].copy()
