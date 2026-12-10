"""Quasi-steady-state lap-time estimate: the fastest flying lap along the centre line.

At each centre-line point the car may go no faster than its grip allows for
that point's curvature. A forward pass accelerates out of corners (engine and
traction limits, minus drag) and a backward pass brakes into them, both
sharing grip with cornering through the same friction circle as ``Car.step``.
The centre line isn't the racing line, so a driver using the track's width
(or an RL agent) should beat this. It's a physics check and a benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .car import G, Car, CarParams, CarState
from .track import Track

V_CAP = 120.0  # m/s, above any reachable speed; caps "no corner limit" points


@dataclass(frozen=True)
class LapEstimate:
    time: float  # s, flying lap
    speeds: np.ndarray  # (N,) m/s at each centre-line point


def estimate_lap(track: Track, params: CarParams | None = None,
                 curvature_smoothing: int = 21) -> LapEstimate:
    """Fastest flying lap along ``track``'s centre line for a car with ``params``.

    Curvature is averaged over ``curvature_smoothing`` metres: the car absorbs
    shorter wiggles in the survey line within the track's width.
    """
    car = Car(CarState(0.0, 0.0, 0.0), params or CarParams())
    p = car.params
    k = np.abs(track.curvature(curvature_smoothing))
    ds = np.linalg.norm(np.roll(track.points, -1, axis=0) - track.points, axis=1)
    n = len(k)

    # Corner speed: v^2 * k = mu * (G + kd * v^2)  ->  v^2 = mu*G / (k - mu*kd).
    kd = 0.5 * p.rho * p.cla / p.mass
    over = k > p.mu * kd
    cap = np.full(n, V_CAP)
    cap[over] = np.minimum(V_CAP, np.sqrt(p.mu * G / (k[over] - p.mu * kd)))

    def spare_grip(v: float, kk: float) -> float:
        g = car.grip_limit(v)
        lat = v * v * kk
        return math.sqrt(max(g * g - lat * lat, 0.0))

    v = cap.copy()
    for _ in range(2):  # twice round so the loop's start and end speeds agree
        for i in range(n):  # forward: accelerate out of corners
            j = (i + 1) % n
            a = min(car.drive_limit(v[i]), spare_grip(v[i], k[i])) - car.resistance(v[i])
            v[j] = min(v[j], math.sqrt(max(v[i] ** 2 + 2 * a * ds[i], 0.0)))
        for i in range(n - 1, -1, -1):  # backward: brake into corners
            j = (i + 1) % n
            a = spare_grip(v[j], k[j]) + car.resistance(v[j])
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * a * ds[i]))

    mean = (v + np.roll(v, -1)) / 2
    return LapEstimate(time=float(np.sum(ds / mean)), speeds=v)
