"""Observation vector for the RL environment (no rendering dependency)."""

from __future__ import annotations

import math

import numpy as np

from selfdrive.sim.track import Track
from selfdrive.sim.world import World

LOOKAHEAD_M: tuple[float, ...] = (5, 10, 15, 25, 35, 50, 65, 80, 100, 125, 150, 175, 200,
                                  225, 250)
OBS_SIZE: int = 6 + 3 * len(LOOKAHEAD_M)


class Observer:
    """Builds the observation: car state, tyre margins, then the road ahead."""

    def __init__(self, track: Track):
        self.track = track
        n = len(track.points)
        self._n = n
        self._offsets = [round(d) for d in LOOKAHEAD_M]  # points are 1 m apart
        curv = track.curvature(11) * 15.0
        wl = np.asarray(track.width_left, dtype=np.float64) / 10.0
        wr = np.asarray(track.width_right, dtype=np.float64) / 10.0
        # Per-point [curvature*15, wl/10, wr/10], so a lookahead is one row lookup.
        self._road = np.stack([curv, wl, wr], axis=1).astype(np.float32)

    def __call__(self, world: World) -> np.ndarray:
        track, car = self.track, world.car
        s = car.state
        proj = track.project(s.x, s.z, hint=world._hint)

        left = right = math.inf
        for x, z in car.wheel_points():
            p = track.project_near(x, z, proj.index)
            left = min(left, p.width_left + p.lateral)
            right = min(right, p.width_right - p.lateral)

        err = (s.yaw - proj.heading + math.pi) % (2 * math.pi) - math.pi
        obs = np.empty(OBS_SIZE, dtype=np.float32)
        obs[0] = s.speed / 90.0
        obs[1] = s.steer / car.params.max_steer
        obs[2] = proj.lateral / ((proj.width_left + proj.width_right) / 2)
        obs[3] = err / math.pi
        obs[4] = left / 10.0
        obs[5] = right / 10.0
        idx = (proj.index + np.asarray(self._offsets)) % self._n
        obs[6:] = self._road[idx].ravel()
        return obs
