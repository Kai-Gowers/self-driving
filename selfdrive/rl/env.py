"""Gymnasium environment: drive the car around the track as fast as possible."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from selfdrive.sim.laptime import estimate_lap
from selfdrive.sim.track import Track
from selfdrive.sim.world import World

from .observation import OBS_SIZE, Observer

EDGE_MARGIN = 1.5  # m kept between a random start and the track edge
MAX_START_TRIES = 100


class DriveEnv(gym.Env):
    """Action ``[throttle, steer]``; reward is metres of progress along the track.

    Leaving the track (any tyre edge) costs ``crash_penalty`` and terminates.
    """

    metadata = {"render_modes": []}

    def __init__(self, track: Track | None = None, max_time: float = 150.0,
                 crash_penalty: float = 300.0, action_repeat: int = 4,
                 standstill_share: float = 0.1):
        self.world = World(track)
        self.observer = Observer(self.world.track)
        self.max_time = max_time
        self.crash_penalty = crash_penalty
        self.action_repeat = action_repeat
        self.standstill_share = standstill_share
        self._speeds = estimate_lap(self.world.track).speeds
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if (options or {}).get("start") == "line" or \
                self.np_random.random() < self.standstill_share:
            self.world.reset()
        else:
            self._random_start()
        return self.observer(self.world), {}

    def _random_start(self) -> None:
        track, rng = self.world.track, self.np_random
        for _ in range(MAX_START_TRIES):
            i = int(rng.integers(len(track.points)))
            lo = -(track.width_left[i] - EDGE_MARGIN)
            hi = track.width_right[i] - EDGE_MARGIN
            lateral = rng.uniform(lo, hi)
            x, z = track.points[i] + lateral * track.right_normals[i]
            yaw = track.heading_at(track.cum_length[i]) + rng.uniform(-0.05, 0.05)
            speed = rng.uniform(0.5, 1.0) * float(self._speeds[i])
            self.world.reset((float(x), float(z), float(yaw)), speed)
            if self.world.wheels_on_road():
                return
        self.world.reset()  # unreachable in practice: fall back to the line

    def step(self, action):
        throttle, steer = float(action[0]), float(action[1])
        world = self.world
        d0 = world.info().distance
        crashed = False
        for _ in range(self.action_repeat):
            info = world.step(throttle, steer)
            if not info.wheels_on_road:
                crashed = True
                break
        reward = info.distance - d0 - (self.crash_penalty if crashed else 0.0)
        truncated = world.time >= self.max_time
        return (self.observer(world), float(reward), crashed, truncated,
                {"lap_times": list(world.lap_times), "crashed": crashed})
