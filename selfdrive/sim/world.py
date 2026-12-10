"""The simulation world: one car on one track, stepped at a fixed timestep.

This is the seam a future RL environment will wrap: ``step(throttle, steer)``
in, ``StepInfo`` out, with no rendering dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .car import Car, CarState
from .track import Track

DT = 1 / 60


@dataclass(frozen=True)
class StepInfo:
    on_road: bool
    lateral: float  # m from centerline, positive = right
    heading_error: float  # car yaw minus road heading, radians in [-pi, pi]
    s: float  # position along the track, m
    progress: float  # s / track length, [0, 1)
    distance: float  # net distance driven along the track since reset, m
    lap: int  # completed laps
    speed: float  # m/s


class World:
    grass_max_speed = 6.0  # m/s; grass bleeds speed down to this
    grass_decel = 20.0  # m/s^2

    def __init__(self, track: Track | None = None):
        self.track = track or Track.silverstone()
        self.car = Car(CarState(0.0, 0.0, 0.0))
        self.reset()

    def reset(self) -> StepInfo:
        x, z, yaw = self.track.start_pose()
        self.car.state = CarState(x=x, z=z, yaw=yaw)
        proj = self.track.project(x, z)  # full search: any old hint is stale
        self._hint = proj.index
        self._s = proj.s
        self._distance = 0.0
        return self.info()

    def step(self, throttle: float, steer: float, dt: float = DT) -> StepInfo:
        self.car.step(throttle, steer, dt)

        s = self.car.state
        proj = self.track.project(s.x, s.z, hint=self._hint)
        self._hint = proj.index
        if not self.track.on_road(proj) and abs(s.speed) > self.grass_max_speed:
            sign = 1.0 if s.speed > 0 else -1.0
            s.speed = sign * max(self.grass_max_speed, abs(s.speed) - self.grass_decel * dt)

        ds = proj.s - self._s
        half = self.track.length / 2
        if ds < -half:
            ds += self.track.length
        elif ds > half:
            ds -= self.track.length
        self._distance += ds
        self._s = proj.s
        return self._info(proj)

    def info(self) -> StepInfo:
        s = self.car.state
        return self._info(self.track.project(s.x, s.z, hint=self._hint))

    def _info(self, proj) -> StepInfo:
        s = self.car.state
        err = (s.yaw - proj.heading + math.pi) % (2 * math.pi) - math.pi
        return StepInfo(
            on_road=self.track.on_road(proj),
            lateral=proj.lateral,
            heading_error=err,
            s=proj.s,
            progress=proj.s / self.track.length,
            distance=self._distance,
            lap=max(0, math.floor(self._distance / self.track.length)),
            speed=s.speed,
        )
