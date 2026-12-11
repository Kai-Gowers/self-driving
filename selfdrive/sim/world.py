"""The simulation world: one car on one track, stepped at a fixed timestep.

This is the seam a future RL environment will wrap: ``step(throttle, steer)``
in, ``StepInfo`` out, with no rendering dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .car import G, Car, CarState
from .track import Track

DT = 1 / 60


@dataclass(frozen=True)
class StepInfo:
    on_road: bool  # the car's reference point (rear axle centre) is on the track
    wheels_on_road: bool  # all four tyre outer edges are on the track
    lateral: float  # m from centerline, positive = right
    heading_error: float  # car yaw minus road heading, radians in [-pi, pi]
    s: float  # position along the track, m
    progress: float  # s / track length, [0, 1)
    distance: float  # net distance driven along the track since reset, m
    lap: int  # completed laps since reset (high-water mark: reversing doesn't undo one)
    speed: float  # m/s
    lap_time: float  # s elapsed in the current lap
    last_lap_time: float | None  # s, most recent completed lap since reset
    best_lap_time: float | None  # s, fastest flying lap (not the first lap after a reset)
    lateral_g: float  # sideways acceleration last step, in g (+ = to the right)
    longitudinal_g: float  # forward acceleration last step, in g (- = braking)


class World:
    GRASS_GRIP = 0.5  # grip multiplier off the track
    GRASS_DRAG = 3.0  # m/s^2 extra deceleration while moving on grass

    def __init__(self, track: Track | None = None):
        self.track = track or Track.silverstone()
        self.car = Car(CarState(0.0, 0.0, 0.0))
        self.best_lap_time: float | None = None  # survives reset(); a new World starts fresh
        self.reset()

    def reset(self, pose: tuple[float, float, float] | None = None,
              speed: float = 0.0) -> StepInfo:
        x, z, yaw = pose if pose is not None else self.track.start_pose()
        self.car.state = CarState(x=x, z=z, yaw=yaw, speed=speed)
        proj = self.track.project(x, z)  # full search: any old hint is stale
        self._hint = proj.index
        self._on_road = self.track.on_road(proj)
        self._s = proj.s
        self._s_start = proj.s  # laps count at the start/finish line, not at the start pose
        self._distance = 0.0
        self.time = 0.0  # sim seconds since reset
        self._laps = 0  # high-water mark of completed laps
        self._lap_start = 0.0
        self.lap_times: list[float] = []  # completed laps since reset, in order
        return self.info()

    def step(self, throttle: float, steer: float, dt: float = DT) -> StepInfo:
        # Grip comes from the surface the car was on at the start of the step.
        self.car.step(throttle, steer, dt, 1.0 if self._on_road else self.GRASS_GRIP)

        s = self.car.state
        proj = self.track.project(s.x, s.z, hint=self._hint)
        self._hint = proj.index
        self._on_road = self.track.on_road(proj)
        # Grass drag only slows forward motion: it's stronger than reverse drive,
        # so applying it backwards would leave a car stuck nose-first in the grass.
        if not self._on_road and s.speed > 0.0:
            slowed = max(0.0, abs(s.speed) - self.GRASS_DRAG * dt)
            s.a_long += (slowed - abs(s.speed)) * math.copysign(1.0, s.speed) / dt
            s.speed = math.copysign(slowed, s.speed)

        ds = proj.s - self._s
        half = self.track.length / 2
        if ds < -half:
            ds += self.track.length
        elif ds > half:
            ds -= self.track.length
        self._distance += ds
        self._s = proj.s

        self.time += dt
        pos = self._s_start + self._distance  # arc length from the line, unwrapped
        laps = math.floor(pos / self.track.length)
        if laps > self._laps:
            self._laps = laps
            # Interpolate when in this step the car crossed the line: at F1 speed
            # one tick is ~1.5 m, too coarse for comparing laps.
            frac = (pos - laps * self.track.length) / ds if ds > 0 else 0.0
            t_cross = self.time - dt * min(1.0, max(0.0, frac))
            lap_time = t_cross - self._lap_start
            self._lap_start = t_cross
            self.lap_times.append(lap_time)
            flying = len(self.lap_times) > 1
            if flying and (self.best_lap_time is None or lap_time < self.best_lap_time):
                self.best_lap_time = lap_time
        return self._info(proj)

    def wheels_on_road(self) -> bool:
        s = self.car.state
        return self._wheels_on_road(self.track.project(s.x, s.z, hint=self._hint).index)

    def _wheels_on_road(self, index: int) -> bool:
        near = self.track.project_near
        return all(self.track.on_road(near(x, z, index)) for x, z in self.car.wheel_points())

    def info(self) -> StepInfo:
        s = self.car.state
        return self._info(self.track.project(s.x, s.z, hint=self._hint))

    def _info(self, proj) -> StepInfo:
        s = self.car.state
        err = (s.yaw - proj.heading + math.pi) % (2 * math.pi) - math.pi
        return StepInfo(
            on_road=self.track.on_road(proj),
            wheels_on_road=self._wheels_on_road(proj.index),
            lateral=proj.lateral,
            heading_error=err,
            s=proj.s,
            progress=proj.s / self.track.length,
            distance=self._distance,
            lap=self._laps,
            speed=s.speed,
            lap_time=self.time - self._lap_start,
            last_lap_time=self.lap_times[-1] if self.lap_times else None,
            best_lap_time=self.best_lap_time,
            lateral_g=s.a_lat / G,
            longitudinal_g=s.a_long / G,
        )
