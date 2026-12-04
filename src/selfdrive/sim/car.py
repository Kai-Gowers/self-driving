"""Kinematic bicycle-model car.

Coordinate frame matches Ursina (y-up): the car drives on the x/z ground
plane. ``yaw`` is the heading in radians, 0 = facing +z, positive = turning
clockwise seen from above (i.e. towards +x), which is also how Ursina's
``rotation_y`` works, so the renderer can use ``degrees(yaw)`` directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class CarParams:
    wheelbase: float = 2.6  # m
    max_steer: float = math.radians(32)  # front wheel angle at low speed
    steer_rate: float = math.radians(140)  # how fast the wheels can turn, rad/s
    steer_speed_falloff: float = 14.0  # m/s; higher speed -> less max steer
    max_accel: float = 7.0  # m/s^2
    brake_decel: float = 14.0  # m/s^2
    reverse_accel: float = 4.0  # m/s^2
    max_speed: float = 30.0  # m/s (~108 km/h)
    max_reverse_speed: float = 6.0  # m/s
    drag: float = 0.04  # 1/s, proportional to speed
    rolling_resistance: float = 1.0  # m/s^2, constant while moving


@dataclass
class CarState:
    x: float
    z: float
    yaw: float
    speed: float = 0.0  # m/s, negative when reversing
    steer: float = 0.0  # current front wheel angle, rad (positive = right)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Car:
    state: CarState
    params: CarParams = field(default_factory=CarParams)

    def step(self, throttle: float, steer: float, dt: float) -> None:
        """Advance the car by ``dt`` seconds.

        throttle in [-1, 1]: positive accelerates forward; negative brakes
        while moving forward, then reverses once (nearly) stopped.
        steer in [-1, 1]: positive steers right, negative left.
        """
        p, s = self.params, self.state
        throttle = max(-1.0, min(1.0, throttle))
        steer = max(-1.0, min(1.0, steer))

        # Steering: rate-limited towards a target that shrinks with speed.
        max_steer = p.max_steer / (1.0 + abs(s.speed) / p.steer_speed_falloff)
        target = steer * max_steer
        max_delta = p.steer_rate * dt
        s.steer += max(-max_delta, min(max_delta, target - s.steer))

        # Longitudinal: driver input.
        if throttle >= 0:
            accel = throttle * p.max_accel
        elif s.speed > 0.1:
            accel = throttle * p.brake_decel
        else:
            accel = throttle * p.reverse_accel
        new_speed = s.speed + accel * dt
        if s.speed > 0 and throttle < 0 and new_speed < 0:
            new_speed = 0.0  # braking stops the car; reversing starts next step

        # Resistances always pull towards zero and never flip the sign.
        resist = (p.drag * abs(new_speed) + p.rolling_resistance) * dt
        if abs(new_speed) <= resist and throttle == 0:
            new_speed = 0.0
        elif new_speed > 0:
            new_speed = max(0.0, new_speed - resist)
        elif new_speed < 0:
            new_speed = min(0.0, new_speed + resist)

        s.speed = max(-p.max_reverse_speed, min(p.max_speed, new_speed))

        # Kinematic bicycle model.
        if s.speed != 0.0:
            s.yaw = _wrap_angle(s.yaw + s.speed / p.wheelbase * math.tan(s.steer) * dt)
        s.x += s.speed * math.sin(s.yaw) * dt
        s.z += s.speed * math.cos(s.yaw) * dt
