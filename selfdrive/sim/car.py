"""F1 car: kinematic bicycle model with a speed-dependent grip limit.

Coordinate frame matches Ursina (y-up): the car drives on the x/z ground
plane. ``yaw`` is the heading in radians, 0 = facing +z, positive = turning
clockwise seen from above (i.e. towards +x), which is also how Ursina's
``rotation_y`` works, so the renderer can use ``degrees(yaw)`` directly.

Grip model: the tyres can supply at most ``grip_limit(v)`` of acceleration,
which grows with speed as downforce presses the car into the track. Cornering
and driving/braking share that budget (a friction circle). When the driver
asks for more, both demands are scaled back together; a cut in lateral
demand means the car turns less than the wheels ask: understeer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

G = 9.81  # m/s^2


@dataclass
class CarParams:
    """2026-regulation F1 car, tuned so acceleration, top speed, braking and
    grip land in real-world ranges (see the F1 car design doc)."""

    wheelbase: float = 3.4  # m, 2026 maximum
    mass: float = 800.0  # kg, 768 kg minimum + fuel
    power: float = 600_000.0  # W, effective at the wheels
    cda: float = 1.1  # m^2, drag area
    cla: float = 3.0  # m^2, downforce area
    mu: float = 2.0  # tyre friction coefficient
    traction: float = 0.55  # share of the grip budget the driven rear wheels can use
    rho: float = 1.225  # kg/m^3, air density
    max_steer: float = math.radians(20)  # front wheel angle at full lock
    steer_rate: float = math.radians(140)  # how fast the wheels can turn, rad/s
    rolling_resistance: float = 0.15  # m/s^2, constant while moving
    reverse_accel: float = 2.0  # m/s^2
    max_reverse_speed: float = 3.0  # m/s
    rear_tyre_outer: float = 0.95  # m from the centreline to the rear tyres' outer edges
    front_tyre_outer: float = 0.90  # m from the centreline to the front tyres' outer edges


@dataclass
class CarState:
    x: float
    z: float
    yaw: float
    speed: float = 0.0  # m/s, negative when reversing
    steer: float = 0.0  # current front wheel angle, rad (positive = right)
    a_lat: float = 0.0  # m/s^2 actually used last step, positive = to the right
    a_long: float = 0.0  # m/s^2 net change in speed last step


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Car:
    state: CarState
    params: CarParams = field(default_factory=CarParams)

    def wheel_points(self) -> list[tuple[float, float]]:
        """World (x, z) of the four tyre outer edges: rear-left, rear-right, front-left, front-right."""
        p, s = self.params, self.state
        fx, fz = math.sin(s.yaw), math.cos(s.yaw)
        rx, rz = math.cos(s.yaw), -math.sin(s.yaw)
        out = []
        for ahead, half in ((0.0, p.rear_tyre_outer), (p.wheelbase, p.front_tyre_outer)):
            cx, cz = s.x + fx * ahead, s.z + fz * ahead
            out.append((cx - rx * half, cz - rz * half))
            out.append((cx + rx * half, cz + rz * half))
        return out

    def grip_limit(self, speed: float, grip: float = 1.0) -> float:
        """Most acceleration (m/s^2, any direction) the tyres can give at ``speed``.

        ``grip`` scales it for the surface (1.0 on track).
        """
        p = self.params
        return grip * p.mu * (G + 0.5 * p.rho * p.cla * speed * speed / p.mass)

    def drive_limit(self, speed: float, grip: float = 1.0) -> float:
        """Most forward acceleration from the engine: power-limited at speed,
        traction-limited (rear wheels only) at low speed."""
        p = self.params
        return min(p.power / (p.mass * max(abs(speed), 1.0)),
                   p.traction * self.grip_limit(speed, grip))

    def resistance(self, speed: float) -> float:
        """Deceleration magnitude from aero drag and rolling resistance."""
        p = self.params
        return 0.5 * p.rho * p.cda * speed * speed / p.mass + p.rolling_resistance

    def step(self, throttle: float, steer: float, dt: float, grip: float = 1.0) -> None:
        """Advance the car by ``dt`` seconds.

        throttle in [-1, 1]: positive accelerates forward; negative brakes
        while moving forward, then reverses once (nearly) stopped.
        steer in [-1, 1]: positive steers right, negative left.
        grip: surface grip multiplier (1.0 on track).
        """
        p, s = self.params, self.state
        throttle = max(-1.0, min(1.0, throttle))
        steer = max(-1.0, min(1.0, steer))
        v = s.speed

        # Steering: wheel angle rate-limited towards the target, full authority.
        max_delta = p.steer_rate * dt
        s.steer += max(-max_delta, min(max_delta, steer * p.max_steer - s.steer))

        # What the wheels and pedals ask for.
        omega = v * math.tan(s.steer) / p.wheelbase
        a_lat = v * omega
        reversing = throttle < 0 and v <= 0.1
        if throttle >= 0:
            a_long = throttle * self.drive_limit(v, grip)
        elif not reversing:
            a_long = throttle * self.grip_limit(v, grip)  # braking
        else:
            a_long = throttle * p.reverse_accel

        # Friction circle: scale both demands back together if over the limit.
        limit = self.grip_limit(v, grip)
        if reversing:
            if abs(a_lat) > limit:
                omega *= limit / abs(a_lat)
        else:
            # A saturated tyre can't be asked for more than it gives: cap the
            # lateral demand at the limit first, so a car at full lock can still
            # share its grip with the brakes.
            if abs(a_lat) > limit:
                omega *= limit / abs(a_lat)
                a_lat = math.copysign(limit, a_lat)
            demand = math.hypot(a_lat, a_long)
            if demand > limit:
                k = limit / demand
                omega *= k
                a_long *= k

        new_speed = v + a_long * dt
        if v > 0 and throttle < 0 and new_speed < 0:
            new_speed = 0.0  # braking stops the car; reversing starts next step

        # Resistances always pull towards zero and never flip the sign.
        resist = self.resistance(new_speed) * dt
        if abs(new_speed) <= resist and throttle == 0:
            new_speed = 0.0
        elif new_speed > 0:
            new_speed = max(0.0, new_speed - resist)
        elif new_speed < 0:
            new_speed = min(0.0, new_speed + resist)
        new_speed = max(-p.max_reverse_speed, new_speed)

        s.speed = new_speed
        s.a_long = (new_speed - v) / dt
        s.a_lat = new_speed * omega if v != 0.0 else 0.0
        if v != 0.0:
            s.yaw = _wrap_angle(s.yaw + omega * dt)
        s.x += s.speed * math.sin(s.yaw) * dt
        s.z += s.speed * math.cos(s.yaw) * dt
