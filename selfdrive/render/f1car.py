"""Generic open-wheel F1-style car at true scale (2026 regulations).

Not any real team's car or livery. Origin is the rear axle on the ground,
+z forward, +y up, matching the bicycle model. Overall ~5.5 m long, 1.9 m wide.
"""

from __future__ import annotations

import math

from ursina import Cylinder, Entity, Vec3, color

BODY = color.rgb32(90, 40, 160)  # violet
ACCENT = color.rgb32(240, 240, 245)  # white
CARBON = color.rgb32(25, 25, 28)
TIRE = color.rgb32(20, 20, 20)
HUB = color.rgb32(170, 170, 175)
HELMET = color.rgb32(250, 205, 30)


class F1CarModel(Entity):
    WHEEL_RADIUS = 0.36
    FRONT_WHEEL_WIDTH = 0.30
    REAR_WHEEL_WIDTH = 0.40
    WHEEL_X = 0.75  # wheel centre from the car's centreline (rear outer edge 0.95 m)
    REAR_OVERHANG = 0.65  # m behind the rear axle
    NOSE = 1.45  # m ahead of the front axle

    def __init__(self, wheelbase: float):
        super().__init__()
        L = wheelbase
        self.length = L + self.NOSE + self.REAR_OVERHANG

        def box(scale, pos, col, rot=(0, 0, 0)):
            return Entity(parent=self, model="cube", scale=scale, position=pos, color=col,
                          rotation=rot)

        # Floor and plank.
        box((1.4, 0.05, L + 0.4), (0, 0.07, L / 2 - 0.1), CARBON)
        # Monocoque (survival cell), cockpit rim and engine cover.
        box((0.80, 0.45, 1.9), (0, 0.36, L * 0.58), BODY)
        box((0.46, 0.04, 0.75), (0, 0.59, L * 0.55), CARBON)  # cockpit opening
        box((0.62, 0.50, 1.5), (0, 0.42, 0.75), BODY)  # engine cover
        box((0.30, 0.34, 0.50), (0, 0.80, L * 0.40), BODY)  # airbox above the driver
        box((0.04, 0.22, 1.2), (0, 0.78, 0.55), ACCENT)  # engine-cover fin stripe
        # Nose: tapering steps down to the front wing.
        steps = 4
        for i in range(steps):
            t = i / (steps - 1)
            box((0.42 - 0.14 * t, 0.30 - 0.12 * t, 0.42),
                (0, 0.36 - 0.14 * t, L * 0.58 + 0.95 + 0.38 * i + 0.2), BODY)
        box((0.20, 0.05, 1.3), (0, 0.48, L + 0.15), ACCENT)  # nose stripe
        # Sidepods with white tops.
        for side in (-1, 1):
            box((0.42, 0.34, 1.35), (side * 0.58, 0.30, L * 0.42), BODY)
            box((0.42, 0.03, 1.35), (side * 0.58, 0.48, L * 0.42), ACCENT)
        # Driver: helmet and halo.
        Entity(parent=self, model="sphere", scale=0.27, position=(0, 0.74, L * 0.50), color=HELMET)
        for side in (-1, 1):
            box((0.05, 0.05, 0.75), (side * 0.24, 0.82, L * 0.52), CARBON, rot=(-6, 0, 0))
        box((0.53, 0.05, 0.05), (0, 0.80, L * 0.52 - 0.36), CARBON)  # halo rear
        box((0.06, 0.26, 0.05), (0, 0.70, L * 0.52 + 0.42), CARBON)  # halo centre pillar
        # Front wing: two elements and endplates, full 1.9 m width.
        nose_tip = L + self.NOSE
        box((1.90, 0.04, 0.45), (0, 0.11, nose_tip - 0.30), CARBON)
        box((1.70, 0.04, 0.22), (0, 0.20, nose_tip - 0.42), ACCENT, rot=(-12, 0, 0))
        for side in (-1, 1):
            box((0.03, 0.25, 0.55), (side * 0.94, 0.17, nose_tip - 0.32), CARBON)
        # Rear wing on endplates, plus its pillar and the diffuser.
        rw = -self.REAR_OVERHANG + 0.2
        box((0.95, 0.05, 0.32), (0, 0.95, rw), CARBON, rot=(-8, 0, 0))
        box((0.95, 0.04, 0.18), (0, 1.06, rw + 0.12), BODY, rot=(-20, 0, 0))
        for side in (-1, 1):
            box((0.03, 0.62, 0.62), (side * 0.48, 0.74, rw), CARBON)
        box((0.08, 0.55, 0.10), (0, 0.66, rw + 0.08), CARBON)
        box((1.0, 0.22, 0.4), (0, 0.15, -0.35), CARBON)

        # Wheels: pivot (steering, about y) -> spinner (rolling, about x) -> tire + hub.
        # Each wheel needs its own Mesh: a mesh instance can only be attached once.
        self.front_pivots, self.spinners = [], []
        r = self.WHEEL_RADIUS
        for side in (-1, 1):
            for z, w in ((0.0, self.REAR_WHEEL_WIDTH), (L, self.FRONT_WHEEL_WIDTH)):
                pivot = Entity(parent=self, position=(side * self.WHEEL_X, r, z))
                spinner = Entity(parent=pivot)
                # Cylinders are built upright (axis +y) and rolled 90° onto the axle:
                # Ursina's ``direction`` argument tilts the axis instead.
                Entity(parent=spinner, model=Cylinder(18, radius=r, height=w, start=-w / 2),
                       rotation_z=90, color=TIRE, double_sided=True)
                Entity(parent=spinner, model=Cylinder(12, radius=r * 0.6, height=w + 0.02,
                                                      start=-(w + 0.02) / 2),
                       rotation_z=90, color=HUB, double_sided=True)
                Entity(parent=spinner, model="cube", scale=(w + 0.04, 0.06, r * 1.15), color=BODY)
                self.spinners.append(spinner)
                if z > 0:
                    self.front_pivots.append(pivot)

    def sync(self, state, dt: float = 0.0) -> None:
        self.position = Vec3(state.x, 0, state.z)
        self.rotation_y = math.degrees(state.yaw)
        for p in self.front_pivots:
            p.rotation_y = math.degrees(state.steer)
        spin = math.degrees(state.speed * dt / self.WHEEL_RADIUS)
        for s in self.spinners:
            s.rotation_x = (s.rotation_x + spin) % 360
