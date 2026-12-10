"""Ursina front-end: draws the World and lets a human drive with the keyboard.

The renderer only *reads* sim state; all physics happens in ``selfdrive.sim``.
"""

from __future__ import annotations

import math
import random

import numpy as np
from ursina import (
    AmbientLight, Cone, Cylinder, DirectionalLight, Entity, Mesh, Text, Ursina,
    Vec3, application, camera, color, held_keys, lerp, scene, time, window,
)

from ..sim.world import DT, World
from .controls import read_controls

ROAD_Y = 0.02
MARK_Y = 0.04
UP = (0.0, 1.0, 0.0)


def _strip_mesh(left: np.ndarray, right: np.ndarray, y: float, quads) -> Mesh:
    """Build a flat mesh of quads; quad k joins points quads[k] and quads[k]+1."""
    n = len(left)
    verts, tris = [], []
    for i in quads:
        j = (i + 1) % n
        base = len(verts)
        verts += [(left[i][0], y, left[i][1]), (right[i][0], y, right[i][1]),
                  (right[j][0], y, right[j][1]), (left[j][0], y, left[j][1])]
        tris += [(base, base + 2, base + 1), (base, base + 3, base + 2)]
    return Mesh(vertices=verts, triangles=tris, normals=[UP] * len(verts))


def _offset(track, d) -> np.ndarray:
    """Points offset sideways by ``d`` metres (scalar or per-point array; + = right)."""
    return track.points + track.right_normals * np.asarray(d, float).reshape(-1, 1)


def build_track(track) -> None:
    n = len(track.points)
    left, right = -track.width_left, track.width_right
    every = range(n)

    Entity(model="plane", scale=(700, 1, 700), color=color.rgb32(88, 140, 70))
    Entity(model=_strip_mesh(_offset(track, left - 0.6), _offset(track, right + 0.6), ROAD_Y * 0.5,
                             every), color=color.rgb32(150, 140, 120), double_sided=True)  # shoulder
    Entity(model=_strip_mesh(_offset(track, left), _offset(track, right), ROAD_Y, every),
           color=color.rgb32(55, 55, 60), double_sided=True)

    white, yellow = color.rgb32(235, 235, 235), color.rgb32(240, 200, 40)
    for edge in (left + 0.35, right - 0.35):  # solid edge lines
        Entity(model=_strip_mesh(_offset(track, edge - 0.12), _offset(track, edge + 0.12), MARK_Y,
                                 every), color=white, double_sided=True)
    dashes = [i for i in every if (i // 3) % 2 == 0]  # 3 m dash, 3 m gap
    Entity(model=_strip_mesh(_offset(track, -0.1), _offset(track, 0.1), MARK_Y, dashes),
           color=yellow, double_sided=True)
    Entity(model=_strip_mesh(_offset(track, left), _offset(track, right), MARK_Y + 0.01, [0]),
           color=white, double_sided=True)  # start/finish line


def build_scenery(track, count: int = 140, seed: int = 7) -> None:
    rng = random.Random(seed)
    xs, zs = track.points[:, 0], track.points[:, 1]
    lo_x, hi_x, lo_z, hi_z = xs.min() - 60, xs.max() + 60, zs.min() - 60, zs.max() + 60
    placed = 0
    while placed < count:
        x, z = rng.uniform(lo_x, hi_x), rng.uniform(lo_z, hi_z)
        p = track.project(x, z)
        if -p.width_left - 4 < p.lateral < p.width_right + 4:
            continue
        h = rng.uniform(3, 6)
        tree = Entity(position=(x, 0, z))
        Entity(parent=tree, model=Cylinder(6, radius=0.25, height=h * 0.4), color=color.rgb32(100, 70, 40))
        Entity(parent=tree, model=Cone(8, radius=h * 0.3, height=h * 0.75), y=h * 0.3,
               color=color.rgb32(40, rng.randint(100, 140), 50))
        placed += 1


class CarModel(Entity):
    """Low-poly hatchback. Its origin is the rear axle, matching the bicycle model.

    Front wheels steer with the sim's wheel angle and all wheels spin with speed.
    """

    WHEEL_RADIUS = 0.34
    WHEEL_WIDTH = 0.24
    TRACK_HALF = 0.86  # lateral distance from centreline to wheel centre
    REAR_OVERHANG = 0.85
    FRONT_OVERHANG = 0.95

    BODY = color.rgb32(30, 100, 200)
    GLASS = color.rgb32(35, 45, 60)
    TRIM = color.rgb32(40, 40, 45)
    TIRE = color.rgb32(22, 22, 22)
    HUB = color.rgb32(185, 185, 190)

    def __init__(self, wheelbase: float):
        super().__init__()
        rear, front = -self.REAR_OVERHANG, wheelbase + self.FRONT_OVERHANG
        length, mid = front - rear, (front + rear) / 2

        def box(scale, pos, col):
            return Entity(parent=self, model="cube", scale=scale, position=pos, color=col)

        # Body, cabin (glass all round) and roof.
        box((1.76, 0.5, length), (0, 0.62, mid), self.BODY)
        box((1.56, 0.5, 2.0), (0, 1.12, mid - 0.25), self.GLASS)
        box((1.6, 0.07, 1.65), (0, 1.40, mid - 0.3), self.BODY)
        # Bumpers, grille, lights, mirrors.
        for z in (rear - 0.03, front + 0.03):
            box((1.8, 0.16, 0.12), (0, 0.42, z), self.TRIM)
        box((0.6, 0.14, 0.03), (0, 0.62, front + 0.01), self.TRIM)
        for x in (-0.58, 0.58):
            box((0.42, 0.14, 0.04), (x, 0.74, front + 0.01), color.rgb32(255, 245, 200))
            box((0.38, 0.12, 0.04), (x, 0.75, rear - 0.01), color.rgb32(230, 20, 20))
        for x in (-0.95, 0.95):
            box((0.16, 0.1, 0.2), (x, 0.98, mid + 0.75), self.BODY)

        # Wheels: pivot (steering, about y) -> spinner (rolling, about x) -> tire + hub.
        # Each wheel needs its own Mesh: a mesh instance can only be attached once.
        self.front_pivots, self.spinners = [], []
        r, w = self.WHEEL_RADIUS, self.WHEEL_WIDTH
        for side in (-1, 1):
            for z in (0.0, wheelbase):
                pivot = Entity(parent=self, position=(side * self.TRACK_HALF, r, z))
                spinner = Entity(parent=pivot)
                Entity(parent=spinner, model=Cylinder(14, radius=r, height=w, start=-w / 2,
                                                      direction=(1, 0, 0)),
                       color=self.TIRE, double_sided=True)
                Entity(parent=spinner, model=Cylinder(10, radius=r * 0.55, height=w + 0.02,
                                                      start=-(w + 0.02) / 2, direction=(1, 0, 0)),
                       color=self.HUB, double_sided=True)
                Entity(parent=spinner, model="cube", scale=(w + 0.04, 0.07, r * 1.1), color=self.TRIM)
                self.spinners.append(spinner)
                if z > 0:
                    self.front_pivots.append(pivot)

    def sync(self, state, dt: float = 0.0) -> None:
        self.position = (state.x, 0, state.z)
        self.rotation_y = math.degrees(state.yaw)
        for p in self.front_pivots:
            p.rotation_y = math.degrees(state.steer)
        spin = math.degrees(state.speed * dt / self.WHEEL_RADIUS)
        for s in self.spinners:
            s.rotation_x = (s.rotation_x + spin) % 360


class Game(Entity):
    def __init__(self, world: World):
        super().__init__()
        self.world = world
        self.car_model = CarModel(world.car.params.wheelbase)
        self.accumulator = 0.0
        self.info = world.info()
        self.top_down = False
        self.hud = Text(position=window.top_left + Vec3(0.02, -0.02, 0), origin=(-0.5, 0.5), scale=1.1)
        Text("Arrows/WASD drive   R reset   C camera   Esc quit",
             position=window.bottom_left + Vec3(0.02, 0.03, 0), origin=(-0.5, -0.5), scale=0.9)
        self.car_model.sync(world.car.state)
        self._snap_camera()

    def update(self):
        throttle, steer = read_controls(held_keys)
        self.accumulator += min(time.dt, 0.25)
        while self.accumulator >= DT:
            self.info = self.world.step(throttle, steer, DT)
            self.accumulator -= DT
        self.car_model.sync(self.world.car.state, time.dt)
        self._update_camera(min(1.0, time.dt * 5))
        self._update_hud()

    def input(self, key):
        if key == "r":
            self.info = self.world.reset()
            self.car_model.sync(self.world.car.state)
            self._snap_camera()
        elif key == "c":
            self.top_down = not self.top_down
            self._snap_camera()
        elif key == "escape":
            application.quit()

    def _camera_target(self):
        s = self.world.car.state
        car = Vec3(s.x, 0, s.z)
        if self.top_down:
            return car + Vec3(0, 70, -0.01), car
        fwd = Vec3(math.sin(s.yaw), 0, math.cos(s.yaw))
        return car - fwd * 11 + Vec3(0, 4.5, 0), car + fwd * 4 + Vec3(0, 1, 0)

    def _snap_camera(self):
        self._update_camera(1.0)

    def _update_camera(self, t: float):
        pos, look = self._camera_target()
        camera.position = lerp(camera.position, pos, t)
        d = look - camera.position
        # Set yaw/pitch explicitly (no roll) rather than using look_at.
        camera.rotation = Vec3(math.degrees(math.atan2(-d.y, math.hypot(d.x, d.z))),
                               math.degrees(math.atan2(d.x, d.z)), 0)

    def _update_hud(self):
        i = self.info
        status = "ON ROAD" if i.on_road else "<red>OFF ROAD<default>"
        self.hud.text = (
            f"{status}\n"
            f"speed   {i.speed * 3.6:6.1f} km/h\n"
            f"offset  {i.lateral:+6.2f} m\n"
            f"heading {math.degrees(i.heading_error):+6.1f} deg\n"
            f"lap {i.lap}  {i.progress * 100:5.1f}%"
        )


def setup_scene(world: World) -> Game:
    """Build lights, track, scenery and the game controller for ``world``."""
    # Ursina's bundled GLSL 1.3/1.4 shaders don't compile on macOS OpenGL, so
    # use Panda3D's fixed-function pipeline, which works everywhere. Ursina's
    # scene fog is meant for its shaders; under fixed-function it paints all
    # geometry black, so remove it.
    Entity.default_shader = None
    scene.clearFog()
    window.color = color.rgb32(150, 190, 230)  # sky
    sun = DirectionalLight(shadows=False)
    sun.look_at(Vec3(1, -1.5, 1))
    AmbientLight(color=color.rgba(0.5, 0.5, 0.55, 1))
    camera.fov = 75
    camera.clip_plane_far = 1500

    build_track(world.track)
    build_scenery(world.track)
    return Game(world)


def main() -> None:
    from panda3d.core import loadPrcFileData

    # Ursina still compiles a few of its own GLSL shaders that macOS rejects;
    # we don't use them, so hide those (expected) compile errors.
    loadPrcFileData("", "notify-level-glgsg fatal")
    app = Ursina(title="Self-driving sim", borderless=False, development_mode=False)
    setup_scene(World())
    app.run()
