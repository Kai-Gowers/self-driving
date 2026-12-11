"""Ursina front-end: draws the World; a human drives it, or a trained policy flies a hotlap.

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

from ..rl.driver import AgentDriver
from ..rl.hotlap import drive_out_lap
from ..sim.world import DT, World
from .controls import read_controls, steer_assist
from .f1car import F1CarModel
from .geometry import (
    CHASE, KERB_MIN_CURVATURE, ONBOARD, TOP_DOWN, bounds, camera_smoothing, edges, format_lap,
    kerb_runs, onboard_camera,
)

ROAD_Y = 0.02
MARK_Y = 0.04
KERB_WIDTH = 1.2  # m, outside the track edge
GROUND_MARGIN = 300  # m of grass around the circuit
TREE_CLEARANCE = 8  # m from the track edge
TOP_DOWN_HEIGHT = 120  # m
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


def _strip(left, right, y, quads, col) -> Entity:
    return Entity(model=_strip_mesh(left, right, y, quads), color=col, double_sided=True)


def _chequer(track, i: int, y: float, cell: float = 1.0) -> None:
    """A row of black/white squares across the track at point ``i``."""
    k = 0
    lat = -track.width_left[i]
    while lat < track.width_right[i] - 1e-6:
        nxt = min(lat + cell, track.width_right[i])
        a, b = _offset(track, lat), _offset(track, nxt)
        col = color.rgb32(20, 20, 20) if k % 2 else color.rgb32(240, 240, 240)
        _strip(a, b, y, [i], col)
        lat, k = nxt, k + 1


def build_track(track) -> None:
    n = len(track.points)
    every = range(n)
    x0, x1, z0, z1 = bounds(track, GROUND_MARGIN)
    Entity(model="plane", position=((x0 + x1) / 2, 0, (z0 + z1) / 2), scale=(x1 - x0, 1, z1 - z0),
           color=color.rgb32(88, 140, 70))

    left, right = edges(track)
    _strip(left, right, ROAD_Y, every, color.rgb32(55, 55, 60))

    white = color.rgb32(235, 235, 235)
    wl, wr = track.width_left, track.width_right
    for inner, outer in ((-wl + 0.15, -wl + 0.4), (wr - 0.4, wr - 0.15)):  # edge lines
        _strip(_offset(track, inner), _offset(track, outer), MARK_Y, every, white)

    red = color.rgb32(200, 30, 30)
    for a, b, side in kerb_runs(track, KERB_MIN_CURVATURE):
        edge = wr if side > 0 else -wl
        inner, outer = _offset(track, edge), _offset(track, edge + side * KERB_WIDTH)
        quads = range(a, b)
        _strip(inner, outer, ROAD_Y, [i for i in quads if (i // 3) % 2 == 0], red)
        _strip(inner, outer, ROAD_Y, [i for i in quads if (i // 3) % 2 == 1], white)

    _strip(left, right, MARK_Y + 0.01, [0], white)  # start/finish line
    _chequer(track, 2, MARK_Y + 0.01)


def build_scenery(track, count: int = 400, seed: int = 7) -> None:
    rng = random.Random(seed)
    lo_x, hi_x, lo_z, hi_z = bounds(track, 120)
    placed = 0
    while placed < count:
        x, z = rng.uniform(lo_x, hi_x), rng.uniform(lo_z, hi_z)
        p = track.project(x, z)
        if -p.width_left - TREE_CLEARANCE < p.lateral < p.width_right + TREE_CLEARANCE:
            continue
        h = rng.uniform(4, 9)
        tree = Entity(position=(x, 0, z))
        Entity(parent=tree, model=Cylinder(6, radius=0.3, height=h * 0.4), color=color.rgb32(100, 70, 40))
        Entity(parent=tree, model=Cone(8, radius=h * 0.3, height=h * 0.75), y=h * 0.3,
               color=color.rgb32(40, rng.randint(100, 140), 50))
        placed += 1


class Game(Entity):
    def __init__(self, world: World, policy=None):
        super().__init__()
        self.world = world
        self.policy = policy
        self.driver = None
        self.phase = "manual"  # agent mode: "driving" | "outlap_failed" | "crashed" | "finished"
        self.car_model = F1CarModel(world.car.params.wheelbase)
        self.accumulator = 0.0
        self.info = world.info()
        self.camera_mode = ONBOARD if policy else CHASE
        self.hud = Text(position=window.top_left + Vec3(0.02, -0.02, 0), origin=(-0.5, 0.5), scale=1.1)
        keys = "R restart   C camera   Esc quit" if policy else "Arrows/WASD drive   R reset   C camera   Esc quit"
        Text(keys,
             position=window.bottom_left + Vec3(0.02, 0.03, 0), origin=(-0.5, -0.5), scale=0.9)
        if policy:
            self._start_hotlap()
        self.car_model.sync(world.car.state)
        self._snap_camera()

    def _start_hotlap(self):
        """Reset and drive the out-lap off-screen, leaving the car on the line at speed."""
        self.world.reset()
        self.driver = AgentDriver(self.world, self.policy)
        self.phase = "driving" if drive_out_lap(self.driver) else "outlap_failed"
        self.info = self.world.info()
        self.accumulator = 0.0

    def _step_agent(self):
        self.info = self.driver.step()
        if self.driver.crashed:
            self.phase = "crashed"
        elif self.info.lap >= 2:
            self.phase = "finished"

    def update(self):
        self.accumulator += min(time.dt, 0.25)
        if self.policy:
            while self.accumulator >= DT and self.phase == "driving":
                self._step_agent()
                self.accumulator -= DT
        else:
            throttle, steer = read_controls(held_keys)
            while self.accumulator >= DT:
                assisted = steer_assist(steer, self.world.car.state.speed)
                self.info = self.world.step(throttle, assisted, DT)
                self.accumulator -= DT
        self.car_model.sync(self.world.car.state, time.dt)
        self._update_camera(camera_smoothing(self.camera_mode, time.dt))
        self._update_hud()

    def input(self, key):
        if key == "r":
            if self.policy:
                self._start_hotlap()
            else:
                self.info = self.world.reset()
            self.car_model.sync(self.world.car.state)
            self._snap_camera()
        elif key == "c":
            self.camera_mode = (self.camera_mode + 1) % 3
            self._snap_camera()
        elif key == "escape":
            application.quit()

    def _camera_target(self):
        s = self.world.car.state
        if self.camera_mode == ONBOARD:
            eye, look = onboard_camera(s.x, s.z, s.yaw)
            return Vec3(*eye), Vec3(*look)
        car = Vec3(s.x, 0, s.z)
        if self.camera_mode == TOP_DOWN:
            return car + Vec3(0, TOP_DOWN_HEIGHT, -0.01), car
        fwd = Vec3(math.sin(s.yaw), 0, math.cos(s.yaw))
        return car - fwd * 8 + Vec3(0, 2.5, 0), car + fwd * 5 + Vec3(0, 0.6, 0)

    def _snap_camera(self):
        self._update_camera(1.0)

    def _update_camera(self, t: float):
        pos, look = self._camera_target()
        camera.position = lerp(camera.position, pos, t)
        d = look - camera.position
        # Set yaw/pitch explicitly (no roll) rather than using look_at.
        camera.rotation = Vec3(math.degrees(math.atan2(-d.y, math.hypot(d.x, d.z))),
                               math.degrees(math.atan2(d.x, d.z)), 0)

    def _banner(self) -> str:
        """Agent-mode status line (with trailing newline); empty in keyboard mode or mid-lap."""
        if self.phase == "outlap_failed":
            return "<red>OUT-LAP FAILED<default>\n"
        if self.phase == "crashed":
            return "<red>OFF TRACK \u2014 hotlap failed<default>\n"
        if self.phase == "finished":
            return f"HOTLAP {format_lap(self.info.last_lap_time)}\n"
        return ""

    def _update_hud(self):
        i = self.info
        status = "ON TRACK" if i.on_road else "<red>OFF TRACK<default>"
        wheels = "wheels on" if i.wheels_on_road else "<red>wheels OFF<default>"
        self.hud.text = (
            f"{self._banner()}"
            f"{status}   {wheels}\n"
            f"speed  {i.speed * 3.6:6.1f} km/h\n"
            f"lap {i.lap + 1:<3d} {format_lap(i.lap_time)}\n"
            f"last    {format_lap(i.last_lap_time)}\n"
            f"best    {format_lap(i.best_lap_time)}\n"
            f"g  lat {i.lateral_g:+.1f}  long {i.longitudinal_g:+.1f}\n"
            f"offset {i.lateral:+6.2f} m"
        )


def setup_scene(world: World, policy=None) -> Game:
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
    x0, x1, z0, z1 = bounds(world.track, 0)
    camera.clip_plane_far = 1.5 * max(x1 - x0, z1 - z0)

    build_track(world.track)
    build_scenery(world.track)
    return Game(world, policy)


def main(agent: str | None = None) -> None:
    """Open the viewer; with ``agent`` (a PPO checkpoint path) watch it fly a hotlap."""
    from panda3d.core import loadPrcFileData

    # Ursina still compiles a few of its own GLSL shaders that macOS rejects;
    # we don't use them, so hide those (expected) compile errors.
    loadPrcFileData("", "notify-level-glgsg fatal")
    policy = None
    if agent:
        from ..rl.hotlap import load_policy

        policy = load_policy(agent)  # fail before opening a window
    app = Ursina(title="Self-driving sim", borderless=False, development_mode=False)
    setup_scene(World(), policy)
    app.run()
