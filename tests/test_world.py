import math
import sys

import pytest

from selfdrive.sim.world import World

DT = 1 / 60


def test_starts_on_road_on_centreline():
    w = World()
    info = w.info()
    assert info.on_road
    assert info.speed == 0.0
    assert abs(info.lateral) < 0.1
    assert w.track.length == pytest.approx(5887, abs=30)  # Silverstone by default


def test_driving_forward_makes_progress():
    w = World()
    for _ in range(120):
        info = w.step(1.0, 0.0, DT)
    assert info.distance > 5.0
    assert 0 < info.progress < 1
    assert info.lap == 0


def test_grass_slows_the_car():
    w = World()
    s = w.car.state
    rx, rz = w.track.right_normals[0]
    s.x, s.z = s.x + 20 * rx, s.z + 20 * rz  # well off the road
    s.speed = 25.0
    for _ in range(180):
        info = w.step(1.0, 0.0, DT)
    assert not info.on_road
    assert info.speed <= w.grass_max_speed + 0.5


def test_reset_restores_start():
    w = World()
    for _ in range(60):
        w.step(1.0, 0.5, DT)
    w.reset()
    assert w.car.state.speed == 0.0
    assert w.info().distance == 0.0
    assert (w.car.state.x, w.car.state.z, w.car.state.yaw) == w.track.start_pose()


def test_lap_counts_after_full_loop():
    w = World()
    # Teleport along the centerline to simulate a full lap in small steps.
    pts = w.track.points
    for i in list(range(1, len(pts))) + [0, 1]:
        w.car.state.x, w.car.state.z = pts[i]
        info = w.step(0.0, 0.0, DT)
    assert info.lap == 1


def test_sim_does_not_import_ursina():
    assert "ursina" not in sys.modules
