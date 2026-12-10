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


def test_windowed_projection_agrees_with_full_search_along_a_drive():
    w = World()  # Silverstone
    hint, info = None, w.info()
    for _ in range(3000):  # steer-to-centre driver
        steer = max(-1.0, min(1.0, -0.3 * info.lateral - 1.5 * info.heading_error))
        info = w.step(0.7 if info.speed < 25 else 0.0, steer)
        s = w.car.state
        a, b = w.track.project(s.x, s.z), w.track.project(s.x, s.z, hint=hint)
        # Same nearest point; at a shared vertex either neighbouring segment is a valid index.
        assert b.s == pytest.approx(a.s, abs=1e-6) and b.lateral == pytest.approx(a.lateral, abs=1e-3)
        hint = b.index
    assert info.distance > 500  # it really drove round corners


def test_reset_after_driving_far_reprojects():
    w = World()
    for _ in range(1200):
        w.step(0.8, 0.0)  # drives off and across grass
    info = w.reset()
    assert min(info.s, w.track.length - info.s) < 1.0
    assert info.distance == 0.0 and info.on_road
    # the first step after reset continues from the start, not from where the car was
    info = w.step(0.5, 0.0)
    assert abs(info.distance) < 1.0


# --- lap timing (on the small test loop, so laps are quick) ---

from selfdrive.sim.track import Track  # noqa: E402


def drive_until(w: World, laps: int):
    """Steer-to-centre driver at ~12 m/s until ``laps`` laps are complete."""
    info = w.info()
    for _ in range(20000):
        throttle = 0.5 if info.speed < 12 else 0.0
        steer = max(-1.0, min(1.0, -0.3 * info.lateral - 1.5 * info.heading_error))
        info = w.step(throttle, steer)
        if info.lap == laps:
            return info
    raise AssertionError(f"did not complete {laps} laps")


def test_lap_time_counts_up():
    w = World(Track.test_loop())
    for _ in range(60):
        info = w.step(0.5, 0.0)
    assert info.lap_time == pytest.approx(1.0, abs=1e-9)


def test_first_lap_is_timed_but_not_best():
    w = World(Track.test_loop())
    info = drive_until(w, laps=1)
    assert info.lap == 1 and info.last_lap_time > 10 and info.best_lap_time is None


def test_flying_lap_sets_best_and_lap_time_restarts():
    w = World(Track.test_loop())
    standing = drive_until(w, laps=1).last_lap_time
    info = drive_until(w, laps=2)
    assert info.best_lap_time == info.last_lap_time
    assert info.best_lap_time < standing  # flying lap beats the standing start
    assert info.lap_time < 0.1  # just crossed the line


def test_best_keeps_the_fastest_flying_lap():
    w = World(Track.test_loop())
    drive_until(w, laps=3)
    laps = w.lap_times
    assert len(laps) == 3 and w.info().best_lap_time == min(laps[1:])


def test_reset_keeps_best_clears_current_and_last():
    w = World(Track.test_loop())
    drive_until(w, laps=2)
    best = w.info().best_lap_time
    for _ in range(300):
        w.step(0.5, 0.0)
    info = w.reset()
    assert info.best_lap_time == best
    assert info.last_lap_time is None and info.lap_time == 0.0 and info.lap == 0


def test_new_world_has_no_best():
    info = World(Track.test_loop()).info()
    assert info.best_lap_time is None and info.last_lap_time is None and info.lap_time == 0.0


def test_reversing_over_the_line_does_not_add_a_lap():
    w = World(Track.test_loop())
    pts = w.track.points
    n = len(pts)

    def visit(idxs):  # teleport along the centre line
        for i in idxs:
            w.car.state.x, w.car.state.z = pts[i % n]
            info = w.step(0.0, 0.0)
        return info

    info = visit(range(1, n + 5))  # once round, just past the line
    assert info.lap == 1
    first = info.last_lap_time
    visit(range(n + 5, n - 10, -1))  # back over the line
    info = visit(range(n - 10, n + 10))  # forward over it again
    assert info.lap == 1 and info.last_lap_time == first
