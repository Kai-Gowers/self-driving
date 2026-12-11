import math
import sys

import numpy as np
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


def _off_track_at_speed(w, kmh, offset=30.0):
    s = w.car.state
    rx, rz = w.track.right_normals[0]
    s.x, s.z = s.x + offset * rx, s.z + offset * rz
    s.speed = kmh / 3.6


def test_grass_slows_a_fast_car_but_not_dead():
    w = World()
    _off_track_at_speed(w, 300)
    for _ in range(60):
        info = w.step(0.0, 0.0)
    assert not info.on_road and 200 < info.speed * 3.6 < 295


def test_grass_slows_more_than_track():
    on, off = World(), World()
    on.car.state.speed = 300 / 3.6
    _off_track_at_speed(off, 300)
    for _ in range(60):
        a, b = on.step(0.0, 0.0), off.step(0.0, 0.0)
    assert a.on_road and not b.on_road
    assert a.speed * 3.6 > b.speed * 3.6 + 5


def test_grass_halves_cornering_grip():
    w = World()
    _off_track_at_speed(w, 150)
    w.step(0.0, 0.0)  # now known to be on grass
    for _ in range(30):
        v0 = w.car.state.speed
        info = w.step(0.0, 1.0)
        assert abs(w.car.state.a_lat) <= 0.5 * w.car.grip_limit(v0) + 1e-6
    assert not info.on_road


def test_reports_g_forces():
    w = World()
    for _ in range(30):
        info = w.step(1.0, 0.0)
    assert info.longitudinal_g > 1.0 and info.lateral_g == 0.0


def test_reset_zeros_speed_steer_and_g():
    w = World()
    for _ in range(120):
        w.step(1.0, 1.0)
    info = w.reset()
    assert info.speed == 0.0 and w.car.state.steer == 0.0
    assert info.lateral_g == 0.0 and info.longitudinal_g == 0.0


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


def test_lap_crossing_is_interpolated():
    w = World(Track.test_loop())
    pts = w.track.points
    n = len(pts)
    mids = (pts + np.roll(pts, -1, axis=0)) / 2  # step k+1 teleports to the middle of segment k
    for k in range(n + 2):
        w.car.state.x, w.car.state.z = mids[k % n]
        info = w.step(0.0, 0.0)
        if info.lap == 1:
            break
    assert info.last_lap_time == pytest.approx((n + 0.5) * DT, abs=1e-3)  # untimed: (n+1)*DT


def test_crossing_time_stays_within_the_step():
    w = World(Track.test_loop())
    pts = w.track.points
    n = len(pts)
    times = []
    for i in (n // 3, 2 * n // 3, 5):  # big jumps (< half a lap each); the last crosses the line
        w.car.state.x, w.car.state.z = pts[i]
        info = w.step(0.0, 0.0)
        times.append(w.time)
    assert info.lap == 1
    assert times[1] <= info.last_lap_time <= times[2]
    # reversing back over the line and forward again records nothing new
    for i in (n - 5, 5):
        w.car.state.x, w.car.state.z = pts[i]
        info = w.step(0.0, 0.0)
    assert info.lap == 1 and len(w.lap_times) == 1


def test_can_reverse_out_of_the_grass():
    w = World()
    _off_track_at_speed(w, 0)
    for _ in range(120):
        info = w.step(-1.0, 0.0)
    assert not info.on_road
    assert info.speed < -1.0


def test_wheels_on_road_on_centreline():
    assert World().info().wheels_on_road


def test_wheel_over_edge_while_reference_point_still_on():
    w = World()
    p = w.track.project(*w.track.start_pose()[:2])
    x, z, yaw = w.track.start_pose()
    # Put the car's centre 0.5 m inside the right edge: rear-right tyre (0.95 m) is over.
    nx, nz = w.track.right_normals[0]
    off = p.width_right - 0.5
    w.reset(pose=(x + nx * off, z + nz * off, yaw))
    info = w.info()
    assert info.on_road and not info.wheels_on_road


def test_wheels_just_inside_edge_are_on():
    w = World()
    p = w.track.project(*w.track.start_pose()[:2])
    x, z, yaw = w.track.start_pose()
    nx, nz = w.track.right_normals[0]
    off = p.width_right - 1.0
    w.reset(pose=(x + nx * off, z + nz * off, yaw))
    assert w.info().wheels_on_road


def test_wheel_check_matches_full_projection_in_tightest_corner():
    w = World()
    k = w.track.curvature(11)
    i = int(np.argmax(np.abs(k)))
    x, z = w.track.points[i]
    yaw = w.track.heading_at(w.track.cum_length[i])
    for lat in np.linspace(-w.track.width_left[i] + 1.0, w.track.width_right[i] - 1.0, 9):
        nx, nz = w.track.right_normals[i]
        w.reset(pose=(x + nx * lat, z + nz * lat, yaw))
        exact = all(w.track.is_on_road(px, pz) for px, pz in w.car.wheel_points())
        assert w.info().wheels_on_road == exact


def _start_at(w, s, speed):
    i = int(s) % len(w.track.points)
    x, z = w.track.points[i]
    return w.reset(pose=(x, z, w.track.heading_at(s)), speed=speed)


def test_reset_with_speed():
    w = World()
    info = _start_at(w, 1000.0, 40.0)
    assert info.speed == 40.0 and info.lap == 0


def test_random_start_counts_lap_at_the_line():
    w = World()
    _start_at(w, w.track.length - 30.0, 30.0)   # 30 m before the line
    for _ in range(90):                          # 1.5 s at ~30 m/s: crosses it
        info = w.step(0.2, 0.0)
    assert info.lap == 1
    assert info.best_lap_time is None            # partial first lap isn't flying


def test_reversing_over_line_after_random_start_adds_no_lap():
    w = World()
    _start_at(w, 2.0, 0.0)                       # 2 m past the line
    for _ in range(240):
        info = w.step(-1.0, 0.0)                 # reverse back over it
    assert info.lap == 0


def test_random_start_then_first_full_lap_is_timed_line_to_line():
    from tests.helpers import centreline_follower
    w = World()
    _start_at(w, w.track.length - 200.0, 15.0)
    info, crossings = w.info(), []
    for k in range(40000):
        throttle, steer = centreline_follower(info)
        before = info.lap
        info = w.step(throttle, steer)
        if info.lap > before:
            crossings.append((k, info))
            if len(crossings) == 2:
                break
    assert len(crossings) == 2
    (k1, first), (k2, second) = crossings
    assert first.best_lap_time is None            # partial lap: not a flying lap
    assert first.last_lap_time < 60.0             # ~200 m, nowhere near a full lap
    assert second.last_lap_time > 100.0           # the next lap is a full one
    assert second.last_lap_time == pytest.approx((k2 - k1) / 60.0, abs=0.05)
    assert second.best_lap_time == second.last_lap_time
