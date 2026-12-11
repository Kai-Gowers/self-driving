import math

import numpy as np
import pytest

from selfdrive.sim.track import Track


@pytest.fixture(scope="module")
def loop():
    return Track.test_loop()


@pytest.fixture(scope="module")
def silverstone():
    return Track.silverstone()


def test_centerline_is_closed_and_smooth(loop):
    pts = loop.points
    # consecutive samples (including the wrap-around) are close together
    steps = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    assert steps.max() < 3 * steps.mean()
    assert loop.length > 100


def test_centerline_points_project_to_zero_offset(loop):
    for i in range(0, len(loop.points), 37):
        x, z = loop.points[i]
        p = loop.project(x, z)
        assert abs(p.lateral) < 1e-6
        assert p.s == pytest.approx(loop.cum_length[i], abs=1e-6)


def test_lateral_offset_sign_and_on_road(loop):
    i = 50
    x, z = loop.points[i]
    rx, rz = loop.right_normals[i]
    right = loop.project(x + 3 * rx, z + 3 * rz)
    left = loop.project(x - 3 * rx, z - 3 * rz)
    assert right.lateral == pytest.approx(3, abs=0.2)
    assert left.lateral == pytest.approx(-3, abs=0.2)
    assert loop.is_on_road(x + 3 * rx, z + 3 * rz)
    far = loop.width_right[50] + 3  # well past the right edge
    assert not loop.is_on_road(x + far * rx, z + far * rz)


def test_heading_matches_tangent(loop):
    x0, z0 = loop.points[10]
    x1, z1 = loop.points[11]
    expected = math.atan2(x1 - x0, z1 - z0)
    assert loop.project(x0, z0).heading == pytest.approx(expected, abs=0.05)


def test_start_pose_is_on_centreline(loop):
    x, z, yaw = loop.start_pose()
    p = loop.project(x, z)
    assert p.lateral == pytest.approx(0, abs=0.05)
    assert yaw == pytest.approx(p.heading, abs=0.05)


def test_test_loop_has_constant_width(loop):
    assert (loop.width_left == 5.0).all() and (loop.width_right == 5.0).all()


def test_default_is_silverstone():
    assert Track.default().length == pytest.approx(5887, abs=30)


def test_silverstone_track(silverstone):
    assert silverstone.length == pytest.approx(5887, abs=30)
    assert silverstone.width_left.shape == silverstone.points.shape[:1]
    assert silverstone.width_right.shape == silverstone.points.shape[:1]


def test_projection_reports_index_and_local_widths(silverstone):
    i = 1000
    x, z = silverstone.points[i]
    p = silverstone.project(x, z)
    assert p.index in (i - 1, i)
    assert p.width_left == pytest.approx(silverstone.width_left[i], abs=0.05)
    assert p.width_right == pytest.approx(silverstone.width_right[i], abs=0.05)


def test_on_road_uses_local_widths(silverstone):
    i = 1000
    x, z = silverstone.points[i]
    rx, rz = silverstone.right_normals[i]
    wr, wl = silverstone.width_right[i], silverstone.width_left[i]
    assert silverstone.is_on_road(x + (wr - 0.3) * rx, z + (wr - 0.3) * rz)
    assert not silverstone.is_on_road(x + (wr + 0.3) * rx, z + (wr + 0.3) * rz)
    assert silverstone.is_on_road(x - (wl - 0.3) * rx, z - (wl - 0.3) * rz)
    assert not silverstone.is_on_road(x - (wl + 0.3) * rx, z - (wl + 0.3) * rz)


def test_heading_at_matches_projection_and_wraps(silverstone):
    for s in (0.0, 1234.5, 4000.0):
        x, z = silverstone.points[int(s)]
        assert silverstone.heading_at(s) == pytest.approx(silverstone.project(x, z).heading, abs=0.05)
    assert silverstone.heading_at(silverstone.length + 10) == pytest.approx(
        silverstone.heading_at(10), abs=1e-9)


def test_far_off_track_falls_back_to_full_search(silverstone):
    i = 1000
    x, z = silverstone.points[i]
    rx, rz = silverstone.right_normals[i]
    px, pz = x + 60 * rx, z + 60 * rz
    assert silverstone.project(px, pz, hint=i) == silverstone.project(px, pz)


def test_stale_hint_still_finds_the_right_place(silverstone):
    x, z = silverstone.points[3000]
    assert silverstone.project(x, z, hint=200).index == silverstone.project(x, z).index


def test_hint_near_the_wrap_around(silverstone):
    n = len(silverstone.points)
    x, z = silverstone.points[3]
    assert silverstone.project(x, z, hint=n - 5) == silverstone.project(x, z)


def test_full_search_matches_brute_force_everywhere(silverstone):
    rng = np.random.default_rng(0)
    lo, hi = silverstone.points.min(axis=0) - 100, silverstone.points.max(axis=0) + 100
    seg = np.roll(silverstone.points, -1, axis=0) - silverstone.points
    for x, z in rng.uniform(lo, hi, size=(300, 2)):
        rel = np.array([x, z]) - silverstone.points
        t = np.clip((rel * seg).sum(1) / (seg * seg).sum(1), 0, 1)
        d = np.linalg.norm(rel - seg * t[:, None], axis=1)
        p = silverstone.project(x, z)
        assert d[p.index] - d.min() < 1e-9  # the chosen segment is (one of) the nearest


def test_track_curvature_sign_and_size(silverstone):
    k = silverstone.curvature()
    assert k.shape == silverstone.points.shape[:1]
    assert k[1050] < 0  # The Loop: left-hander
    assert k[890] > 0  # Village: right-hander
    assert np.abs(k[4300:4900]).max() < 1 / 300  # Hangar Straight


@pytest.mark.parametrize("smoothing", [1, 2, 11, 20, 21])
def test_curvature_any_window_size(silverstone, smoothing):
    k = silverstone.curvature(smoothing)
    assert k.shape == silverstone.points.shape[:1]
    assert np.isfinite(k).all()


def test_project_near_agrees_with_full_projection_near_hint():
    t = Track.silverstone()
    for i in range(0, len(t.points), 97):
        x, z = t.points[i] + t.right_normals[i] * 2.0
        assert t.project_near(x, z, i).s == pytest.approx(t.project(x, z).s, abs=1e-6)
