import math

import numpy as np
import pytest

from selfdrive.sim.track import Track


@pytest.fixture(scope="module")
def track():
    return Track.default()


def test_centerline_is_closed_and_smooth(track):
    pts = track.points
    # consecutive samples (including the wrap-around) are close together
    steps = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    assert steps.max() < 3 * steps.mean()
    assert track.length > 100


def test_centerline_points_project_to_zero_offset(track):
    for i in range(0, len(track.points), 37):
        x, z = track.points[i]
        p = track.project(x, z)
        assert abs(p.lateral) < 1e-6
        assert p.s == pytest.approx(track.cum_length[i], abs=1e-6)


def test_lateral_offset_sign_and_on_road(track):
    i = 50
    x, z = track.points[i]
    rx, rz = track.right_normals[i]
    right = track.project(x + 3 * rx, z + 3 * rz)
    left = track.project(x - 3 * rx, z - 3 * rz)
    assert right.lateral == pytest.approx(3, abs=0.2)
    assert left.lateral == pytest.approx(-3, abs=0.2)
    assert track.is_on_road(x + 3 * rx, z + 3 * rz)
    far = track.width  # a full road width from the centerline is off the road
    assert not track.is_on_road(x + far * rx, z + far * rz)


def test_heading_matches_tangent(track):
    x0, z0 = track.points[10]
    x1, z1 = track.points[11]
    expected = math.atan2(x1 - x0, z1 - z0)
    assert track.project(x0, z0).heading == pytest.approx(expected, abs=0.05)


def test_start_pose_is_in_right_lane(track):
    x, z, yaw = track.start_pose()
    p = track.project(x, z)
    assert p.lateral == pytest.approx(track.lane_width / 2, abs=0.1)
    assert yaw == pytest.approx(p.heading, abs=0.05)
