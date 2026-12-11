import math
import subprocess
import sys

import numpy as np
import pytest

from selfdrive.render.geometry import KERB_MIN_CURVATURE, bounds, edges, format_lap, kerb_runs, onboard_camera, camera_smoothing, CHASE, TOP_DOWN, ONBOARD
from selfdrive.sim.track import Track


@pytest.fixture(scope="module")
def sil():
    return Track.silverstone()


def covered(runs, side=None):
    return {i for a, b, s in runs if side in (None, s) for i in range(a, b + 1)}


def test_edges_are_the_local_widths_apart(sil):
    left, right = edges(sil)
    for i in (0, 1000, 3000, 5000):
        assert np.linalg.norm(right[i] - left[i]) == pytest.approx(
            sil.width_left[i] + sil.width_right[i], abs=1e-6)
        assert sil.project(*right[i]).lateral == pytest.approx(sil.width_right[i], abs=0.2)


def test_edges_extra_pushes_outward(sil):
    left, right = edges(sil, extra=1.0)
    i = 2000
    assert np.linalg.norm(right[i] - left[i]) == pytest.approx(
        sil.width_left[i] + sil.width_right[i] + 2.0, abs=1e-6)


def test_kerbs_on_corners_not_straights(sil):
    c = covered(kerb_runs(sil, KERB_MIN_CURVATURE))
    assert not c & set(range(4300, 4900))  # Hangar Straight
    assert not c & set(range(1300, 1800))  # Wellington Straight
    assert c & set(range(950, 1050))  # The Loop
    assert c & set(range(5450, 5550))  # Vale


def test_kerb_on_outside_of_bend(sil):
    runs = kerb_runs(sil, KERB_MIN_CURVATURE)
    # The Loop (~1050) is a left-hander: kerb on the right edge. Village (~890) is a right-hander.
    assert 1050 in covered(runs, side=+1) and 1050 not in covered(runs, side=-1)
    assert 890 in covered(runs, side=-1) and 890 not in covered(runs, side=+1)


def test_kerb_runs_are_ordered_and_in_range(sil):
    n = len(sil.points)
    for a, b, side in kerb_runs(sil, KERB_MIN_CURVATURE):
        assert 0 <= a <= b < n and side in (-1, 1)


def test_bounds_contain_track(sil):
    x0, x1, z0, z1 = bounds(sil, margin=50)
    for e in edges(sil):
        assert (e[:, 0] >= x0 + 50 - 1e-9).all() and (e[:, 0] <= x1 - 50 + 1e-9).all()
        assert (e[:, 1] >= z0 + 50 - 1e-9).all() and (e[:, 1] <= z1 - 50 + 1e-9).all()


def test_format_lap():
    assert format_lap(87.097) == "1:27.097"
    assert format_lap(None) == "-:--.---"
    assert format_lap(59.9996) == "1:00.000"
    assert format_lap(5.5) == "0:05.500"
    assert format_lap(215.25) == "3:35.250"


def test_geometry_does_not_import_ursina():
    code = "import sys, selfdrive.render.geometry; print('ursina' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_onboard_camera_sits_in_cockpit_and_looks_ahead():
    pos, look = onboard_camera(0.0, 0.0, 0.0)
    assert pos == pytest.approx((0.0, 0.95, 1.55))
    assert look == pytest.approx((0.0, 0.6, 31.55))
    pos, _ = onboard_camera(0.0, 0.0, math.pi / 2)  # facing +x
    assert pos[0] == pytest.approx(1.55) and pos[2] == pytest.approx(0.0, abs=1e-9)


def test_only_the_chase_camera_is_eased():
    assert camera_smoothing(CHASE, 1 / 60) == pytest.approx(5 / 60)
    assert camera_smoothing(ONBOARD, 1 / 60) == 1.0
    assert camera_smoothing(TOP_DOWN, 1 / 60) == 1.0
