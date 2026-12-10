import numpy as np
import pytest

from selfdrive.render import geometry
from selfdrive.sim.car import Car, CarParams, CarState
from selfdrive.sim.laptime import LapEstimate, estimate_lap
from selfdrive.sim.track import Track


@pytest.fixture(scope="module")
def sil():
    return Track.silverstone()


@pytest.fixture(scope="module")
def est(sil):
    return estimate_lap(sil)


def test_silverstone_centreline_estimate_is_f1_like(est):
    assert isinstance(est, LapEstimate)
    assert 100.0 <= est.time <= 110.0


def test_estimate_respects_corner_and_top_speeds(sil, est):
    car = Car(CarState(0, 0, 0))
    k = np.abs(sil.curvature(21))
    v = est.speeds
    assert v.shape == sil.points.shape[:1]
    assert v.max() * 3.6 <= 350 and v.min() * 3.6 > 50
    assert np.all(v**2 * k <= np.array([car.grip_limit(x) for x in v]) + 1e-6)


def test_more_grip_is_faster(sil, est):
    assert estimate_lap(sil, CarParams(mu=2.2)).time < est.time


def test_test_loop_estimate_runs():
    t = estimate_lap(Track.test_loop()).time
    assert np.isfinite(t) and 0 < t < 60


def test_geometry_curvature_unchanged(sil):
    assert np.array_equal(geometry.curvature(sil), sil.curvature(geometry.CURVATURE_SMOOTHING))
