import numpy as np
import pytest

from selfdrive.sim.trackdata import load_csv, prepare_centerline, silverstone_resource


def max_distance_to_polyline(points: np.ndarray, poly: np.ndarray) -> float:
    """Largest distance from any of ``points`` to the closed polyline ``poly``."""
    a = poly
    v = np.roll(poly, -1, axis=0) - a
    worst = 0.0
    for chunk in np.array_split(points, max(1, len(points) // 100)):
        rel = chunk[:, None, :] - a[None]
        t = np.clip((rel * v).sum(-1) / (v * v).sum(-1), 0.0, 1.0)
        d = np.linalg.norm(rel - v * t[..., None], axis=-1).min(axis=1)
        worst = max(worst, float(d.max()))
    return worst


@pytest.fixture(scope="module")
def raw():
    return load_csv(silverstone_resource())


@pytest.fixture(scope="module")
def prepared(raw):
    return prepare_centerline(*raw)


def test_raw_silverstone_loads(raw):
    pts, wl, wr = raw
    assert pts.shape == (1178, 2) and wl.shape == wr.shape == (1178,)
    assert (wl > 0).all() and (wr > 0).all()
    assert 11.0 < (wl + wr).min() and (wl + wr).max() < 18.0


def test_csv_columns_are_right_then_left(raw):
    # First data row: 3.439354,-0.495322,6.556,6.536 (right, then left)
    _, wl, wr = raw
    assert wr[0] == pytest.approx(6.556) and wl[0] == pytest.approx(6.536)


def test_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pts, _, _ = load_csv(silverstone_resource())
    assert len(pts) == 1178


def test_prepared_centerline_is_even_closed_and_right_length(prepared):
    pts, wl, wr = prepared
    steps = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    assert steps.min() > 0.9 and steps.max() < 1.1  # ~1 m, including wrap-around
    assert steps.sum() == pytest.approx(5887, abs=30)
    assert len(wl) == len(wr) == len(pts) and (wl > 0).all() and (wr > 0).all()


def test_smoothing_stays_on_the_data(raw, prepared):
    assert max_distance_to_polyline(prepared[0], raw[0]) <= 0.5


def test_smoothing_removes_kinks(prepared):
    pts = prepared[0]
    v = np.roll(pts, -1, axis=0) - pts
    h = np.unwrap(np.arctan2(v[:, 0], v[:, 1]))
    assert np.abs(np.diff(h)).max() < 0.1  # raw data: 0.254 rad


def test_point_zero_stays_at_start(raw, prepared):
    assert np.linalg.norm(prepared[0][0] - raw[0][0]) < 0.5


def test_points_run_clockwise(prepared):
    x, z = prepared[0][:, 0], prepared[0][:, 1]
    assert (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() < 0  # negative signed area


def test_no_smoothing_keeps_points_on_the_data(raw):
    pts, _, _ = prepare_centerline(*raw, sigma=0)
    assert max_distance_to_polyline(pts, raw[0]) < 0.05
