import pytest

from selfdrive.render.controls import read_controls, steer_assist


def test_no_keys_is_neutral():
    assert read_controls({}) == (0.0, 0.0)


def test_arrow_keys():
    assert read_controls({"up arrow": 1}) == (1.0, 0.0)
    assert read_controls({"down arrow": 1}) == (-1.0, 0.0)
    assert read_controls({"left arrow": 1}) == (0.0, -1.0)
    assert read_controls({"right arrow": 1, "up arrow": 1}) == (1.0, 1.0)


def test_wasd_and_opposites_cancel():
    assert read_controls({"w": 1, "d": 1}) == (1.0, 1.0)
    assert read_controls({"left arrow": 1, "right arrow": 1}) == (0.0, 0.0)


def test_steer_assist_full_at_low_speed():
    assert steer_assist(1.0, 40 / 3.6) == 1.0
    assert steer_assist(-1.0, 50 / 3.6) == -1.0


def test_steer_assist_tapers():
    assert steer_assist(1.0, 300 / 3.6) == pytest.approx(0.25)
    assert 0.25 < -steer_assist(-1.0, 175 / 3.6) < 1.0
    assert steer_assist(1.0, 175 / 3.6) == pytest.approx(0.625)  # halfway: linear taper


def test_steer_assist_floor_above_300():
    assert steer_assist(1.0, 340 / 3.6) == pytest.approx(0.25)


def test_steer_assist_uses_abs_speed():
    assert steer_assist(1.0, -300 / 3.6) == steer_assist(1.0, 300 / 3.6)


def test_steer_assist_neutral_stays_neutral():
    assert steer_assist(0.0, 200 / 3.6) == 0.0
