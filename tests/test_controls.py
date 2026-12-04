from selfdrive.render.controls import read_controls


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
