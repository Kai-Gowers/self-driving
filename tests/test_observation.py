import numpy as np

from selfdrive.rl.observation import LOOKAHEAD_M, OBS_SIZE, Observer
from selfdrive.sim.world import World
from tests.helpers import centreline_follower


def test_shape_and_dtype():
    w = World()
    obs = Observer(w.track)(w)
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32
    assert OBS_SIZE == 51


def test_values_stay_roughly_in_unit_range_over_a_lap():
    w = World()
    observe = Observer(w.track)
    info = w.info()
    for _ in range(400 * 60):
        info = w.step(*centreline_follower(info))
        obs = observe(w)
        assert np.all(np.abs(obs) <= 3.0), obs
        if info.lap >= 1:
            break
    assert info.lap >= 1


def test_lookahead_sees_a_bend_before_the_car_reaches_it():
    w = World()
    k = w.track.curvature(11)
    i = int(np.argmax(np.abs(k)))
    start = (i - 100) % len(k)
    x, z = w.track.points[start]
    w.reset(pose=(x, z, w.track.heading_at(w.track.cum_length[start])), speed=20.0)
    obs = Observer(w.track)(w)
    c = obs[6::3]  # curvature entries
    assert abs(c[LOOKAHEAD_M.index(100)]) > abs(c[LOOKAHEAD_M.index(5)])


def test_margins_go_negative_when_a_wheel_is_over():
    w = World()
    x, z, yaw = w.track.start_pose()
    p = w.track.project(x, z)
    nx, nz = w.track.right_normals[0]
    off = p.width_right - 0.5  # rear-right tyre (0.95 m) is over the right edge
    w.reset(pose=(x + nx * off, z + nz * off, yaw))
    obs = Observer(w.track)(w)
    assert obs[5] < 0 < obs[4]
    assert abs(obs[5] * 10 - (0.5 - 0.95)) < 0.05
