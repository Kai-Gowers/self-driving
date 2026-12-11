import time

import numpy as np
import pytest

from selfdrive.rl.env import DriveEnv
from selfdrive.sim.world import World
from tests.helpers import centreline_follower


def test_check_env():
    from gymnasium.utils.env_checker import check_env

    check_env(DriveEnv())


def test_reward_is_progress_in_metres():
    env = DriveEnv()
    env.reset(seed=0, options={"start": "line"})
    d0 = env.world.info().distance
    _, r, *_ = env.step(np.array([1.0, 0.0], np.float32))
    assert r == pytest.approx(env.world.info().distance - d0)


def test_reverse_gives_negative_reward():
    env = DriveEnv()
    env.reset(seed=0, options={"start": "line"})
    r = 0.0
    for _ in range(30):  # 2 s at 15 Hz
        _, r, *_ = env.step(np.array([-1.0, 0.0], np.float32))
    assert r < 0


def test_terminates_with_penalty_when_a_wheel_leaves():
    env = DriveEnv()
    env.reset(seed=0, options={"start": "line"})
    for _ in range(200):
        _, r, term, trunc, info = env.step(np.array([1.0, 1.0], np.float32))
        if term:
            break
    assert term
    assert r < -40
    assert info["crashed"]
    w = env.world.info()
    assert not w.wheels_on_road
    assert w.on_road


def test_random_starts_have_all_wheels_on():
    env = DriveEnv()
    for seed in range(200):
        env.reset(seed=seed)
        assert env.world.info().wheels_on_road


def test_truncates_at_time_limit_not_terminates():
    env = DriveEnv(max_time=2.0)
    env.reset(seed=0, options={"start": "line"})
    for _ in range(40):
        *_, term, trunc, _ = env.step(np.array([0.0, 0.0], np.float32))
        if term or trunc:
            break
    assert trunc and not term


def test_env_throughput():
    env = DriveEnv()
    env.reset(seed=0, options={"start": "line"})
    n = 3000
    t0 = time.perf_counter()
    for _ in range(n):
        th, st = centreline_follower(env.world.info())
        _, _, term, trunc, _ = env.step(np.array([th, st], np.float32))
        if term or trunc:
            env.reset(options={"start": "line"})
    env_rate = n / (time.perf_counter() - t0)

    world = World()
    world.reset(speed=10.0)
    m = 20000
    t0 = time.perf_counter()
    for _ in range(m):
        th, st = centreline_follower(world.info())
        world.step(th, st)
    world_rate = m / (time.perf_counter() - t0)
    print(f"env decisions/s: {env_rate:.0f}, World steps/s: {world_rate:.0f}, "
          f"World/4: {world_rate / 4:.0f}")
    assert env_rate >= 0.5 * world_rate / 4
