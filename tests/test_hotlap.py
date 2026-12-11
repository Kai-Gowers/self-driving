import numpy as np
import pytest

from selfdrive.rl.driver import AgentDriver
from selfdrive.rl.env import DriveEnv
from selfdrive.rl.hotlap import load_policy, run_hotlap
from selfdrive.sim.world import World
from tests.helpers import obs_follower as follower


def test_driver_matches_env_exactly():
    env = DriveEnv()
    obs, _ = env.reset(options={"start": "line"})
    for _ in range(300):
        obs, *_ = env.step(follower(obs))
    w = World()
    d = AgentDriver(w, follower)
    for _ in range(300 * 4):
        d.step()
    assert (w.car.state.x, w.car.state.z) == (env.world.car.state.x, env.world.car.state.z)


def test_hotlap_with_follower_is_deterministic_and_clean():
    a, b = run_hotlap(follower), run_hotlap(follower)
    assert not a.crashed and a.lap_time == b.lap_time
    assert a.lap_time > 104.797  # a slow follower can't beat the benchmark
    assert len(a.xs) == pytest.approx(a.lap_time * 60, abs=2)
    assert len(a.zs) == len(a.speeds) == len(a.xs)


def test_hotlap_crash_in_out_lap_returns_failed_result():
    r = run_hotlap(lambda o: np.array([1.0, 1.0], np.float32))
    assert r.crashed and r.lap_time is None


def test_load_policy_rejects_wrong_observation_shape(tmp_path):
    import gymnasium as gym
    from stable_baselines3 import PPO

    class Dummy(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (10,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

        def reset(self, seed=None, options=None):
            return np.zeros(10, np.float32), {}

        def step(self, action):
            return np.zeros(10, np.float32), 0.0, False, False, {}

    path = tmp_path / "dummy.zip"
    PPO("MlpPolicy", Dummy(), n_steps=8, batch_size=8, device="cpu").save(path)
    with pytest.raises(ValueError, match="shape"):
        load_policy(path)
