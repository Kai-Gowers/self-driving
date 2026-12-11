"""Load a trained policy and run a flying lap with it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from selfdrive.sim.track import Track
from selfdrive.sim.world import World

from .driver import AgentDriver, Policy
from .observation import OBS_SIZE


def model_policy(model) -> Policy:
    """A deterministic obs -> action function over a (possibly live) PPO model."""
    def policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return action

    return policy


def load_policy(path: str | Path) -> Policy:
    """Load a saved PPO checkpoint as a deterministic obs -> action function."""
    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")
    shape = model.observation_space.shape
    if shape != (OBS_SIZE,):
        raise ValueError(f"checkpoint expects observations of shape {shape}, "
                         f"this code produces ({OBS_SIZE},)")

    return model_policy(model)


def drive_out_lap(driver: AgentDriver, max_time: float = 200.0) -> bool:
    """Drive until the first lap is complete; False on a crash or timeout."""
    while driver.world.time < max_time:
        info = driver.step()
        if driver.crashed:
            return False
        if info.lap >= 1:
            return True
    return False


@dataclass
class HotlapResult:
    lap_time: float | None
    crashed: bool
    xs: np.ndarray  # one sample per physics step of the flying lap
    zs: np.ndarray
    speeds: np.ndarray


def run_hotlap(policy: Policy, track: Track | None = None,
               max_time: float = 400.0) -> HotlapResult:
    """Out lap from the line, then a recorded flying lap."""
    world = World(track)
    world.reset()
    driver = AgentDriver(world, policy)
    empty = np.empty(0)
    if not drive_out_lap(driver):
        return HotlapResult(None, driver.crashed, empty, empty, empty)
    xs, zs, speeds = [], [], []
    while world.time < max_time:
        info = driver.step()
        if driver.crashed:
            break
        xs.append(world.car.state.x)
        zs.append(world.car.state.z)
        speeds.append(info.speed)
        if info.lap >= 2:
            return HotlapResult(info.last_lap_time, False, np.array(xs),
                                np.array(zs), np.array(speeds))
    return HotlapResult(None, driver.crashed, np.array(xs), np.array(zs),
                        np.array(speeds))
