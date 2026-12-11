"""Drive a policy in the simulator one physics step at a time."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from selfdrive.sim.world import StepInfo, World

from .observation import Observer

Policy = Callable[[np.ndarray], np.ndarray]  # observation -> [throttle, steer]


class AgentDriver:
    """Steps a World with a policy, exactly as ``DriveEnv`` does.

    The policy is asked for a new action on the first step and then every
    ``action_repeat`` physics steps; the action is held in between.
    """

    def __init__(self, world: World, policy: Policy, action_repeat: int = 4):
        self.world = world
        self.policy = policy
        self.action_repeat = action_repeat
        self.observer = Observer(world.track)
        self.crashed = False
        self._steps = 0
        self._action = (0.0, 0.0)

    def step(self) -> StepInfo:
        """Advance one physics step; ``crashed`` latches when a tyre leaves the track."""
        if self._steps % self.action_repeat == 0:
            action = self.policy(self.observer(self.world))
            self._action = (float(action[0]), float(action[1]))
        self._steps += 1
        info = self.world.step(*self._action)
        if not info.wheels_on_road:
            self.crashed = True
        return info
