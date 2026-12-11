"""Shared test helpers."""

import numpy as np


def centreline_follower(info, cap: float = 20.0) -> tuple[float, float]:
    """(throttle, steer) that tracks the centre line and completes a lap.

    Throttle 0.4, but easing off above ``cap`` m/s: at a constant 0.4 the car
    reaches ~57 m/s and leaves the track at the first corner.
    """
    steer = float(np.clip(-2 * info.heading_error - 0.3 * info.lateral, -1, 1))
    return (0.4 if info.speed < cap else -0.3), steer


def obs_follower(obs, grip: float = 16.0, v_max: float = 55.0) -> np.ndarray:
    """Centre-line follower on the RL observation layout; slow and safe.

    obs[2] is the lateral offset (fraction of half-width, + = right), obs[3] the
    heading error (fraction of pi) and obs[6::3] the curvature*15 at the
    lookahead points. Steer opposes offset and heading error; throttle chases
    the speed ``sqrt(grip / curvature)`` for the tightest of the next 175 m.
    """
    curvature = float(np.abs(obs[6:6 + 3 * 12:3]).max()) / 15 + 1e-3
    target = min(v_max, (grip / curvature) ** 0.5)
    throttle = np.clip((target - obs[0] * 90) * 0.5, -1, 0.6)
    steer = np.clip(-6 * obs[3] - 1.5 * obs[2], -1, 1)
    return np.array([throttle, steer], np.float32)
