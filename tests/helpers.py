"""Shared test helpers."""

import numpy as np


def centreline_follower(info, cap: float = 20.0) -> tuple[float, float]:
    """(throttle, steer) that tracks the centre line and completes a lap.

    Throttle 0.4, but easing off above ``cap`` m/s: at a constant 0.4 the car
    reaches ~57 m/s and leaves the track at the first corner.
    """
    steer = float(np.clip(-2 * info.heading_error - 0.3 * info.lateral, -1, 1))
    return (0.4 if info.speed < cap else -0.3), steer
