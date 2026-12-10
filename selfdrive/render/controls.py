"""Map held keyboard keys to (throttle, steer) for the sim."""

from __future__ import annotations

from collections.abc import Mapping

FORWARD = ("up arrow", "w")
BACK = ("down arrow", "s")
LEFT = ("left arrow", "a")
RIGHT = ("right arrow", "d")


def _pressed(keys: Mapping[str, float], names) -> float:
    return 1.0 if any(keys.get(n, 0) for n in names) else 0.0


def read_controls(keys: Mapping[str, float]) -> tuple[float, float]:
    """Return (throttle, steer), each in [-1, 1], from Ursina's ``held_keys``.

    Up/W accelerates, Down/S brakes then reverses, Left/A and Right/D steer.
    """
    throttle = _pressed(keys, FORWARD) - _pressed(keys, BACK)
    steer = _pressed(keys, RIGHT) - _pressed(keys, LEFT)
    return throttle, steer


ASSIST_FULL_BELOW = 50 / 3.6  # m/s: full steering lock below this
ASSIST_FLOOR_AT = 300 / 3.6  # m/s: steering scaled to ASSIST_FLOOR at and above this
ASSIST_FLOOR = 0.25


def steer_assist(steer: float, speed: float) -> float:
    """Scale keyboard steering down with speed so an all-or-nothing key stays drivable.

    This is a driver aid for the keyboard only; the physics (and the RL agent)
    get full steering authority.
    """
    v = abs(speed)
    if v <= ASSIST_FULL_BELOW:
        return steer
    t = min(1.0, (v - ASSIST_FULL_BELOW) / (ASSIST_FLOOR_AT - ASSIST_FULL_BELOW))
    return steer * (1.0 - t * (1.0 - ASSIST_FLOOR))
