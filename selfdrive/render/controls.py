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
