"""Pure track geometry for the renderer (numpy only, no Ursina), so it can be tested."""

from __future__ import annotations

import math

import numpy as np

# Corners tighter than a 150 m radius get kerbs. Silverstone's straights stay
# below 1/370 m; its slowest corners (The Loop, Vale) reach ~1/14 m.
KERB_MIN_CURVATURE = 1 / 150
KERB_MIN_RUN = 5  # m; shorter runs are noise
CURVATURE_SMOOTHING = 11  # points (~m) averaged when measuring curvature

CHASE, TOP_DOWN, ONBOARD = range(3)  # camera modes, cycled with C


def camera_smoothing(mode: int, dt: float) -> float:
    """Fraction of the way the camera moves to its target this frame.

    Only the chase camera is eased; the others are rigid, since easing a
    camera that rides on (or hovers over) the car makes it trail at speed.
    """
    return min(1.0, dt * 5) if mode == CHASE else 1.0


def edges(track, extra: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Left and right edge polylines (N, 2), pushed outward by ``extra`` metres."""
    n = track.right_normals
    left = track.points - n * (track.width_left + extra)[:, None]
    right = track.points + n * (track.width_right + extra)[:, None]
    return left, right


def curvature(track) -> np.ndarray:
    """Signed curvature (rad of heading per metre, + = right-hand bend) at each point."""
    return track.curvature(CURVATURE_SMOOTHING)


def kerb_runs(track, min_curvature: float = KERB_MIN_CURVATURE) -> list[tuple[int, int, int]]:
    """``(start, end, side)`` index runs that get kerbs, on the outside of each bend.

    ``side`` is +1 for the right edge, -1 for the left: a right-hand bend puts
    its kerb on the left edge and vice versa. Runs don't wrap past the last point.
    """
    k = curvature(track)
    sign = np.where(k >= min_curvature, 1, np.where(k <= -min_curvature, -1, 0))
    runs, start = [], None
    for i in range(len(sign) + 1):
        s = sign[i] if i < len(sign) else 0
        if start is not None and s != sign[start]:
            if i - start >= KERB_MIN_RUN:
                runs.append((start, i - 1, -int(sign[start])))
            start = None
        if start is None and s != 0:
            start = i
    return runs


def bounds(track, margin: float) -> tuple[float, float, float, float]:
    """``(min_x, max_x, min_z, max_z)`` of the track edges, plus ``margin``."""
    pts = np.vstack(edges(track))
    (x0, z0), (x1, z1) = pts.min(axis=0), pts.max(axis=0)
    return float(x0 - margin), float(x1 + margin), float(z0 - margin), float(z1 + margin)


def format_lap(t: float | None) -> str:
    """Lap time as ``m:ss.sss``; ``-:--.---`` when there isn't one."""
    if t is None:
        return "-:--.---"
    ms = int(round(t * 1000))
    return f"{ms // 60000}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def onboard_camera(x: float, z: float, yaw: float) -> tuple[tuple[float, float, float],
                                                            tuple[float, float, float]]:
    """Cockpit ``(eye, look_at)`` for a car at rear-axle ``(x, z)`` facing ``yaw`` (0 = +z)."""
    fx, fz = math.sin(yaw), math.cos(yaw)
    eye = (x + 1.55 * fx, 0.95, z + 1.55 * fz)
    look = (eye[0] + 30 * fx, 0.6, eye[2] + 30 * fz)
    return eye, look
