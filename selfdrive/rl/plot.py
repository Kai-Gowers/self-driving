"""Racing-line picture: the track, and the hotlap path coloured by speed."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from selfdrive.render.geometry import edges, format_lap  # noqa: E402
from selfdrive.sim.track import Track  # noqa: E402

from .hotlap import HotlapResult  # noqa: E402

BENCHMARK = 104.797


def plot_racing_line(track: Track, result: HotlapResult, out: Path,
                     benchmark: float = BENCHMARK) -> None:
    left, right = edges(track)
    fig, ax = plt.subplots(figsize=(11, 8), dpi=130)
    band = np.vstack([left, right[::-1]])
    ax.fill(band[:, 0], band[:, 1], color="#d8d8d8", zorder=0)
    for edge in (left, right):
        ax.plot(edge[:, 0], edge[:, 1], color="#888888", lw=0.8, zorder=1)
    ax.plot(track.points[:, 0], track.points[:, 1], color="white", lw=0.8,
            ls="--", alpha=0.7, zorder=2)

    if len(result.xs) > 1:
        pts = np.column_stack([result.xs, result.zs])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lines = LineCollection(segs, cmap="plasma", lw=2.2, zorder=3)
        lines.set_array(result.speeds[:-1] * 3.6)
        ax.add_collection(lines)
        fig.colorbar(lines, ax=ax, label="speed (km/h)", shrink=0.8)

    if result.lap_time is None:
        title = "Hotlap: crashed" if result.crashed else "Hotlap: no lap completed"
    else:
        title = f"Hotlap {format_lap(result.lap_time)}   (centre line {format_lap(benchmark)})"
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    fig.savefig(out)
    plt.close(fig)
