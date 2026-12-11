"""Evaluate a checkpoint: run a hotlap, print the time, write the racing-line PNG."""

from __future__ import annotations

import argparse
from pathlib import Path

from selfdrive.render.geometry import format_lap
from selfdrive.sim.track import Track

from .hotlap import load_policy, run_hotlap
from .plot import plot_racing_line


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, help="PNG path (default: <checkpoint stem>_line.png)")
    args = ap.parse_args(argv)
    out = args.out or args.checkpoint.with_name(f"{args.checkpoint.stem}_line.png")
    track = Track.silverstone()
    result = run_hotlap(load_policy(args.checkpoint), track)
    print("crashed" if result.crashed else format_lap(result.lap_time))
    plot_racing_line(track, result, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
