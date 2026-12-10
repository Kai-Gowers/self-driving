# Self-driving simulation

A replica of the Silverstone circuit where a reinforcement-learning car will
learn the racing line and try to set the fastest lap our car can manage.

Now: Silverstone, built from real survey data, that you can drive yourself
with lap timing. Next: tyre grip in the car model (a racing line only exists
when corners are grip-limited), then the RL environment.

## Run

Requires [uv](https://docs.astral.sh/uv/). From the repo root:

```sh
uv run python -m selfdrive
```

| Key | Action |
| --- | --- |
| Up / W | accelerate |
| Down / S | brake, then reverse |
| Left / A, Right / D | steer |
| R | reset to start line |
| C | toggle chase / top-down camera |
| Esc | quit |

The HUD shows speed, the current lap and its time, the last and best lap
times, and lateral offset from the centre line (+ = right). Best lap counts
flying laps only: the first lap after a reset starts from standstill, so it
is never the best. Pressing R keeps your best lap. Driving onto the grass
slows the car to 6 m/s. Top speed is 108 km/h for now, so a lap takes a few
minutes.

## Track data

Silverstone's centre line and track widths come from TU Munich's
[racetrack-database](https://github.com/TUMFTM/racetrack-database)
(`tracks/Silverstone.csv` at commit `e59595d`), licensed under LGPL-3.0; the
licence is in `selfdrive/sim/tracks/LICENSE-racetrack-database`. The data is
5887 m long (official: 5891 m) with widths of 11–18 m. We resample it to 1 m
and smooth it with a 2.5 m Gaussian, which keeps the line within 0.5 m of the
survey and removes kinks between its 5 m points. The database has 24 other
circuits in the same format (`Track.from_csv`).

## Tests

```sh
uv run pytest
```

## Layout

- `selfdrive/sim/` — pure-Python simulation, no rendering imports:
  `car.py` (kinematic bicycle model), `trackdata.py` + `tracks/` (circuit
  data, loading and smoothing), `track.py` (centre line with per-point
  widths, projection / on-track queries; `Track.silverstone()` is the
  default, `Track.test_loop()` a small loop for tests), `world.py` (fixed
  60 Hz step with lap timing, returns a `StepInfo`). This is what an RL
  environment will wrap; on Silverstone it runs headless at roughly 130k
  steps/s while the car is on track.
- `selfdrive/render/` — Ursina front-end that only reads sim state;
  `geometry.py` holds its testable track geometry (edges, kerbs, bounds).

## macOS notes

- Ursina's bundled GLSL shaders don't compile on macOS OpenGL, so the
  renderer uses Panda3D's fixed-function pipeline and removes Ursina's scene
  fog (which otherwise renders everything black).
- On some machines uv's `.pth` files get the macOS "hidden" flag, which
  Python skips, so `import selfdrive` only works from the repo root. Run
  commands from there (or `chflags nohidden .venv/lib/python*/site-packages/*.pth`).
