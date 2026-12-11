# Self-driving simulation

A replica of the Silverstone circuit where a reinforcement-learning car will
learn the racing line and try to set the fastest lap our car can manage.

Now: Silverstone, built from real survey data, and an F1 car with a grip
limit that you can drive yourself, with lap timing, and a reinforcement-learning
environment (PPO) that trains an agent to hotlap it, watchable from the cockpit.
Next: tuning the agent towards the benchmark lap (1:44.797).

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
| C | cycle camera: chase / top-down / on-board |
| Esc | quit |

The HUD shows speed, the current lap and its time, the last and best lap
times, lateral and longitudinal g, and lateral offset from the centre line
(+ = right). Best lap counts flying laps only: the first lap after a reset
starts from standstill, so it is never the best. Pressing R keeps your best
lap. Lap times are interpolated to the moment the car crosses the line.

## Train an agent

```sh
uv run python -m selfdrive.rl.train --name NAME          # train a PPO agent
uv run python -m selfdrive.rl.evaluate runs/NAME/best.zip  # hotlap + racing-line PNG
uv run python -m selfdrive --agent runs/NAME/best.zip    # watch it from the cockpit
uv run tensorboard --logdir runs                         # training curves
```

Runs go in `runs/NAME/` (git-ignored): `best.zip` (fastest hotlap so far),
`best.json`, `latest.zip` and `tb/`. In agent mode the viewer drives the
out-lap off-screen, then shows the flying lap live from the on-board camera.
The HUD reports `OUT-LAP FAILED`, `OFF TRACK` or the final `HOTLAP` time.
Keyboard driving is disabled; R restarts the hotlap, C cycles cameras.

## The car

A generic 2026-regulation F1 car (not any real team's): 3.4 m wheelbase,
1.9 m wide, 800 kg. It reaches about 344 km/h, limited by power and drag
rather than a cap, does 0–100 km/h in 2.5 s and brakes from 300 to 100 km/h
in about 80 m.

Grip grows with speed as downforce presses the car into the track: about
2.2 g at 80 km/h, 4.3 g at 250 km/h. Braking, accelerating and cornering
share that grip (a friction circle). Turn in too fast and the car runs
wide (understeer); brake hard in a corner and it turns less. The grass
halves the grip and adds drag.

Keyboard steering is all-or-nothing, so the renderer scales it down with
speed (full lock below 50 km/h, a quarter of lock at 300 km/h) to keep the
car drivable. That's a keyboard aid only: the physics, and the RL agent
later, get full steering authority.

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
  `car.py` (F1 car: kinematic bicycle model with a grip limit), `trackdata.py` + `tracks/` (circuit
  data, loading and smoothing), `track.py` (centre line with per-point
  widths, projection / on-track queries; `Track.silverstone()` is the
  default, `Track.test_loop()` a small loop for tests), `world.py` (fixed
  60 Hz step with lap timing, returns a `StepInfo`), `laptime.py`
  (estimates the fastest lap along the centre line from the car's physics:
  1:44.8 at Silverstone; a real racing line should be several seconds
  quicker, and the 2026 British GP pole was 1:28.1). `World` is what an RL
  environment will wrap; on Silverstone it runs headless at roughly 135k
  steps/s while the car is on track.
- `selfdrive/render/` — Ursina front-end that only reads sim state;
  `f1car.py` is the car model, `geometry.py` holds its testable track
  geometry (edges, kerbs, bounds, on-board camera pose) and `controls.py` the keyboard mapping
  and steering aid.

## macOS notes

- Ursina's bundled GLSL shaders don't compile on macOS OpenGL, so the
  renderer uses Panda3D's fixed-function pipeline and removes Ursina's scene
  fog (which otherwise renders everything black).
- On some machines uv's `.pth` files get the macOS "hidden" flag, which
  Python skips, so `import selfdrive` only works from the repo root. Run
  commands from there (or `chflags nohidden .venv/lib/python*/site-packages/*.pth`).
