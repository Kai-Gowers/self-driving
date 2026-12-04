# Self-driving simulation

A small 3D world for experimenting with reinforcement learning for a
self-driving car. Version 1: a closed two-lane track you can drive yourself.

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

The HUD shows speed, lateral offset from the centre line (+ = right),
heading error relative to the road, and lap progress. Driving onto the grass
slows the car to 6 m/s.

## Tests

```sh
uv run pytest
```

## Layout

- `selfdrive/sim/` — pure-Python simulation, no rendering imports:
  `car.py` (kinematic bicycle model), `track.py` (spline centreline,
  projection / on-road queries), `world.py` (fixed 60 Hz step, returns a
  `StepInfo`). This is what an RL environment will wrap; it runs headless at
  roughly 50k steps/s.
- `selfdrive/render/` — Ursina front-end that only reads sim state.

## macOS notes

- Ursina's bundled GLSL shaders don't compile on macOS OpenGL, so the
  renderer uses Panda3D's fixed-function pipeline and removes Ursina's scene
  fog (which otherwise renders everything black).
- On some machines uv's `.pth` files get the macOS "hidden" flag, which
  Python skips, so `import selfdrive` only works from the repo root. Run
  commands from there (or `chflags nohidden .venv/lib/python*/site-packages/*.pth`).
