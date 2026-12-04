# World and human controls — design (v1)

## Intent
Build a small 3D world where a car will later learn, via RL, to follow
roads. v1 is only the world plus human arrow-key driving; RL comes later.

## Goals
- A closed, curvy two-lane loop with lane markings and scenery.
- Drive it with arrow keys; see speed / lane offset / progress.
- Simulation that runs headless and fast, so an RL env can wrap it.

## Non-goals (v1)
RL / Gymnasium env, sensors (raycasts, camera obs), other cars, traffic
lights, intersections or a town grid.

## Approaches considered
- **Python + Ursina (chosen):** sim in plain Python, Ursina just draws it.
  Same process as Gymnasium / Stable-Baselines3 later; simpler visuals.
- Browser + Three.js: shareable and pretty, but RL needs a bridge or rewrite.
- Unity + ML-Agents: most polished, but heavy toolchain and C#/Python split.

Road layout: closed loop chosen over a town grid (simplest to learn
lane-keeping on first).

## Design
- `sim/` has no rendering imports. `World.step(throttle, steer, dt)` →
  `StepInfo(on_road, lateral, heading_error, s, progress, distance, lap, speed)`
  is the seam for the future RL env (observations and reward come from it).
- Car: kinematic bicycle model, rate-limited steering that tightens with
  speed, brake-then-reverse on negative throttle. Actions are two floats in
  [-1, 1], which maps directly onto a continuous RL action space.
- Track: Catmull-Rom spline through control points, resampled every 1 m; the
  same geometry drives physics queries and the rendered mesh.
- Off-road: no crash, the car is slowed to grass speed. (An RL episode will
  likely terminate on leaving the road instead; that's an env decision.)
- Renderer steps the sim at a fixed 60 Hz from an accumulator and only reads
  state.

## Calls made during build
- Flat package layout instead of `src/` (macOS hidden `.pth` issue).
- Fixed-function rendering + fog removed (Ursina shaders fail on macOS GL).
- Added WASD as well as arrows, and a top-down camera (useful for watching
  an agent later).
