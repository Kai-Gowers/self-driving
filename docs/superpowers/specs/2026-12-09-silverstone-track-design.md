# Silverstone track — design

## Intent
The project's goal changes. It was "a car learns to follow a road"; it is now
"an RL car learns the racing line on a replica of Silverstone and sets the
fastest lap it can". Success is measured against our own car, not against
real F1 lap times (~1:27): the best lap *our* car can manage.

This design covers only the first step: replace the made-up loop with a
faithful Silverstone, and make the sim, renderer and HUD fit a race circuit.
Car physics and the RL environment are later steps with their own designs.

## Goals
- The default track is Silverstone, built from real survey data: correct
  corner geometry, correct length (~5.89 km), real per-point track width.
- The sim knows lap times: current lap, last lap, best lap.
- Headless stepping stays fast enough for RL on a track 8x longer than today.
- The renderer looks like a circuit: no lanes or centre line; edge lines,
  kerbs, a start/finish line; camera, ground and scenery sized to the circuit.
- You can drive it yourself, as now.

## Non-goals (this step)
- Car physics changes: grip / tyre limits, higher top speed (30 m/s stays
  for now; a lap will take roughly 3.5 minutes). Grip is the next step and
  is required before a racing line means anything.
- RL environment, reward, training, track-limits rules for the agent.
- Elevation, banking, pit lane, run-off areas, other cars.

## Anti-goals
- A track that only *looks* like Silverstone. Geometry comes from the data,
  never hand-adjusted to look right.
- Smoothing that moves the line noticeably off the data.
- A sim too slow to train on.

## Constraints
- `selfdrive/sim/` keeps no rendering imports.
- macOS rendering notes in the README still apply (fixed-function pipeline,
  no scene fog).

## Approaches considered
1. **TU Munich racetrack-database (chosen).** `tracks/Silverstone.csv` from
   github.com/TUMFTM/racetrack-database: 1178 centre-line points ~5 m apart,
   columns `x_m, y_m, w_tr_right_m, w_tr_left_m`. Measured: length 5887 m
   (official 5891 m), closed loop (last point 5 m from first), total width
   11.3–17.8 m, points run clockwise (Silverstone's racing direction).
   LGPL-3.0. Accurate, has widths, standard in racing-line research, and 24
   other circuits in the same format.
2. OpenStreetMap trace: real, but a single line with no width; more cleanup,
   worse result.
3. Hand-placed control points from a map: fast, but only a look-alike — the
   anti-goal.

## Design

### Data
- Vendor the CSV, pinned to commit `e59595d1f3573b30d1ded6a08984935b957688e0`,
  as `selfdrive/sim/tracks/silverstone.csv`, with the database's LGPL-3.0
  licence text alongside (`selfdrive/sim/tracks/LICENSE-racetrack-database`)
  and a credit line in the README.
- Coordinates: data `(x, y)` in metres maps to sim `(x, z)` unchanged. Seen
  from above with +x right and +z up this is not mirrored, so the circuit
  must look like the real map (Copse at the top right of the Hangar Straight,
  etc.) — check this visually.
- The track package must be loadable from an installed package (read the
  CSV via `importlib.resources`, not a path relative to the CWD), and the
  CSV must be included in the build (check `pyproject.toml`).

### Track
- Generalise `Track` to per-point widths: `width_left` and `width_right`
  arrays (positive metres) alongside `points`. `is_on_road` / `on_road` use
  the local widths at the projected point (interpolated within the segment).
  The scalar `width` attribute and `lanes` / `lane_width` go away; callers
  that need a number use the arrays.
- Build from data: close the loop, smooth lightly, resample every 1 m (as
  today), resample the widths onto the same points. Smoothing must keep the
  centre line within 0.5 m of the raw points everywhere and make heading
  change smoothly point to point (no kinks from survey noise). Use a
  circular (wrap-around) Gaussian filter in numpy: no new runtime
  dependencies such as scipy (our call).
- Constructors: `Track.silverstone()` (the default) and `Track.test_loop()`
  (the current 13-point loop, constant 10 m width) for fast, simple tests.
  `Track.default()` returns Silverstone. Optionally `Track.from_csv(path)`
  for the other database circuits.
- `start_pose()`: on the centre line at the first data point, facing along
  the track. Verify the first point is at the start/finish line; if it is
  not, rotate the point order so that it is, and note it in the code.
- `heading_at(s)`: road heading at arc length `s` (wrapping). Not used yet;
  the RL env will need it and it is trivial now.

### Projection performance
- Today `project()` searches every point. On Silverstone (~5900 points)
  that is ~8x slower per step. Add a windowed search around a hint (the last
  projected index), as `project(x, z, hint=None)`; with no hint, or if the
  windowed result is far from the car (e.g. after reset), fall back to the
  full search. `World` keeps the hint.
- Target: headless `World.step` on Silverstone at least as fast as it is
  today on the loop (~50k steps/s). Measure before and after and record
  both numbers in the commit message. This is the bar to aim for, not a
  reason to add dependencies (e.g. numba): if plain Python/numpy falls
  short, report the gap and we decide then.

### Laps and timing (sim)
- `World` keeps sim time. A lap completes when net distance crosses the
  next multiple of track length (as `lap` counts today). Record lap times.
- `StepInfo` gains `lap_time` (elapsed in current lap, s),
  `last_lap_time` and `best_lap_time` (`None` until set).
- Only flying laps count for best lap: the first lap after a reset starts
  from standstill and is recorded as the last lap but never as the best.
  (Our call: the goal is the fastest lap, and a standing lap isn't
  comparable. Real lap records are flying laps too.)
- Best lap survives `reset()` for the life of a `World` (pressing R keeps
  it; a new `World` starts fresh). Current and last lap reset. (Our call.)
- Cutting the track still counts (no track-limits rule yet); the existing
  net-distance rule already stops reversing or driving backwards from
  counting.
- Off-road behaviour stays: grass slows the car to 6 m/s.

### Renderer
- Road: one asphalt strip between the per-point left and right edges;
  white edge lines; no lane markings or centre dashes.
- Kerbs: red/white striped strips just outside the edges where the track
  curves (curvature above a threshold the builder picks so the main corners
  get them and the straights don't).
- Start/finish line across the track at `s = 0`.
- Ground plane, scenery scatter area and camera far clip derived from the
  track's bounding box (the circuit spans ~1.0 x 1.7 km) instead of the
  fixed 700 m / 1500 m.
- Top-down camera must frame the whole circuit or follow the car at a
  useful height; builder's choice, but the car must stay findable.
- HUD: speed, current lap time, last lap, best lap, lap count, lateral
  offset. Drop heading error from the HUD.

### Docs and tests
- README: new project goal, Silverstone credit, controls unchanged.
- The old world-and-controls spec stays as history.
- Tests: Silverstone loads; length 5887 ± 30 m; loop closed; widths all
  positive; smoothing within 0.5 m of raw data; windowed projection agrees
  with the full search along a driven path; lap timing (drive the test loop
  with a simple steer-to-centre controller and get a lap time); existing
  tests moved to `Track.test_loop()` where they depend on its shape.

## Left to the builder
- Smoothing method and parameters (within the 0.5 m / no-kinks bounds).
- Kerb curvature threshold, kerb and line styling.
- Search window size and the "too far" fallback distance.
- Top-down camera behaviour.
