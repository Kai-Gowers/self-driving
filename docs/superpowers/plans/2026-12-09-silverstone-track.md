# Silverstone Track Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the made-up loop with a faithful Silverstone (real survey data, per-point widths), add lap timing, keep the sim fast, and make the renderer look like a circuit.

**Architecture:** A new numpy-only `trackdata.py` loads and smooths the TU Munich CSV. `Track` takes an evenly spaced centre line plus per-point left/right widths. It gets two constructors, `silverstone()` (the default) and `test_loop()`, and a hinted, windowed `project()`. `World` keeps the projection hint, sim time and lap times. Pure geometry for the renderer (edges, kerbs, bounds) goes in `render/geometry.py` so it can be tested without Ursina.

**Tech Stack:** Python 3.12, numpy, Ursina (Panda3D), pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-09-silverstone-track-design.md`

## Global Constraints

- `selfdrive/sim/` has no rendering imports (`tests/test_world.py::test_sim_does_not_import_ursina` must keep passing).
- No new runtime dependencies (numpy and ursina only). Smoothing is a circular Gaussian in numpy.
- Data: TUMFTM/racetrack-database `tracks/Silverstone.csv` pinned at commit `e59595d1f3573b30d1ded6a08984935b957688e0`, LGPL-3.0, vendored with its licence text and credited in the README.
- Data `(x, y)` maps to sim `(x, z)` unchanged (not mirrored).
- Smoothed centre line within 0.5 m of the raw data everywhere.
- Speed target: headless `World.step` on Silverstone ≥ ~50k steps/s. The baseline today is **51.5k steps/s on the loop**. If it falls short, report the gap; don't add dependencies.
- Off-road behaviour unchanged: grass slows the car to 6 m/s.
- Car physics unchanged (top speed 30 m/s).
- macOS rendering: fixed-function pipeline, no scene fog (keep `setup_scene` as it is).

## Facts already checked (don't redo)

- The CSV has 1178 points ~5 m apart, header `# x_m,y_m,w_tr_right_m,w_tr_left_m`. Raw length is 5887 m (official 5891 m). The loop is closed: the last point is 5 m from the first and is *not* a duplicate of it. Total width runs from 11.3 to 17.8 m. Points run clockwise, Silverstone's racing direction.
- Point 0 is on the straight between Club and Abbey, ~100 m after Club and ~350 m before Abbey. That's the start/finish line, so **no rotation of point order is needed**. Corner order along `s` matches the real circuit: Abbey ~350 m, Village ~850, The Loop ~1000, Aintree ~1200, Brooklands ~1950, Luffield ~2150, Copse ~3100, Maggotts/Becketts ~3700–4000, Stowe ~5050, Vale ~5500, Club ~5600–5750.
- Smoothing measurements (densify to 1 m, circular Gaussian, resample to 1 m), max deviation from raw polyline / max heading change per metre:
  - σ=0 (unsmoothed): 0.01 m / 0.254 rad (kinks)
  - σ=2 m: 0.29 m / 0.084 rad
  - σ=3 m: 0.46 m / 0.080 rad
  - **Use σ = 2.5 m.**

## Review Focus

1. **Reset after driving far.** The stale projection hint points at the wrong part of the lap. `reset()` must re-project from scratch, so `s` and `distance` are correct at the start line. (Test in Task 3.)
2. **Car far off the circuit, nearer another part of the track** (e.g. pushed 60 m into the infield). The windowed search must fall back to the full search rather than return a wrong nearby segment, and must not crash. (Test in Task 3.)
3. **Reversing back over the start line, then driving forward over it again.** That must not complete an extra lap or record a lap time. (Test in Task 4.)
4. **Pressing R mid-lap.** Current and last lap clear, best lap stays. (Test in Task 4.)
5. **Running from another working directory / installed package.** The CSV loads through `importlib.resources`, not a CWD-relative path. (Test in Task 1.)

---

### Task 1: Vendored Silverstone data, loader and smoothing

**Files:**
- Create: `selfdrive/sim/tracks/__init__.py` (empty, makes it a resource package)
- Create: `selfdrive/sim/tracks/silverstone.csv` (vendored verbatim)
- Create: `selfdrive/sim/tracks/LICENSE-racetrack-database` (LGPL-3.0 text from the database repo's `LICENSE`, same pinned commit, plus a first line naming the source repo and commit)
- Create: `selfdrive/sim/trackdata.py`
- Test: `tests/test_trackdata.py`

**Interfaces:**
- Produces:
  - `load_csv(source: str | os.PathLike | importlib.resources.abc.Traversable) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: returns `(points (N,2), width_left (N,), width_right (N,))` raw, in file order. Note the CSV column order is right *then* left.
  - `silverstone_resource() -> Traversable`: `importlib.resources.files("selfdrive.sim.tracks") / "silverstone.csv"`.
  - `prepare_centerline(points, width_left, width_right, spacing: float = 1.0, sigma: float = 2.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: closed loop in, evenly spaced (≈`spacing`) smoothed closed loop out. Point 0 stays at the start of the input loop. Widths are resampled onto the new points and smoothed with the same σ. `sigma=0` means no smoothing.
  - `resample_closed(points: np.ndarray, spacing: float) -> np.ndarray`: moved here from `track.py` (`_resample_closed`), used by both.

- [ ] **Step 1: Vendor the files.**
  `gh api repos/TUMFTM/racetrack-database/contents/tracks/Silverstone.csv?ref=e59595d1f3573b30d1ded6a08984935b957688e0 --jq .content | base64 -d > selfdrive/sim/tracks/silverstone.csv`. Do the same for `LICENSE` into `LICENSE-racetrack-database`. Prepend a line: `Silverstone.csv from https://github.com/TUMFTM/racetrack-database at commit e59595d1f3573b30d1ded6a08984935b957688e0, licensed as follows:`.
- [ ] **Step 2: Write the failing tests in `tests/test_trackdata.py`.**

```python
def test_raw_silverstone_loads():
    pts, wl, wr = load_csv(silverstone_resource())
    assert pts.shape == (1178, 2) and wl.shape == wr.shape == (1178,)
    assert (wl > 0).all() and (wr > 0).all()
    assert 11.0 < (wl + wr).min() and (wl + wr).max() < 18.0

def test_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pts, _, _ = load_csv(silverstone_resource())
    assert len(pts) == 1178

def test_prepared_centerline_is_even_closed_and_right_length():
    pts, wl, wr = prepare_centerline(*load_csv(silverstone_resource()))
    steps = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    assert steps.min() > 0.9 and steps.max() < 1.1          # ~1 m, including wrap-around
    assert steps.sum() == pytest.approx(5887, abs=30)
    assert len(wl) == len(wr) == len(pts) and (wl > 0).all() and (wr > 0).all()

def test_smoothing_stays_on_the_data():
    raw, wl, wr = load_csv(silverstone_resource())
    pts, _, _ = prepare_centerline(raw, wl, wr)
    assert max_distance_to_polyline(pts, raw) <= 0.5      # helper in the test file, closed polyline

def test_smoothing_removes_kinks():
    pts, _, _ = prepare_centerline(*load_csv(silverstone_resource()))
    v = np.roll(pts, -1, axis=0) - pts
    h = np.unwrap(np.arctan2(v[:, 0], v[:, 1]))
    assert np.abs(np.diff(h)).max() < 0.1                 # raw data: 0.254 rad

def test_point_zero_stays_at_start():
    raw, wl, wr = load_csv(silverstone_resource())
    pts, _, _ = prepare_centerline(raw, wl, wr)
    assert np.linalg.norm(pts[0] - raw[0]) < 0.5

def test_points_run_clockwise():
    pts, _, _ = prepare_centerline(*load_csv(silverstone_resource()))
    x, z = pts[:, 0], pts[:, 1]
    assert (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() < 0   # negative signed area = clockwise
```

- [ ] **Step 3: Run `uv run pytest tests/test_trackdata.py -v`.** Expected: FAIL (module not found).
- [ ] **Step 4: Implement `selfdrive/sim/trackdata.py`.** Densify the closed raw loop to `spacing` by linear interpolation (`resample_closed`). Apply a circular Gaussian (σ in metres, i.e. samples at 1 m spacing; kernel ±4σ, weights normalised; wrap with `np.roll` or index modulo) to x, z, width_left and width_right. Resample the smoothed points to `spacing` by arc length again, interpolating the widths at the same arc lengths.
- [ ] **Step 5: Run `uv run pytest tests/test_trackdata.py -v`.** Expected: PASS.
- [ ] **Step 6: Check packaging.** Run `uv build --wheel && unzip -l dist/*.whl | grep -E "silverstone.csv|LICENSE-racetrack"`. Expected: both files listed. If not, add them to the build config in `pyproject.toml`. Delete `dist/` afterwards (add `dist/` to `.gitignore`).
- [ ] **Step 7: Commit.** `git add selfdrive/sim/tracks selfdrive/sim/trackdata.py tests/test_trackdata.py .gitignore && git commit -m "Vendor Silverstone survey data (TUMFTM, LGPL-3.0) with loader and smoothing"`

---

### Task 2: Track with per-point widths; Silverstone as default

**Files:**
- Modify: `selfdrive/sim/track.py` (whole class)
- Modify: `selfdrive/sim/world.py` (`on_road`, grass check, default track)
- Modify: `selfdrive/render/app.py:38-75` (stop using `track.width`; minimal, so the app still runs; Task 5 restyles)
- Modify: `tests/test_track.py`, `tests/test_world.py`

**Interfaces:**
- Consumes: Task 1's `load_csv`, `silverstone_resource`, `prepare_centerline`, `resample_closed`.
- Produces:
  - `Track(points: np.ndarray, width_left: np.ndarray | float, width_right: np.ndarray | float)`: `points` is an evenly spaced closed centre line (N,2), and widths broadcast to (N,). Attributes kept: `points, tangents, right_normals, cum_length, length`. New: `width_left, width_right` (N,) arrays. **Removed:** `width`, `lanes`, `lane_width`.
  - `Track.silverstone() -> Track`, `Track.default() -> Track` (same as silverstone), `Track.from_csv(source) -> Track`, `Track.test_loop() -> Track` (current 13 control points renamed `TEST_LOOP_CONTROL_POINTS`, Catmull-Rom as today, widths 5.0 / 5.0).
  - `Projection(s, lateral, heading, index: int, width_left: float, width_right: float)`: `index` is the nearest segment, and the widths are interpolated within it.
  - `Track.on_road(p: Projection) -> bool`: `-p.width_left <= p.lateral <= p.width_right`. `is_on_road(x, z)` keeps its signature and uses it.
  - `Track.heading_at(s: float) -> float`: road heading at arc length `s` (wraps modulo `length`).
  - `Track.start_pose() -> (x, z, yaw)`: on the centre line at point 0 (lateral 0), yaw = road heading.
  - `World(track: Track | None = None)`: defaults to `Track.silverstone()`.

- [ ] **Step 1: Update tests.** In `tests/test_track.py`, the existing tests use a `loop` fixture (`Track.test_loop()`). The lane test becomes:

```python
def test_start_pose_is_on_centreline(loop):
    x, z, yaw = loop.start_pose()
    p = loop.project(x, z)
    assert p.lateral == pytest.approx(0, abs=0.05)
    assert yaw == pytest.approx(p.heading, abs=0.05)
```

The off-road check uses `far = loop.width_right[50] + 3`. Add:

```python
def test_silverstone_track(silverstone):          # module fixture: Track.silverstone()
    assert silverstone.length == pytest.approx(5887, abs=30)
    assert silverstone.width_left.shape == silverstone.points.shape[:1]

def test_on_road_uses_local_widths(silverstone):
    i = 1000
    x, z = silverstone.points[i]; rx, rz = silverstone.right_normals[i]
    wr, wl = silverstone.width_right[i], silverstone.width_left[i]
    assert silverstone.is_on_road(x + (wr - 0.3) * rx, z + (wr - 0.3) * rz)
    assert not silverstone.is_on_road(x + (wr + 0.3) * rx, z + (wr + 0.3) * rz)
    assert silverstone.is_on_road(x - (wl - 0.3) * rx, z - (wl - 0.3) * rz)
    assert not silverstone.is_on_road(x - (wl + 0.3) * rx, z - (wl + 0.3) * rz)

def test_heading_at_matches_projection_and_wraps(silverstone):
    for s in (0.0, 1234.5, 4000.0):
        x, z = silverstone.points[int(s)]
        assert silverstone.heading_at(s) == pytest.approx(silverstone.project(x, z).heading, abs=0.05)
    assert silverstone.heading_at(silverstone.length + 10) == pytest.approx(silverstone.heading_at(10), abs=1e-9)
```

In `tests/test_world.py`, `test_starts_on_road_in_right_lane` becomes `test_starts_on_road_on_centreline` (`abs(info.lateral) < 0.1`). The other world tests keep the default (Silverstone) `World()`.

- [ ] **Step 2: Run `uv run pytest -v`.** Expected: the new and changed tests FAIL.
- [ ] **Step 3: Implement the `Track` changes in `track.py`.** Move the Catmull-Rom helper behind `test_loop()`. Import resampling from `trackdata`. For `heading_at`, use the segment containing `s % length` (`np.searchsorted` on `cum_length`).
- [ ] **Step 4: Update `World`.** `on_road` and the grass check use `self.track.on_road(proj)`. `World()` defaults to `Track.silverstone()`.
- [ ] **Step 5: Update `render/app.py` minimally.** `_offset(track, d)` accepts a scalar or an (N,) array (`d` broadcast as `d[:, None]`). Road edges are `-track.width_left` and `+track.width_right`. Scenery rejection uses `not track.on_road(p)` with a 4 m margin on the local widths. Keep the rest. Confirm with `uv run python -c "import selfdrive.render.app"` that it still imports.
- [ ] **Step 6: Run `uv run pytest -v`.** Expected: all PASS.
- [ ] **Step 7: Commit.** `git commit -am "Track: per-point widths from data; Silverstone is the default track"` (add new files explicitly if any).

---

### Task 3: Windowed projection with a hint

**Files:**
- Modify: `selfdrive/sim/track.py` (`project`)
- Modify: `selfdrive/sim/world.py` (keep the hint)
- Test: `tests/test_track.py`, `tests/test_world.py`

**Interfaces:**
- Consumes: Task 2's `Track`, `Projection.index`.
- Produces: `Track.project(x: float, z: float, hint: int | None = None) -> Projection`. With `hint`, it searches segments `hint-W_back … hint+W_fwd` (wrapping; the builder picks the window, e.g. −10…+30). If no hint is given, or the windowed nearest distance exceeds a fallback distance (the builder picks it, ≥ 20 m), it does the full search. The full-search result must be identical to today's. `World` stores `self._hint = proj.index` after every projection. `reset()` projects with `hint=None`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_windowed_projection_agrees_with_full_search_along_a_drive():
    w = World()                                   # Silverstone
    hint, info = None, w.info()
    for _ in range(3000):                          # steer-to-centre driver
        steer = max(-1.0, min(1.0, -0.3 * info.lateral - 1.5 * info.heading_error))
        info = w.step(0.7, steer)
        s = w.car.state
        a, b = w.track.project(s.x, s.z), w.track.project(s.x, s.z, hint=hint)
        assert b.index == a.index and b.lateral == pytest.approx(a.lateral, abs=1e-9)
        hint = b.index

def test_far_off_track_falls_back_to_full_search(silverstone):
    i = 1000; x, z = silverstone.points[i]; rx, rz = silverstone.right_normals[i]
    px, pz = x + 60 * rx, z + 60 * rz
    assert silverstone.project(px, pz, hint=i) == silverstone.project(px, pz)

def test_stale_hint_still_finds_the_right_place(silverstone):
    x, z = silverstone.points[3000]
    assert silverstone.project(x, z, hint=200).index == silverstone.project(x, z).index

def test_reset_after_driving_far_reprojects():          # Review Focus 1
    w = World()
    for _ in range(1200): w.step(0.8, 0.0)              # drives off and across grass
    info = w.reset()
    assert info.s == pytest.approx(0, abs=1.0) or info.s == pytest.approx(w.track.length, abs=1.0)
    assert info.distance == 0.0 and info.on_road
```

- [ ] **Step 2: Run `uv run pytest tests/test_track.py tests/test_world.py -v`.** Expected: FAIL (`hint` not accepted).
- [ ] **Step 3: Implement the hinted `project` and keep the hint in `World`.** A scalar Python loop over the window or a numpy slice of wrapped indices both work. Pick whichever benchmarks faster.
- [ ] **Step 4: Run all tests.** Expected: PASS.
- [ ] **Step 5: Benchmark.** Run:

```
uv run python -c "
import time; from selfdrive.sim.world import World; from selfdrive.sim.track import Track
for name, t in [('loop', Track.test_loop()), ('silverstone', Track.silverstone())]:
    w = World(t); n = 20000; t0 = time.perf_counter()
    for _ in range(n): w.step(0.6, 0.0)
    print(name, round(n / (time.perf_counter() - t0)), 'steps/s')"
```

Expected: Silverstone ≥ ~50k steps/s (baseline: 51.5k on the loop with the full search). If it's well short, report the numbers; don't add dependencies.
- [ ] **Step 6: Commit,** with both before (51.5k loop) and after numbers in the message: `git commit -am "Windowed track projection with hint: <loop> / <silverstone> steps/s (was 51.5k on loop)"`

---

### Task 4: Lap timing

**Files:**
- Modify: `selfdrive/sim/world.py`
- Test: `tests/test_world.py`

**Interfaces:**
- Consumes: `World` from Task 3.
- Produces: `StepInfo` gains `lap_time: float` (seconds in the current lap), `last_lap_time: float | None` and `best_lap_time: float | None`. `World` keeps `self.time` (sim seconds since reset). A lap completes on the step where `floor(distance / length)` first exceeds the highest value reached since reset, a high-water mark. `lap` reports that high-water count. Lap time is `self.time` at the end of that step minus the lap's start time. Every completed lap sets `last_lap_time`. Only laps after the first one since reset (flying laps) can set `best_lap_time`. `reset()` zeros time, the current lap and `last_lap_time`, and keeps `best_lap_time`. A new `World` starts with `best_lap_time = None`.

- [ ] **Step 1: Write the failing tests** on `World(Track.test_loop())` with a helper `drive_until(w, laps) -> StepInfo` that steps until `info.lap == laps` (cap 20000 steps, fail if hit). Its driver: throttle `0.5 if info.speed < 12 else 0.0`, steer `clip(-0.3*lateral - 1.5*heading_error, -1, 1)`:

```python
def test_first_lap_is_timed_but_not_best():
    w = World(Track.test_loop()); info = drive_until(w, laps=1)
    assert info.lap == 1 and info.last_lap_time > 10 and info.best_lap_time is None

def test_flying_lap_sets_best_and_lap_time_restarts():
    w = World(Track.test_loop())
    standing = drive_until(w, laps=1).last_lap_time
    info = drive_until(w, laps=2)
    assert info.best_lap_time == info.last_lap_time
    assert info.best_lap_time < standing             # flying lap beats the standing start
    assert info.lap_time < 0.1                       # just crossed the line

def test_reset_keeps_best_clears_current_and_last():     # Review Focus 4
    w = World(Track.test_loop()); drive_until(w, laps=2); best = w.info().best_lap_time
    for _ in range(300): w.step(0.5, 0.0)
    info = w.reset()
    assert info.best_lap_time == best and info.last_lap_time is None and info.lap_time == 0.0 and info.lap == 0

def test_new_world_has_no_best():
    assert World(Track.test_loop()).info().best_lap_time is None

def test_reversing_over_the_line_does_not_add_a_lap():   # Review Focus 3
    w = World(Track.test_loop()); pts = w.track.points; n = len(pts)
    def visit(idxs):                                 # teleport along the centre line
        for i in idxs:
            w.car.state.x, w.car.state.z = pts[i % n]
            info = w.step(0.0, 0.0)
        return info
    info = visit(range(1, n + 5))                    # once round, just past the line
    assert info.lap == 1
    first = info.last_lap_time
    visit(range(n + 5, n - 10, -1))                  # back over the line
    info = visit(range(n - 10, n + 10))              # forward over it again
    assert info.lap == 1 and info.last_lap_time == first
```

- [ ] **Step 2: Run `uv run pytest tests/test_world.py -v`.** Expected: FAIL (no `lap_time` field).
- [ ] **Step 3: Implement** in `World.step`, `reset` and `_info`.
- [ ] **Step 4: Run `uv run pytest -v`.** Expected: all PASS (the existing `test_lap_counts_after_full_loop` included).
- [ ] **Step 5: Commit.** `git commit -am "World: lap timing with flying-lap best that survives reset"`

---

### Task 5: Circuit renderer and HUD

**Files:**
- Create: `selfdrive/render/geometry.py` (numpy only, no Ursina import)
- Modify: `selfdrive/render/app.py` (`build_track`, `build_scenery`, `setup_scene`, camera, `_update_hud`)
- Test: `tests/test_render_geometry.py`

**Interfaces:**
- Consumes: `Track` (Task 2), `StepInfo` lap fields (Task 4).
- Produces (in `geometry.py`):
  - `edges(track, extra: float = 0.0) -> tuple[np.ndarray, np.ndarray]`: left and right edge polylines (N,2), pushed outward by `extra` metres.
  - `kerb_runs(track, min_curvature: float) -> list[tuple[int, int, int]]`: `(start_index, end_index, side)` runs where |curvature| (heading change per metre, smoothed over ~10 m) ≥ `min_curvature`. `side` = +1 is the right edge, −1 the left; kerbs sit on the *outside* of the bend (right-hand bend → left edge). The builder picks the threshold so the main corners get kerbs and the straights don't (e.g. Hangar Straight, s≈4300–4900, has none).
  - `bounds(track, margin: float) -> tuple[float, float, float, float]`: `(min_x, max_x, min_z, max_z)` of the edges plus a margin.
  - `format_lap(t: float | None) -> str`: `"1:27.097"` style (`m:ss.sss`), and `"-:--.---"` for `None`.

- [ ] **Step 1: Write the failing tests** in `tests/test_render_geometry.py`:

```python
def test_edges_are_the_local_widths_apart(): ...  # |right[i]-left[i]| == wl[i]+wr[i] (Silverstone, a few i)
def test_kerbs_on_corners_not_straights():
    runs = kerb_runs(sil, MIN_CURVATURE)            # import the constant app.py uses
    covered = {i for a, b, _ in runs for i in range(a, b + 1)}
    assert not covered & set(range(4300, 4900))      # Hangar Straight
    assert covered & set(range(950, 1050))           # The Loop
    assert covered & set(range(5450, 5550))          # Vale
def test_kerb_on_outside_of_bend():                  # The Loop is a left-hander -> kerb on the right edge
    assert any(side == +1 and a <= 1000 <= b for a, b, side in kerb_runs(sil, MIN_CURVATURE))
def test_bounds_contain_track(): ...
def test_format_lap():
    assert format_lap(87.097) == "1:27.097" and format_lap(None) == "-:--.---" and format_lap(59.9996) == "1:00.000"
def test_geometry_does_not_import_ursina(): ...      # import selfdrive.render.geometry in a subprocess; "ursina" not in sys.modules
```

- [ ] **Step 2: Run `uv run pytest tests/test_render_geometry.py -v`.** Expected: FAIL.
- [ ] **Step 3: Implement `geometry.py`.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Restyle `app.py`.**
  - Road strip between `edges(track)`.
  - White edge lines just inside each edge (~0.25 m wide).
  - No lane lines or centre dashes.
  - Kerbs: ~1.2 m strips outside the edge along each run, alternating red (`rgb 200,30,30`) and white every 3 m.
  - Start/finish line across at index 0, plus a second thin chequer-style strip.
  - Ground plane centred on `bounds(track, 300)` and sized to it.
  - `camera.clip_plane_far` = 1.5 × the larger bounds extent.
  - Scenery: ~400 trees inside the bounds, at least 8 m outside the local edge.
  - Top-down camera follows the car at ~120 m height.
  - HUD lines: status, speed km/h, `lap  <n>   <format_lap(lap_time)>`, `last <format_lap(last)>`, `best <format_lap(best)>`, lateral offset. Drop heading error.
- [ ] **Step 6: Smoke test.** `uv run python -m selfdrive`. Drive a little in the chase camera, then in top-down. Check by eye:
  - kerbs sit on the corners
  - the HUD lap timer counts up
  - the circuit is not mirrored (top-down: going clockwise from the start/finish line, the first fast bend is a right-hander)
  - frame rate is reasonable

  Take a screenshot if the harness can, and report anything off.
- [ ] **Step 7: Run `uv run pytest -v`.** Expected: all PASS.
- [ ] **Step 8: Commit.** `git add selfdrive/render tests/test_render_geometry.py && git commit -m "Renderer: circuit look (edges, kerbs, start line), lap-time HUD, track-sized world"`

---

### Task 6: Docs

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Rewrite the README intro** for the new goal: an RL car learns the racing line on a Silverstone replica and sets the fastest lap our car can manage. Version now: Silverstone you can drive yourself, with lap timing. Update the HUD description (lap, last and best lap, with the flying-lap rule) and the layout section (`trackdata.py`, `tracks/`, `render/geometry.py`). Keep the controls table and the macOS notes.
- [ ] **Step 2: Add a "Track data" section** crediting TUM's racetrack-database (link, pinned commit, LGPL-3.0, licence file path) and noting the 2.5 m smoothing.
- [ ] **Step 3: Run `uv run pytest -q`.** Expected: all pass.
- [ ] **Step 4: Commit.** `git commit -am "README: Silverstone goal, track data credit"`
