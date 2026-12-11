# RL Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Gymnasium `DriveEnv` around `World`, PPO training with periodic hotlap evaluation, a bird's-eye racing-line PNG, and an on-board hotlap viewer in the Ursina renderer.

**Architecture:** `World` gains a wheel-on-track check, arbitrary start poses and lap counting from the start/finish line. A new `selfdrive/rl/` package holds the observation function, the env, a shared `AgentDriver` (policy → actions every 4 physics steps) used by both the hotlap runner and the renderer so they drive identically, the training script, and the evaluation/plot script. The renderer gains an agent mode and an on-board camera.

**Tech Stack:** Python 3.12, numpy, Gymnasium, Stable-Baselines3 (PyTorch, CPU), matplotlib, TensorBoard, Ursina, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-10-rl-environment-design.md`

## Global Constraints

- `selfdrive/sim/` and `selfdrive/rl/` never import Ursina. `selfdrive/sim/` never imports gymnasium or torch.
- Existing `World.reset()` (no arguments) and all existing tests keep their behaviour.
- Leaving the track = **any tyre's outer edge** beyond the track width, checked on **every 60 Hz physics step**. Kerbs count as off-track.
- Tyre outer edges, in the car frame (origin rear axle centre, +forward, +right): rear `(0, ±0.95)`, front `(3.4, ±0.90)`.
- Reward per decision = metres of progress (`StepInfo.distance` delta); leaving the track adds **−50** and terminates.
- Agent acts at 15 Hz; each action is held for **4** World steps (`DT = 1/60`).
- Training episode time limit: **150 s** of sim time → truncation, not termination.
- ~**10%** of training episodes start from standstill at the start line; the rest are random starts.
- Discount γ = **0.99**. Benchmark lap: **104.797 s** (1:44.797).
- Runs go in `runs/<name>/` (git-ignored); the best checkpoint is `runs/<name>/best.zip`.
- Done means the tools work plus one overnight-scale training run; report the best clean flying lap reached.

## Review Focus

1. **Random start just before the line** (s within a few metres of 5887): the partial first lap must not count as flying, and the next full lap must. → test in Task 2.
2. **Car reversing over the line at a random start**: must not add laps (existing high-water rule must still hold with the new offset). → test in Task 2.
3. **Wheel check in the tightest corner** (largest |curvature| on Silverstone): the exact projection must not jump to the wrong part of the track (e.g. where two parts of the circuit run close). → test in Task 1.
4. **Policy that crashes during the out-lap**: hotlap returns a failed result instead of hanging or raising; the viewer shows the crash instead of freezing. → tests in Task 5 and Task 7.
5. **Checkpoint trained with an older observation layout**: loading a model whose observation shape doesn't match must fail with a clear message, not a numpy broadcast error. → test in Task 5.

---

### Task 1: Wheel-on-track check in World

**Files:**
- Modify: `selfdrive/sim/car.py` (add tyre geometry to `CarParams`)
- Modify: `selfdrive/sim/track.py` (narrow-window projection)
- Modify: `selfdrive/sim/world.py` (`StepInfo.wheels_on_road`)
- Test: `tests/test_world.py`, `tests/test_track.py`

**Interfaces:**
- Produces:
  - New `CarParams` fields: `rear_tyre_outer: float = 0.95`, `front_tyre_outer: float = 0.90` (m from the car's centreline). The front axle is `wheelbase` ahead of the rear.
  - `Car.wheel_points() -> list[tuple[float, float]]`: world (x, z) of the 4 tyre outer edges, order `[rear-left, rear-right, front-left, front-right]`. Right vector of yaw is `(cos yaw, -sin yaw)`, forward `(sin yaw, cos yaw)`.
  - `Track.project_near(x, z, index: int, back: int = 4, ahead: int = 8) -> Projection`: windowed search only, no fallback.
  - `StepInfo.wheels_on_road: bool` — all 4 tyre edges on road. Computed in `World._info` by projecting each wheel point with `project_near` around the car's projection index (front wheels: `index` + 0..8 ahead suffices since the front axle is 3.4 m ahead on a 1 m-spaced line).
  - `World.wheels_on_road() -> bool` (same check, callable without stepping).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_world.py
def test_wheels_on_road_on_centreline():
    assert World().info().wheels_on_road

def test_wheel_over_edge_while_reference_point_still_on():
    w = World()
    p = w.track.project(*w.track.start_pose()[:2])
    x, z, yaw = w.track.start_pose()
    # Put the car's centre 0.5 m inside the right edge: rear-right tyre (0.95 m) is over.
    nx, nz = w.track.right_normals[0]
    off = p.width_right - 0.5
    w.reset(pose=(x + nx * off, z + nz * off, yaw))
    info = w.info()
    assert info.on_road and not info.wheels_on_road

def test_wheels_just_inside_edge_are_on():
    w = World()
    p = w.track.project(*w.track.start_pose()[:2])
    x, z, yaw = w.track.start_pose()
    nx, nz = w.track.right_normals[0]
    off = p.width_right - 1.0
    w.reset(pose=(x + nx * off, z + nz * off, yaw))
    assert w.info().wheels_on_road

def test_wheel_check_matches_full_projection_in_tightest_corner():
    w = World()
    k = w.track.curvature(11)
    i = int(np.argmax(np.abs(k)))
    x, z = w.track.points[i]
    yaw = w.track.heading_at(w.track.cum_length[i])
    for lat in np.linspace(-w.track.width_left[i] + 1.0, w.track.width_right[i] - 1.0, 9):
        nx, nz = w.track.right_normals[i]
        w.reset(pose=(x + nx * lat, z + nz * lat, yaw))
        exact = all(w.track.is_on_road(px, pz) for px, pz in w.car.wheel_points())
        assert w.info().wheels_on_road == exact
```

```python
# tests/test_track.py
def test_project_near_agrees_with_full_projection_near_hint():
    t = Track.silverstone()
    for i in range(0, len(t.points), 97):
        x, z = t.points[i] + t.right_normals[i] * 2.0
        assert t.project_near(x, z, i).s == pytest.approx(t.project(x, z).s, abs=1e-6)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_world.py tests/test_track.py -k "wheel or project_near" -v`
Expected: FAIL (`reset()` has no `pose`, no `wheels_on_road`, no `project_near`). Task 1 needs `reset(pose=...)`, so add its signature here (see Task 2 Interfaces); Task 2 adds speed and lap counting.

- [ ] **Step 3: Implement** the `CarParams` fields, `Car.wheel_points`, `Track.project_near` (reuse `_nearest_in_range` + `_projection`), `World.reset(pose=None)` placing the car at `pose` instead of `start_pose()`, and `wheels_on_road` in `StepInfo`/`World`.

- [ ] **Step 4: Run the whole suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Check speed**

Run: `uv run python -c "import time;from selfdrive.sim.world import World;w=World();n=60000;t=time.perf_counter();[w.step(0.3,0.0) for _ in range(n)];print(n/(time.perf_counter()-t))"`
Expected: ≥ 50k steps/s (was ~137k; 4 extra narrow projections per step). Record the number in the commit message.

- [ ] **Step 6: Commit** — `git commit -m "World: wheel-on-track check (all four tyre edges, every step)"`

---

### Task 2: Arbitrary starts and line-based lap counting

**Files:**
- Modify: `selfdrive/sim/world.py`
- Test: `tests/test_world.py`

**Interfaces:**
- Produces: `World.reset(pose: tuple[float, float, float] | None = None, speed: float = 0.0) -> StepInfo`. With `pose=None` it behaves exactly as now. `StepInfo.distance` stays "net distance since reset". Laps count crossings of the start/finish line: internally laps = `floor((s_start + distance) / length)` where `s_start` is the reset projection's `s`; the interpolated crossing uses the same offset. The first lap after any reset is never "flying" (unchanged rule).

- [ ] **Step 1: Write the failing tests**

```python
def _start_at(w, s, speed):
    i = int(s) % len(w.track.points)
    x, z = w.track.points[i]
    return w.reset(pose=(x, z, w.track.heading_at(s)), speed=speed)

def test_reset_with_speed():
    w = World()
    info = _start_at(w, 1000.0, 40.0)
    assert info.speed == 40.0 and info.lap == 0

def test_random_start_counts_lap_at_the_line():
    w = World()
    _start_at(w, w.track.length - 30.0, 30.0)   # 30 m before the line
    for _ in range(90):                          # 1.5 s at ~30 m/s: crosses it
        info = w.step(0.2, 0.0)
    assert info.lap == 1
    assert info.best_lap_time is None            # partial first lap isn't flying

def test_reversing_over_line_after_random_start_adds_no_lap():
    w = World()
    _start_at(w, 2.0, 0.0)                       # 2 m past the line
    for _ in range(240):
        info = w.step(-1.0, 0.0)                 # reverse back over it
    assert info.lap == 0
```

- [ ] **Step 2:** Run `uv run pytest tests/test_world.py -k "random_start or reset_with_speed or reversing_over_line_after" -v` → FAIL.
- [ ] **Step 3:** Implement the offset and `speed` (sets `CarState.speed`; steer and g stay 0).
- [ ] **Step 4:** `uv run pytest -q` → all pass.
- [ ] **Step 5: Commit** — `git commit -m "World: start anywhere at any speed; laps count at the start/finish line"`

---

### Task 3: Dependencies and observations

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `.gitignore` (add `runs/`)
- Create: `selfdrive/rl/__init__.py`, `selfdrive/rl/observation.py`
- Test: `tests/test_observation.py`

**Interfaces:**
- Produces:
  - `LOOKAHEAD_M: tuple[float, ...] = (5, 10, 15, 25, 35, 50, 65, 80, 100, 125, 150, 175, 200, 225, 250)`
  - `OBS_SIZE: int = 6 + 3 * len(LOOKAHEAD_M)` (= 51)
  - `class Observer: __init__(self, track: Track)`; `__call__(self, world: World) -> np.ndarray` (float32, shape `(OBS_SIZE,)`).
  - Layout: `[speed/90, steer/max_steer, lateral/((wl+wr)/2), heading_error/pi, left_margin/10, right_margin/10]` then for each lookahead distance `[curvature*15, width_left/10, width_right/10]`. Margins = distance from the outermost tyre edge on that side to that side's edge (negative when over). Curvature from `track.curvature(11)`, precomputed per point once; lookahead index = `(proj.index + round(d)) % n` (1 m spacing).

- [ ] **Step 1:** `uv add gymnasium stable-baselines3 matplotlib tensorboard`; add `runs/` to `.gitignore`.
- [ ] **Step 2: Write failing tests**

```python
def test_shape_and_dtype():
    w = World(); obs = Observer(w.track)(w)
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32

def test_values_stay_roughly_in_unit_range_over_a_lap():
    # drive the centre line with a simple follower; every value within [-3, 3]
    ...

def test_lookahead_sees_a_bend_before_the_car_reaches_it():
    # place the car 100 m before Silverstone's tightest corner: the curvature
    # entry at 100 m exceeds the one at 5 m in magnitude
    ...

def test_margins_go_negative_when_a_wheel_is_over():
    # same placement as Task 1's over-the-edge test: right margin < 0, left > 0
    ...
```

(Write the elided bodies with the placement helpers from Tasks 1–2; the centre-line follower is `steer = clip(-2*heading_error - 0.3*lateral, -1, 1)`, `throttle = 0.4`.)

- [ ] **Step 3:** Run `uv run pytest tests/test_observation.py -v` → FAIL. Implement `Observer`. Run again → PASS.
- [ ] **Step 4:** `uv run pytest -q` → all pass. Commit: `git commit -m "RL: dependencies and observation vector"`

---

### Task 4: DriveEnv

**Files:**
- Create: `selfdrive/rl/env.py`
- Test: `tests/test_env.py`

**Interfaces:**
- Consumes: `World.reset(pose, speed)`, `StepInfo.wheels_on_road`, `Observer`, `estimate_lap(track).speeds`.
- Produces: `class DriveEnv(gym.Env)`:
  - `__init__(self, track: Track | None = None, max_time: float = 150.0, crash_penalty: float = 50.0, action_repeat: int = 4, standstill_share: float = 0.1)`
  - `action_space = Box(-1, 1, (2,), float32)` = `[throttle, steer]`; `observation_space = Box(-inf, inf, (OBS_SIZE,), float32)`.
  - `reset(seed=None, options=None)`; `options={"start": "line"}` forces standstill at the start line (the hotlap). Otherwise: with prob `standstill_share` the line start, else random `s`, lateral uniform within `[-wl + 1.5, wr - 1.5]`, heading = road heading + U(−0.05, 0.05) rad, speed = U(0.5, 1.0) × estimator speed at that point; resample until `wheels_on_road`.
  - `step(action)`: up to `action_repeat` World steps; stop early on the first step where `not wheels_on_road`. Reward = distance gained − (`crash_penalty` if crashed). `terminated` = crashed; `truncated` = `world.time >= max_time`. `info` = `{"lap_times": list[float], "crashed": bool}`.
  - `self.world`, `self.observer` public (the driver and hotlap reuse them).

- [ ] **Step 1: Write failing tests**

```python
def test_check_env():
    from gymnasium.utils.env_checker import check_env
    check_env(DriveEnv())

def test_reward_is_progress_in_metres():
    env = DriveEnv(); env.reset(seed=0, options={"start": "line"})
    d0 = env.world.info().distance
    _, r, *_ = env.step(np.array([1.0, 0.0], np.float32))
    assert r == pytest.approx(env.world.info().distance - d0)

def test_reverse_gives_negative_reward():  # start at line, brake/reverse for 2 s, reward < 0 on the last step
    ...

def test_terminates_with_penalty_when_a_wheel_leaves():
    # line start, full throttle, steer hard right until terminated (≤ 200 decisions).
    # Assert: terminated, reward < -40, info["crashed"],
    # not env.world.info().wheels_on_road, and env.world.info().on_road is True
    # (it stopped at the first wheel over, before the reference point left).
    ...

def test_random_starts_have_all_wheels_on():
    env = DriveEnv()
    for seed in range(200):
        env.reset(seed=seed)
        assert env.world.info().wheels_on_road

def test_truncates_at_time_limit_not_terminates():
    env = DriveEnv(max_time=2.0); env.reset(seed=0, options={"start": "line"})
    for _ in range(40):
        *_, term, trunc, _ = env.step(np.array([0.0, 0.0], np.float32))
        if term or trunc: break
    assert trunc and not term

def test_env_throughput():
    # 3000 decisions with a centre-line follower; agent decisions/s ≥ 0.5 × (World steps/s ÷ 4)
    # measured in the same test. Print both numbers.
    ...
```

- [ ] **Step 2:** `uv run pytest tests/test_env.py -v` → FAIL. Implement. → PASS.
- [ ] **Step 3:** `uv run pytest -q` → all pass. Commit: `git commit -m "RL: DriveEnv (progress reward, off-track termination, random starts)"`

---

### Task 5: AgentDriver and the hotlap

**Files:**
- Create: `selfdrive/rl/driver.py`, `selfdrive/rl/hotlap.py`
- Test: `tests/test_hotlap.py`

**Interfaces:**
- Consumes: `DriveEnv` constants (`action_repeat`), `Observer`, `World`.
- Produces:
  - `Policy = Callable[[np.ndarray], np.ndarray]` (obs → `[throttle, steer]`).
  - `load_policy(path: str | Path) -> Policy`: `PPO.load(path, device="cpu")`, deterministic `predict`. Raises `ValueError("checkpoint expects observations of shape …, this code produces (51,)")` when the saved observation space differs from `OBS_SIZE`.
  - `class AgentDriver: __init__(self, world: World, policy: Policy, action_repeat: int = 4)`; `step() -> StepInfo` advances **one** physics step, asking the policy for a new action every `action_repeat` steps (first call asks). `crashed: bool` latches when `wheels_on_road` is False.
  - `drive_out_lap(driver: AgentDriver, max_time: float = 200.0) -> bool`: steps until `info.lap >= 1`; returns False on crash or timeout.
  - `@dataclass HotlapResult: lap_time: float | None; crashed: bool; xs, zs, speeds: np.ndarray` (one sample per physics step of the flying lap only).
  - `run_hotlap(policy: Policy, track: Track | None = None, max_time: float = 400.0) -> HotlapResult`: fresh World, `reset()` at the line, `drive_out_lap`, then record until `info.lap >= 2`; `lap_time = info.last_lap_time`.

- [ ] **Step 1: Write failing tests**

```python
def follower(obs):  # centre-line follower on the observation layout
    return np.array([0.35, np.clip(-6 * obs[3] - 1.5 * obs[2], -1, 1)], np.float32)

def test_driver_matches_env_exactly():
    env = DriveEnv(); obs, _ = env.reset(options={"start": "line"})
    for _ in range(300): obs, *_ = env.step(follower(obs))
    w = World(); d = AgentDriver(w, follower)
    for _ in range(300 * 4): d.step()
    assert (w.car.state.x, w.car.state.z) == (env.world.car.state.x, env.world.car.state.z)

def test_hotlap_with_follower_is_deterministic_and_clean():
    a, b = run_hotlap(follower), run_hotlap(follower)
    assert not a.crashed and a.lap_time == b.lap_time
    assert a.lap_time > 104.797           # a slow follower can't beat the benchmark
    assert len(a.xs) == pytest.approx(a.lap_time * 60, abs=2)

def test_hotlap_crash_in_out_lap_returns_failed_result():
    r = run_hotlap(lambda o: np.array([1.0, 1.0], np.float32))
    assert r.crashed and r.lap_time is None

def test_load_policy_rejects_wrong_observation_shape(tmp_path):
    # save a PPO on a Box((10,)) dummy env, load_policy → ValueError mentioning "shape"
    ...
```

(Tune `follower`'s throttle until its hotlap is clean; it only needs to be slow and safe.)

- [ ] **Step 2:** `uv run pytest tests/test_hotlap.py -v` → FAIL. Implement. → PASS. Make `DriveEnv.step` and `AgentDriver` share one helper for "ask policy, hold for N steps, stop on wheel off" if that's what keeps `test_driver_matches_env_exactly` honest.
- [ ] **Step 3:** `uv run pytest -q`. Commit: `git commit -m "RL: AgentDriver and hotlap runner shared by eval and viewer"`

---

### Task 6: Training and evaluation scripts

**Files:**
- Create: `selfdrive/rl/train.py`, `selfdrive/rl/evaluate.py`, `selfdrive/rl/plot.py`
- Test: `tests/test_train_smoke.py`, `tests/test_plot.py`

**Interfaces:**
- Consumes: `DriveEnv`, `run_hotlap`, `load_policy`, `HotlapResult`.
- Produces:
  - `uv run python -m selfdrive.rl.train --name NAME [--steps 30_000_000] [--envs 8] [--eval-every 500_000]`: `SubprocVecEnv` of `DriveEnv`, `PPO("MlpPolicy", gamma=0.99, n_steps=2048, batch_size=4096, tensorboard_log=runs/NAME/tb, device="cpu")`; `HotlapCallback` every `eval-every` timesteps runs `run_hotlap` on the current policy (deterministic), logs `hotlap/lap_time` (or `hotlap/crashed=1`) to TensorBoard and prints it; saves `runs/NAME/best.zip` on a new fastest clean lap, `runs/NAME/latest.zip` every eval. Refuses to overwrite an existing `runs/NAME/` unless `--resume`.
  - `plot_racing_line(track: Track, result: HotlapResult, out: Path, benchmark: float = 104.797) -> None`: track as grey band with edges (`render.geometry.edges` is numpy-only — import from there only if it doesn't pull Ursina; else compute edges inline), path coloured by speed in km/h with a colour bar, centre line faint dashed, equal axes, title `"Hotlap 1:4x.xxx   (centre line 1:44.797)"` or `"Hotlap: crashed"`.
  - `uv run python -m selfdrive.rl.evaluate CHECKPOINT [--out PATH]`: run hotlap, print lap time, write PNG (default next to the checkpoint, `<stem>_line.png`).

- [ ] **Step 1: Write failing tests**

```python
def test_training_smoke(tmp_path):
    # train.main(["--name", "smoke", "--steps", "4096", "--envs", "2", "--eval-every", "2048", "--runs-dir", str(tmp_path)])
    # → tmp_path/"smoke"/"latest.zip" exists and load_policy accepts it
    ...

def test_plot_writes_png(tmp_path):
    r = run_hotlap(follower)  # import follower from tests.test_hotlap
    plot_racing_line(Track.silverstone(), r, tmp_path / "line.png")
    assert (tmp_path / "line.png").stat().st_size > 10_000
```

(`--runs-dir` defaults to `runs`; it exists for the test.)

- [ ] **Step 2:** Run → FAIL. Implement. → PASS. `uv run pytest -q`.
- [ ] **Step 3:** Look at the follower's PNG (`uv run python -c` producing it into the scratchpad) and check it by eye: track to scale, line coloured, title right.
- [ ] **Step 4: Commit** — `git commit -m "RL: PPO training with hotlap evaluation; racing-line PNG"`

---

### Task 7: Agent mode and on-board camera in the renderer

**Files:**
- Modify: `selfdrive/render/app.py`, `selfdrive/__main__.py`, `README.md`
- Test: `tests/test_render_geometry.py` (camera pose is pure maths)

**Interfaces:**
- Consumes: `load_policy`, `AgentDriver`, `drive_out_lap`.
- Produces:
  - `uv run python -m selfdrive [--agent CHECKPOINT]` (argparse in `__main__.py`; `main(agent: str | None = None)`).
  - Camera modes cycle with C: chase → top-down → on-board. Agent mode starts on-board; keyboard mode starts on chase as now.
  - `onboard_camera(x, z, yaw) -> tuple[Vec3-like position, look-at]` as a pure function in `render/geometry.py` returning plain tuples: eye at 1.55 m forward of the rear axle, 0.95 m up; look-at 30 m ahead, 0.6 m up.
  - Agent mode: before the window's first frame, `drive_out_lap` runs off-screen. If it fails, the window opens showing the car where it crashed with HUD line `OUT-LAP FAILED`. Otherwise each frame advances `AgentDriver.step()` via the existing accumulator (real time). Driving stops when the driver crashes (HUD `OFF TRACK — hotlap failed`) or when the flying lap ends, and the HUD keeps `HOTLAP 1:4x.xxx`. R restarts the hotlap (re-runs the out-lap). Keyboard controls are ignored in agent mode, except C, R, Esc.
  - HUD shows `wheels on/OFF` in both modes.

- [ ] **Step 1: Write failing test**

```python
def test_onboard_camera_sits_in_cockpit_and_looks_ahead():
    pos, look = onboard_camera(0.0, 0.0, 0.0)
    assert pos == pytest.approx((0.0, 0.95, 1.55))
    assert look == pytest.approx((0.0, 0.6, 31.55))
    pos, _ = onboard_camera(0.0, 0.0, math.pi / 2)  # facing +x
    assert pos[0] == pytest.approx(1.55) and pos[2] == pytest.approx(0.0, abs=1e-9)
```

- [ ] **Step 2:** Run → FAIL. Implement the function, then the renderer changes. → PASS; `uv run pytest -q`.
- [ ] **Step 3: Manual check:** save a tiny PPO checkpoint (as in the training smoke test) into the scratchpad and run `uv run python -m selfdrive --agent <that path>`. Check: window opens with the car already moving at the line (or `OUT-LAP FAILED` for an untrained policy — both prove the path works), on-board camera inside the cockpit looking forward over the nose, C cycles all three cameras, R restarts, keyboard mode unchanged without `--agent`. Adjust the eye position if the helmet blocks the view.
- [ ] **Step 4:** README: new "Train an agent" section (train, evaluate, watch commands; where runs go; TensorBoard command). Update the "Now/Next" line.
- [ ] **Step 5: Commit** — `git commit -m "Renderer: agent hotlap mode with on-board camera"`

---

### Task 8: The training run

**Files:** none committed except the README result line and a PNG.

- [ ] **Step 1:** Short pilot: `uv run python -m selfdrive.rl.train --name pilot --steps 2_000_000`. Check TensorBoard: episode reward rising, hotlap evaluations running. Note decisions/s. If reward stays flat near zero (crawling) or episodes stay very short (constant crashes), adjust `crash_penalty` (try 20 / 100) and rerun the pilot — at most three pilots.
- [ ] **Step 2:** Overnight run (run in background): `uv run python -m selfdrive.rl.train --name silverstone-1 --steps <fits ~8 h at the measured rate>`.
- [ ] **Step 3:** `uv run python -m selfdrive.rl.evaluate runs/silverstone-1/best.zip --out docs/img/silverstone-1-line.png`; watch `uv run python -m selfdrive --agent runs/silverstone-1/best.zip`.
- [ ] **Step 4:** Add the best clean flying lap (or "no clean lap") and the PNG to the README. Commit: `git commit -m "First PPO run on Silverstone: best hotlap <time>"`. Report the time against 1:44.797 to the user.
