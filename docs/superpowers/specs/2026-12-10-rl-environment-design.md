# RL environment, PPO training and hotlap viewing: design

## Intent
Train a reinforcement-learning agent that drives our F1 car round Silverstone,
finds its own racing line and sets the fastest clean lap it can. The target is
the centre-line benchmark from `sim/laptime.py`, **1:44.797**: the agent wins
by beating it, using the track's width the way a driver would. We're not
trying to match real F1 times (2026 British GP pole was 1:28.1); the car model
isn't built for that.

The user wants to *see* the result in two ways: a bird's-eye picture of the
racing line, and an on-board view of the agent driving a full hotlap.

## Goals
- A Gymnasium environment, `DriveEnv`, wrapping `World`, independent of the
  learning algorithm.
- A training script using Stable-Baselines3 PPO with parallel environments.
- An evaluation script that drives one hotlap with a trained agent and saves
  a bird's-eye PNG of the line, coloured by speed.
- An "agent drives" mode in the existing Ursina renderer, with a new on-board
  (cockpit) camera, showing a full flying lap in real time.
- One serious training run (overnight-scale) with the finished tools, and a
  report of the best clean flying lap it reached.

**Done means the tools work** (decided). Beating 1:44.797 is the aim, not the
finish line: if the first run falls short, report the best time and stop.
Open-ended tuning and a SAC script are later work.

## Non-goals
- Matching real F1 lap times.
- Changing the car physics or the grass model (see "Leaving the track").
- Image-based observations (camera pixels). The agent senses numbers.
- Saving the hotlap as a video file. Possible later.
- SAC or other algorithms. The environment must make switching easy, but
  only PPO gets a training script now.

## Anti-goals
- **Laps that cut the track.** The agent must never be rewarded for a lap
  where any wheel left the track. A fast time that comes from cutting is a
  failure even if the number looks good.
- An environment so slow that training takes days. The physics runs at
  ~137k World steps/s; the wrapper shouldn't throw most of that away.
- Training-only shortcuts that leak into the viewer: the hotlap the user
  watches must be the same policy and physics that set the time.

## Constraints
- `World.step(throttle, steer, dt)` at 60 Hz is the seam (`selfdrive/sim/world.py`).
  It has no rendering dependency and must keep it.
- `World.reset()` always puts the car at the start line, stopped, and lap
  counting assumes that: `lap = floor(distance / length)` with `distance`
  measured from the reset point. Random starts need a different start pose
  *and* lap counting that triggers on the start/finish line, not on a full
  lap's distance from wherever the car started.
- `World.on_road` (and the grass physics) test only the car's reference
  point. The car state `(x, z)` is the **rear axle centre** (kinematic
  bicycle model; see `render/f1car.py`: origin at the rear axle, front axle
  3.4 m ahead).
- Car size (from `render/f1car.py`): wheel centres ±0.75 m from the
  centreline; rear tyres 0.40 m wide (outer edge 0.95 m), front tyres 0.30 m
  (outer edge 0.90 m); front axle at +3.4 m.
- The machine has 15 CPU cores; training is CPU-only.
- New dependencies: `gymnasium`, `stable-baselines3` (brings PyTorch),
  `matplotlib`.

## Approaches considered
1. **SB3 PPO with ~8 parallel environments (chosen by the user).** The most
   forgiving algorithm: usually works near its defaults and uses many cores.
   Needs a lot of experience, likely tens of millions of agent decisions:
   hours, maybe overnight.
2. SB3 SAC with a single environment. Far more sample-efficient and has the
   best racing record (Sony's GT Sophy used a SAC variant), but each step is
   slower, it barely uses parallel cores, and it's more sensitive to
   settings. Kept as the fallback if PPO stalls; the environment stays
   algorithm-agnostic so switching is a few lines.
3. Rewriting the physics as vectorised numpy/JAX to run thousands of cars at
   once. Much faster training, but it means rebuilding the `World` we just
   finished and tested. Dropped.

## Design

### Leaving the track (decided)
The episode **ends the moment any wheel crosses the track edge**. "Wheel" is
the outer edge of each of the four tyres, computed each step from the car's
lateral offset, its angle to the road and the car geometry above, against
the track widths at those points. (Projecting each wheel point onto the
centre line is exact; using the car's own projection plus heading error is a
cheaper approximation. Builder's choice, as long as a test pins it within a
few cm of exact on straights and in Silverstone's tightest corner.)

The check runs on **every 60 Hz physics step**, not once per decision, so an
excursion inside a held action still ends the episode (my call). The red and
white kerbs the renderer draws sit *outside* the track widths, so touching a
kerb counts as leaving the track (my call: it's where the physics' grass
starts too).

The grass physics stays as it is (reference point only): in training the
episode ends before a wheel's excursion could matter. The wheel check is
exposed so the renderer HUD can show it too.

### Reward (decided)
Per agent decision (4 physics steps):
- **reward = metres of progress along the centre line** during those steps
  (`StepInfo.distance` difference; negative if the car goes backwards);
- **on leaving the track: a fixed penalty (starting value −50)**, and the
  episode terminates.

Why this gives a fast lap: a lap is always worth the same 5,887 m in total,
but PPO discounts the future (γ = 0.99 at 15 Hz: a reward 1 s away counts
0.86, 5 s away ~0.5), so the agent maximises progress *as soon as possible*,
i.e. drives as fast as it can without leaving the track. Measuring along the
centre line means a shorter line through a corner earns the same metres in
less time: that's what rewards the racing line.

The penalty size is the main thing to tune if the agent learns to crawl
round safely or, the opposite, keeps crashing. Builder may scale the reward
(e.g. divide by 10) for PPO's sake; that's equivalent.

### Episodes and starts (proposed by me, accepted)
- **Random starts:** a random point on the lap, a random lateral position
  that keeps all wheels on the track with some margin, heading along the
  road (small random error), and a speed drawn from a fraction of the
  lap-time estimator's speed profile at that point (`estimate_lap(...).speeds`).
  A share of episodes (my call: ~10%) start from standstill **at the start
  line**, because the hotlap begins there.
- **Termination:** a wheel off the track.
- **Truncation:** a time limit long enough for at least one full flying lap
  from any start, e.g. 150 s of sim time (2,250 decisions). Truncation, not
  termination, so PPO bootstraps the value instead of treating the limit as a
  crash.

### Observations (proposed by me, accepted)
All scaled to roughly [−1, 1] inside the environment (no `VecNormalize`, so
the viewer and evaluation don't need saved statistics; my call):
- speed;
- current front-wheel steering angle;
- lateral offset from the centre line, relative to the track's width there;
- heading error (angle to the road);
- distance from the outermost wheel on each side to that side's edge;
- at ~15 points ahead, spaced more densely near the car and out to roughly
  250 m (enough to see a braking zone at 300 km/h): the road's signed
  curvature and the left/right track widths. Curvature and widths are
  precomputed per centre-line metre once, so this is an array lookup.

Builder decides exact spacing and scaling.

### Actions (decided)
Continuous `[throttle, steer]`, each in [−1, 1], passed straight to
`World.step`. No keyboard steering assist: the agent has full authority.

### Agent rate (decided)
The agent acts at 15 Hz; each action is held for 4 World steps at 60 Hz.

### Training (decided: PPO)
- SB3 PPO, `MlpPolicy`, ~8 subprocess environments. Hyperparameters start
  near SB3 defaults with γ = 0.99; the builder tunes from there.
- Runs go in `runs/<name>/` (git-ignored): checkpoints, logs, and
  `best.zip`.
- **Periodic hotlap evaluation during training**: every so often, run the
  deterministic policy (mean action) on the same hotlap as below and log
  the flying lap time (or "crashed"). `best.zip` is the checkpoint with the
  fastest clean flying lap so far. This is how the user watches progress
  towards 1:44.8.
- Training logs readable during a run (TensorBoard or similar; builder's
  call).

### The hotlap (decided, details my call)
Shared by evaluation, the PNG and the viewer so they all show one lap:
1. Reset at the start line, stopped.
2. The deterministic policy drives an **out-lap** to the line. Like real
   qualifying, it's untimed and never shown: the user sees the car crossing
   the line already at full speed (decided: out-lap kept rather than placing
   the car before the last corner at a chosen speed, so the agent's own
   driving sets its speed over the line).
3. The **flying lap** is timed from that crossing to the next (World's
   interpolated lap timing).
4. If any wheel leaves the track at any point, the hotlap failed.

### Bird's-eye picture (decided, details my call)
`evaluate` script: load a checkpoint, run the hotlap, save a PNG with
matplotlib:
- the track drawn to scale as a grey band with its edges;
- the flying lap's path coloured by speed (with a colour bar);
- the centre line faint and dashed for comparison;
- the title gives the agent's lap time and the 1:44.797 benchmark.

It can be run on any checkpoint to watch the line improve over training.

### On-board hotlap in the renderer (decided, details my call)
- `uv run python -m selfdrive --agent runs/<name>/best.zip` starts the
  renderer with the policy driving instead of the keyboard.
- The out-lap runs **off-screen**, as fast as the sim allows (about a
  second). The window shows the car as it crosses the line at speed, and the
  flying lap plays in **real time**: the policy acts every 4 World steps,
  driven by the existing fixed-timestep accumulator.
- A new **on-board camera** at the driver's eye (helmet at ~0.74 m up,
  ~1.7 m ahead of the rear axle, in `f1car.py`), looking down the track over
  the nose. It's the default in agent mode and joins chase and top-down in
  the C-key cycle.
- The HUD shows what it shows now, plus a wheels-on-track indicator. At the
  end of the lap the time stays on screen.
- Keyboard driving without `--agent` keeps working as now.

### Tests (builder's plan, must cover)
- Gymnasium's `check_env` passes.
- Reward equals metres of progress per decision; it's negative when
  reversing.
- Episode terminates when a wheel crosses either edge, even while the
  reference point is still on the track, and not before.
- Random starts always have all four wheels on the track.
- Lap counting with a random start: the first crossing of the start/finish
  line starts a lap; a full flying lap is timed line to line.
- The hotlap function with a scripted driver (e.g. a simple centre-line
  follower) gives a deterministic result.
- Environment throughput measured; the target (my call) is at least half
  the raw World rate per process in agent steps' worth of physics, i.e. the
  wrapper costs no more than the physics it wraps.

## Left to the builder
- Exact observation spacing, scaling and count.
- PPO hyperparameters, number of environments, training length.
- Where the new code lives (e.g. `selfdrive/rl/`), script entry points.
- How World supports arbitrary starts and line-based lap counting, as long
  as existing World behaviour and tests stay as they are for `reset()`.
- Penalty value tuning, reward scale.
- Logging tool.

## As built (2026-12-10)

- Crash penalty is 300. Pilot runs at 50 and 100 never learned to brake; 300
  gave clean laps from about 2.5M steps.
- Reward normalisation is training-only: `VecNormalize(norm_obs=False,
  norm_reward=True)`. Observations stay raw, so inference needs no saved
  statistics. `VecMonitor` supplies episode stats.
- `--crash-penalty` is recorded (resolved) in `config.json`; `--resume` reads
  it back and refuses a conflicting explicit value.
- First run, `silverstone-1`: 150M steps, best hotlap 1:29.071.
