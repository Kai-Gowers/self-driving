# F1 car: dimensions, performance and grip — design

## Intent
The car is currently a hatchback (2.6 m wheelbase, 108 km/h top speed, no
grip limit). Before the RL step, make it an F1 car: the look, the real
dimensions, F1 performance, and a grip limit. The grip limit is what makes a
racing line exist. Without it the car could take any corner at any speed
(about 17 g at 330 km/h). The project goal is unchanged: an RL car learns the
racing line on Silverstone and sets the fastest lap *our* car can manage.

## Goals
- Real F1 size (2026 rules): wheelbase 3.4 m, overall width 1.9 m, mass
  ~800 kg (768 kg minimum plus some fuel).
- F1 performance: top speed around 330–340 km/h, set by power and drag rather
  than a hard cap; F1-like acceleration and ~5 g braking at speed.
- A grip limit that grows with speed (downforce): about 2 g in slow corners
  and 4–5 g in fast ones. Braking and cornering share one grip budget.
  Turning in too fast makes the car run wide (understeer).
- A generic open-wheel F1-style car model in the renderer, at true scale.
- A lap at Silverstone that, driven well, lands in a believable F1 range.
  It's a sanity check, not a target: the 2026 British GP pole was 1:28.1.
  It's measured by a lap-time estimator (see Tests).

## Non-goals
- A full tyre model: sideways slip, oversteer, spins, tyre temperature or
  wear (approach 2 below, possibly later).
- Active aero, energy deployment or fuel burn, gears, weight transfer,
  elevation, DRS.
- Any real team's livery, logos or exact car shape.
- The RL environment.

## Anti-goals
- A car that corners beyond its grip: the old model's free 17 g.
- A sim too slow to train on. It now runs at ~130k steps/s on track; keep
  it in that range.
- A car a person can't drive with the keyboard.

## Approaches considered
1. **Grip cap on the kinematic bicycle model (chosen).** Keep the current
   model, in which heading follows the wheels, but cap the lateral
   acceleration at what the tyres can give at this speed. Past the cap the
   car turns less than the steering asks, so it runs wide. Braking and
   driving share the same grip circle. It's simple, fast and deterministic,
   which suits RL. It can't oversteer or spin.
2. Dynamic bicycle model with a tyre-slip model: slides and spins, the most
   realistic. It needs sub-stepping at speed (3–5× slower), real tuning to
   be drivable, and RL learns slower on a car that can spin. It could come
   later without touching the track, timing or renderer.
3. Point mass on a grip budget, as in lap-time optimisers: steering stops
   meaning anything, so it doesn't suit a car driven with a wheel.

## Design

### Reference numbers (2026 F1)
- Wheelbase max 3.4 m, width max 1.9 m, minimum mass 768 kg (FIA 2026
  technical regulations, as reported by formula1.com / FIA).
- 2026 British GP: pole 1:28.111 (average 240.7 km/h); highest qualifying
  speed trap 317.9 km/h (FIA timing).
- Power ~750 kW (about 400 kW combustion + 350 kW electric).

### Car parameters (starting values; tune within the checks below)
| Parameter | Value | Notes |
| --- | --- | --- |
| `wheelbase` | 3.4 m | 2026 maximum |
| `mass` | 800 kg | 768 kg minimum + fuel |
| `power` | 550–750 kW | effective at the wheels; tune with `cda` so the acceleration and top-speed checks pass (750 kW is the peak at the engine, before losses) |
| `cda` | ~0.9–1.45 m² | drag area: top speed ≈ (2·P/(ρ·CdA))^(1/3), target 330–350 km/h |
| `cla` | ~3–4.5 m² | downforce area; tune so fast-corner grip reaches F1 levels (below) |
| `mu` | ~1.9–2.0 | tyre friction coefficient; low-speed grip ≥ 2 g |
| `traction` | ~0.5–0.6 | share of the grip budget the driven rear wheels can use to accelerate |
| `rho` | 1.225 kg/m³ | air density |
| `max_steer` | 20° | front wheel angle at full lock |
| `steer_rate` | 140°/s | as now |
| `rolling_resistance` | 0.15 m/s² | small |
| `max_reverse_speed` | 3 m/s | |

Remove `max_accel`, `brake_decel`, `max_speed`, `drag` and
`steer_speed_falloff`. They're replaced by the physics below.

### Physics per step (`Car.step(throttle, steer, dt, grip=1.0)`)
1. **Grip available:** `a_grip = grip · mu · (g + 0.5·rho·cla·v² / mass)`.
   `grip` is a surface multiplier passed by `World` (1.0 on track, 0.5 on
   grass).
2. **Steering:** wheel angle rate-limited toward `steer · max_steer` as now,
   with no speed falloff in the physics (see Controls for keyboard
   assistance).
3. **Demands:** the wheels ask for yaw rate `ω = v·tan(δ)/L`, so lateral
   demand is `a_lat = v·ω`. The pedals ask for longitudinal acceleration:
   - Throttle > 0: `throttle · min(power/(mass·max(v, 1)), traction·a_grip)`.
     It's power-limited at speed and traction-limited at low speed; only the
     rear wheels drive.
   - Throttle < 0 while moving forward: braking, `throttle · a_grip`.
     Braking stops the car at 0, and reverse starts next step, as now.
   - Throttle < 0 when (nearly) stopped: reverse at up to 2 m/s².
4. **Friction circle:** if `sqrt(a_lat² + a_long²) > a_grip`, scale *both*
   demands by the same factor so the combined acceleration lies on the
   circle. Neither has priority. So braking hard in a corner costs cornering
   grip (the car runs wide), and an understeering car can still brake. When
   lateral demand is cut, ω is cut with it: understeer.
5. **Resistances, always:** aero drag `0.5·rho·cda·v²/mass` plus rolling
   resistance, never flipping the sign of v.
6. Integrate as now: yaw += ω·dt, then position.
7. The car exposes `a_lat` and `a_long` actually used this step, for the HUD
   and tests.

### World
- Pass `grip=1.0` on track and `GRASS_GRIP = 0.5` off it. Remove the old
  grass speed cap (6 m/s, 20 m/s²) and replace it with extra grass drag:
  `GRASS_DRAG = 3 m/s²` constant deceleration while on grass and moving.
  Leaving the track at 300 km/h should then cost seconds, not stop the car
  dead.
- **Lap crossing interpolation:** at ~90 m/s one tick is 1.5 m, and lap
  times rounded to a tick (17 ms) would blur the fastest-lap comparisons this
  project is about. Interpolate the crossing time within the step from how
  far past the line the car went: `t_cross = time − dt·(overshoot / ds)`.
- `StepInfo` gains `lateral_g` and `longitudinal_g` (signed, in g).

### Controls (renderer only)
- Keyboard steering is all-or-nothing, which at F1 speeds would slam the
  wheel to 20°. `read_controls` stays the same. The renderer scales the
  steering it sends by speed so the keyboard stays drivable: full lock below
  ~50 km/h, tapering to about 25% of lock at 300 km/h. This is a driver aid
  in the renderer only. The RL agent will drive the physics directly with
  full authority.

### Renderer: the F1 car
- Replace `CarModel` with a generic open-wheel car at true scale, origin at
  the rear axle as now:
  - nose and front wing (~1.9 m wide)
  - narrow monocoque with a cockpit opening, halo and a driver's helmet
  - sidepods, engine cover and airbox
  - rear wing on endplates
  - four exposed wheels (front ~0.72 m diameter, ~0.3 m wide; rear
    ~0.4 m wide), front axle 3.4 m ahead of the rear axle
- Overall length about 5.5 m and width 1.9 m.
- Own colours: a two-colour scheme that isn't any real team's livery. No
  logos or names.
- Front wheels steer and all wheels spin, as now.
- Chase camera re-tuned for a long, low car at speed.
- HUD adds lateral and longitudinal g.

### Tests (to pin behaviour)
- Top speed on a long straight levels off between 330 and 350 km/h, without
  a cap.
- 0–100 km/h in 2.2–3.0 s; 0–200 km/h in 4.5–6.5 s.
- Braking from 300 to 100 km/h takes under 2.0 s and 100 m.
- Lateral acceleration never exceeds `a_grip` at that speed. At 80 km/h it
  tops out around 2.0–2.6 g, at 250 km/h around 4.0–5.0 g, and never above
  ~5.5 g (2026 cars carry less downforce than 2025's).
- Friction circle: braking while cornering leaves less lateral grip than
  cornering alone; an understeering car at full lock can still brake.
- Understeer: full lock at 250 km/h gives a radius wider than the wheel
  geometry alone, matching `v²/a_grip`.
- Grass has half the grip and extra drag: a car leaving at 300 km/h slows
  steadily but isn't stopped dead within a second.
- Lap crossing interpolation: a car crossing at constant speed gets a lap
  time accurate to well under one tick.
- Sim speed: headless `World.step` on Silverstone, on track, stays at
  ≥ 100k steps/s.
- Lap estimate: a quasi-steady-state lap-time estimator
  (`selfdrive/sim/laptime.py`) gives the fastest lap this car could do
  driving the **centre line**. It computes the grip-limited corner speeds
  from the line's curvature, then does forward (power and traction) and
  backward (braking) passes, using the same `CarParams` and friction
  circle. With the tuned parameters it lands between 1:30 and 1:45. That's a
  little slower than a real pole (1:28.1), because the centre line isn't the
  racing line. It's a check on the physics now and a benchmark for the RL
  agent later.

## Calls made after review
The reviewer simulated the first draft's numbers and found that the
acceleration checks couldn't pass. Changes, our calls:
- Added a rear-wheel `traction` share and made `power` an effective
  wheel figure. Real launches are traction-limited and 750 kW is a peak at
  the engine. The real-world acceleration figures stay as the checks.
- The friction circle scales both demands proportionally instead of serving
  cornering first. Serving cornering first meant an understeering car (or a
  held steering key) couldn't brake at all.
- Fast-corner grip raised to F1 levels (4–5 g at 250 km/h), since the goal
  is an F1 car, and a lap-time estimator added to check it.

## Left to the builder
- Exact parameter tuning within the test ranges above.
- The keyboard steering taper's exact curve.
- Car model shapes, proportions and colours within the description.
- Chase camera distance, height and lag.
