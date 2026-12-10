import math

import pytest

from selfdrive.sim.car import G, Car, CarState

DT = 1 / 60
KMH = 1 / 3.6


def run(car, throttle, steer, seconds, grip=1.0):
    for _ in range(int(round(seconds / DT))):
        car.step(throttle, steer, DT, grip)


def finite(state):
    return all(math.isfinite(v) for v in (state.x, state.z, state.yaw, state.speed,
                                          state.steer, state.a_lat, state.a_long))


# --- basics -------------------------------------------------------------

def test_accelerates_straight_ahead_along_plus_z():
    car = Car(CarState(x=0.0, z=0.0, yaw=0.0))
    run(car, throttle=1.0, steer=0.0, seconds=2.0)
    assert car.state.speed > 5.0
    assert car.state.z > 5.0
    assert abs(car.state.x) < 1e-6


def test_positive_steer_turns_right():
    # Facing +z, "right" is +x (viewed from above, Ursina's y-up frame).
    car = Car(CarState(0.0, 0.0, 0.0, speed=10.0))
    run(car, 0.3, 1.0, seconds=1.0)
    assert car.state.yaw > 0.1
    assert car.state.x > 0.0


def test_negative_steer_turns_left():
    car = Car(CarState(0.0, 0.0, 0.0, speed=10.0))
    run(car, 0.3, -1.0, seconds=1.0)
    assert car.state.yaw < -0.1
    assert car.state.x < 0.0


def test_no_turning_when_stationary():
    car = Car(CarState(0.0, 0.0, 0.0))
    run(car, 0.0, 1.0, seconds=1.0)
    assert car.state.yaw == 0.0


def test_negative_throttle_brakes_then_reverses():
    car = Car(CarState(0.0, 0.0, 0.0, speed=10.0))
    car.step(-1.0, 0.0, DT)
    assert 0.0 <= car.state.speed < 10.0
    run(car, -1.0, 0.0, seconds=5.0)
    assert car.state.speed < 0.0
    assert car.state.speed >= -car.params.max_reverse_speed - 1e-6


def test_steering_angle_is_rate_limited():
    car = Car(CarState(0.0, 0.0, 0.0, speed=5.0))
    car.step(0.0, 1.0, DT)
    assert 0.0 < car.state.steer < car.params.max_steer


def test_yaw_stays_wrapped():
    car = Car(CarState(0.0, 0.0, 0.0, speed=10.0))
    run(car, 0.5, 1.0, seconds=20.0)
    assert -math.pi <= car.state.yaw <= math.pi


def test_f1_dimensions():
    p = Car(CarState(0, 0, 0)).params
    assert p.wheelbase == 3.4 and p.mass == 800.0


# --- performance --------------------------------------------------------

def time_to(speed_kmh):
    car = Car(CarState(0.0, 0.0, 0.0))
    t = 0.0
    while car.state.speed < speed_kmh * KMH:
        car.step(1.0, 0.0, DT)
        t += DT
        assert t < 60
    return t


def test_acceleration_is_f1_like():
    assert 2.2 <= time_to(100) <= 3.0
    assert 4.5 <= time_to(200) <= 6.5


def test_top_speed_is_drag_limited():
    car = Car(CarState(0.0, 0.0, 0.0))
    run(car, 1.0, 0.0, seconds=55.0)
    before = car.state.speed
    run(car, 1.0, 0.0, seconds=5.0)
    assert 330 <= car.state.speed / KMH <= 350
    assert abs(car.state.speed - before) / KMH < 0.5


def test_braking_300_to_100():
    car = Car(CarState(0.0, 0.0, 0.0, speed=300 * KMH))
    t = 0.0
    while car.state.speed > 100 * KMH:
        car.step(-1.0, 0.0, DT)
        t += DT
    assert t < 2.0 and car.state.z < 100.0


# --- grip ---------------------------------------------------------------

def test_grip_limit_values():
    c = Car(CarState(0, 0, 0))
    assert 2.0 <= c.grip_limit(80 * KMH) / G <= 2.6
    assert 4.0 <= c.grip_limit(250 * KMH) / G <= 5.0
    assert c.grip_limit(300 * KMH) / G <= 5.5
    assert c.grip_limit(100 * KMH, grip=0.5) == pytest.approx(0.5 * c.grip_limit(100 * KMH))


@pytest.mark.parametrize("kmh", [80, 150, 250])
def test_lateral_never_exceeds_grip(kmh):
    car = Car(CarState(0.0, 0.0, 0.0, speed=kmh * KMH))
    for _ in range(120):
        v0 = car.state.speed  # the limit applies at the speed the step starts from
        car.step(0.0, 1.0, DT)
        assert abs(car.state.a_lat) <= car.grip_limit(v0) + 1e-6


def test_understeer_radius():
    car = Car(CarState(0.0, 0.0, 0.0, speed=250 * KMH))
    run(car, 0.0, 1.0, seconds=0.5)  # wheel reaches full lock (20° at 140°/s)
    assert car.state.steer == pytest.approx(car.params.max_steer)
    yaw0 = car.state.yaw
    car.step(0.0, 1.0, DT)
    v = car.state.speed
    omega = (car.state.yaw - yaw0) / DT
    radius = v / abs(omega)
    assert radius == pytest.approx(v**2 / car.grip_limit(v), rel=0.05)
    assert radius > 5 * car.params.wheelbase / math.tan(car.params.max_steer)


def mean_abs_lat(throttle):
    car = Car(CarState(0.0, 0.0, 0.0, speed=200 * KMH, steer=math.radians(20)))
    total = 0.0
    for _ in range(30):
        car.step(throttle, 1.0, DT)
        total += abs(car.state.a_lat)
    return total / 30


def test_braking_in_a_corner_costs_lateral_grip():
    assert mean_abs_lat(-1.0) < mean_abs_lat(0.0)


def test_understeering_car_can_still_brake():
    car = Car(CarState(0.0, 0.0, 0.0, speed=250 * KMH, steer=math.radians(20)))
    run(car, -1.0, 1.0, seconds=1.0)
    assert car.state.speed < (250 - 30) * KMH


def test_half_grip_halves_cornering():
    car = Car(CarState(0.0, 0.0, 0.0, speed=150 * KMH, steer=math.radians(20)))
    for _ in range(30):
        v0 = car.state.speed
        car.step(0.0, 1.0, DT, grip=0.5)
        assert abs(car.state.a_lat) <= 0.5 * car.grip_limit(v0) + 1e-6


# --- edge cases ---------------------------------------------------------

def test_launch_from_standstill_is_finite():
    car = Car(CarState(0.0, 0.0, 0.0))
    for _ in range(10):
        car.step(1.0, 1.0, DT)
        assert finite(car.state)
    assert car.state.speed > 0


def test_reverse_steers_and_is_capped():
    car = Car(CarState(0.0, 0.0, 0.0))
    run(car, -1.0, -1.0, seconds=10.0)
    assert car.state.speed >= -car.params.max_reverse_speed - 1e-6
    assert car.state.speed < 0
    # Reversing with the wheels turned left swings the nose right: yaw increases.
    assert car.state.yaw > 1.0
    assert finite(car.state)


def test_reports_accelerations():
    car = Car(CarState(0.0, 0.0, 0.0, speed=50 * KMH))
    car.step(1.0, 0.0, DT)
    assert car.state.a_long > 0 and car.state.a_lat == 0.0
    car.step(-1.0, 0.0, DT)
    assert car.state.a_long < -10
