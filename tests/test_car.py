import math

from selfdrive.sim.car import Car, CarState

DT = 1 / 60


def run(car, throttle, steer, seconds):
    for _ in range(int(seconds / DT)):
        car.step(throttle, steer, DT)


def test_accelerates_straight_ahead_along_plus_z():
    car = Car(CarState(x=0.0, z=0.0, yaw=0.0))
    run(car, throttle=1.0, steer=0.0, seconds=2.0)
    assert car.state.speed > 5.0
    assert car.state.z > 5.0
    assert abs(car.state.x) < 1e-6


def test_speed_is_capped():
    car = Car(CarState(0.0, 0.0, 0.0))
    run(car, 1.0, 0.0, seconds=60.0)
    assert car.state.speed <= car.params.max_speed + 1e-6


def test_coasts_to_a_stop_without_throttle():
    car = Car(CarState(0.0, 0.0, 0.0, speed=10.0))
    run(car, 0.0, 0.0, seconds=30.0)
    assert abs(car.state.speed) < 0.05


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
    run(car, -1.0, 0.0, seconds=0.5)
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
