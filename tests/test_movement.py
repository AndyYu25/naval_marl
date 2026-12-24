from pytest import approx

from helpers import X0, Y0, one_ship, run


def test_turn_rate():                  # 10 m/s for 20 s on a 400 m radius
    assert run(one_ship(speed=10), heading=90, speed=10).heading == approx(28.648, abs=0.01)


def test_turns_shortest_way():
    assert run(one_ship(heading=350, speed=10), heading=10, speed=10).heading == approx(10)


def test_turns_to_port_when_shorter():
    after = run(one_ship(heading=10, speed=10), heading=270, speed=10)
    assert after.heading == approx(341.352, abs=0.01)


def test_stopped_cannot_turn():
    assert run(one_ship(speed=0), heading=90, speed=0).heading == 0


def test_acceleration():
    assert run(one_ship(speed=0), heading=0, speed=10).speed == approx(2.0)


def test_deceleration_uses_astern_rate():
    after = run(one_ship(speed=10, accel_astern_mps2=0.2), heading=0, speed=0)
    assert after.speed == approx(6.0)


def test_command_is_clamped_to_class_speeds():
    assert run(one_ship(speed=15), heading=0, speed=24).speed == approx(15)
    assert run(one_ship(speed=-6), heading=0, speed=-12).speed == approx(-6)


def test_straight_run():
    after = run(one_ship(speed=15), heading=0, speed=15)
    assert after.pos[1] - Y0 == approx(300)
    assert after.pos[0] == approx(X0)


def test_heading_90_is_east():
    after = run(one_ship(heading=90, speed=15), heading=90, speed=15)
    assert after.pos[0] - X0 == approx(300)
    assert after.pos[1] == approx(Y0)


def test_leaving_map_withdraws_and_stops():
    after = run(one_ship(y=149_900, speed=15), heading=0, speed=15)
    assert after.withdrawn and after.speed == 0
    assert after.pos[1] < 150_100


def test_sunk_ship_does_not_move():
    after = run(one_ship(speed=15, alive=False), heading=0, speed=15)
    assert after.pos == (X0, Y0) and not after.withdrawn
