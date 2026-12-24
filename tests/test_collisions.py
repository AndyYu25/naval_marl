import jax.numpy as jnp
import numpy as np
import pytest

from helpers import X0, Y0, blank, place
from navalsim.collisions import obb_overlap_matrix, resolve_collisions
from navalsim.state import STAT


def _collision_state(disp0=2000.0, disp50=5000.0, speed0=6.0, speed50=4.0,
                     heading0=0.0, heading50=180.0, offset50=90.0, hp=20000.0):
    state = place(blank(), 0, x=X0, y=Y0, heading=heading0, speed=speed0,
                  displacement_t=disp0, belt_in=30.0, deck_in=30.0)
    state = place(state, 50, x=X0, y=Y0 + offset50, heading=heading50, speed=speed50,
                  displacement_t=disp50)
    state = state._replace(
        max_hitpoints=state.max_hitpoints.at[0].set(hp).at[50].set(hp),
        torpedo_protection=state.torpedo_protection.at[0].set(0.5),
    )
    return state


def _overlap(state):
    return obb_overlap_matrix(
        state.pos, state.heading_deg,
        state.class_stats[:, STAT["length_m"]],
        state.class_stats[:, STAT["beam_m"]],
        state.alive & ~state.withdrawn,
    )


def test_obb_overlap_head_on_broadside_and_parallel_near_miss():
    base = place(blank(), 0, x=X0, y=Y0, heading=0.0, length_m=100.0, beam_m=12.0)
    head_on = place(base, 50, x=X0, y=Y0 + 90.0, heading=0.0)
    m = _overlap(head_on)
    assert bool(m[0, 50]) and bool(m[50, 0])
    assert not bool(m[0, 0]) and not bool(m[50, 50])

    parallel = place(base, 50, x=X0 + 13.0, y=Y0, heading=0.0)
    assert not bool(_overlap(parallel)[0, 50])

    profile = place(base, 50, x=X0 + 40.0, y=Y0, heading=90.0)
    assert bool(_overlap(profile)[0, 50])

    corner = place(base, 50, x=X0 + 50.0, y=Y0 + 50.0, heading=90.0)
    assert bool(_overlap(corner)[0, 50])

    inactive = head_on._replace(alive=head_on.alive.at[50].set(False))
    assert not bool(_overlap(inactive)[0, 50])


def test_symmetric_damage_and_displacement_scaling():
    state = _collision_state()
    after, collisions = resolve_collisions(state)
    assert int(collisions) == 1
    # ship 0 takes 0.05 * 10 * 5000 = 2500 HP, ship 50 takes 0.05 * 10 * 2000 = 1000 HP
    assert float(after.health[0]) == pytest.approx(1.0 - 2500.0 / 20000.0, rel=1e-6)
    assert float(after.health[50]) == pytest.approx(1.0 - 1000.0 / 20000.0, rel=1e-6)
    assert bool(after.alive[0]) and bool(after.alive[50])


def test_zero_closing_speed_brush_deals_zero_damage():
    state = _collision_state(speed0=0.0, speed50=0.0)
    after, collisions = resolve_collisions(state)
    assert int(collisions) == 1
    assert bool(after.collision_active[0, 50])
    assert float(after.health[0]) == pytest.approx(1.0)
    assert float(after.health[50]) == pytest.approx(1.0)

    same_velocity = _collision_state(speed0=6.0, speed50=6.0, heading50=0.0)
    after_same, collisions_same = resolve_collisions(same_velocity)
    assert int(collisions_same) == 1
    assert float(after_same.health[0]) == pytest.approx(1.0)
    assert float(after_same.health[50]) == pytest.approx(1.0)


def test_rising_edge_latch_prevents_repeat_damage_and_rearms():
    state = _collision_state()
    first, c1 = resolve_collisions(state)
    assert int(c1) == 1
    health0 = float(first.health[0])
    assert health0 < 1.0

    second, c2 = resolve_collisions(first)
    assert int(c2) == 0
    assert float(second.health[0]) == pytest.approx(health0)
    assert bool(second.collision_active[0, 50])

    separated = second._replace(
        pos=second.pos.at[50].set(jnp.array([X0, Y0 + 1000.0])))
    apart, c3 = resolve_collisions(separated)
    assert int(c3) == 0
    assert not bool(apart.collision_active[0, 50])
    assert float(apart.health[0]) == pytest.approx(health0)

    back = apart._replace(pos=apart.pos.at[50].set(jnp.array([X0, Y0 + 90.0])))
    again, c4 = resolve_collisions(back)
    assert int(c4) == 1
    assert float(again.health[0]) < health0


def test_zero_distance_centers_stay_finite():
    state = _collision_state(offset50=0.0)
    after, collisions = resolve_collisions(state)
    assert int(collisions) == 1
    assert np.isfinite(float(after.health[0])) and np.isfinite(float(after.health[50]))
    assert float(after.health[0]) == pytest.approx(1.0)
    assert float(after.health[50]) == pytest.approx(1.0)
    assert bool(after.alive[0]) and bool(after.alive[50])


def test_sunk_ship_does_not_collide():
    state = _collision_state()
    sunk = state._replace(
        alive=state.alive.at[50].set(False),
        health=state.health.at[50].set(0.0),
    )
    assert not bool(_overlap(sunk)[0, 50])
    after, collisions = resolve_collisions(sunk)
    assert int(collisions) == 0
    assert float(after.health[0]) == pytest.approx(1.0)
    assert not bool(after.collision_active[0, 50])


def test_collision_can_sink_ship():
    state = _collision_state(hp=1000.0)
    after, collisions = resolve_collisions(state)
    assert int(collisions) == 1
    assert float(after.health[0]) == pytest.approx(0.0)
    assert not bool(after.alive[0])
    assert float(after.health[50]) == pytest.approx(0.0)
    assert not bool(after.alive[50])
