import jax
import jax.numpy as jnp
import pytest

from helpers import X0, Y0, blank, place
from navalsim.observe import observe
from navalsim.policy_io import TURN_DEG, ship_inputs
from navalsim.scripts import SCRIPTS, charge, focus_fire, gun_line, torpedo_run

K = jax.random.PRNGKey


def _weapons(main_range=0.0, main_barrels=0.0, secondary_range=0.0,
             secondary_barrels=0.0, torpedo_range=0.0, torpedo_barrels=0.0):
    return jnp.array([
        [main_range, main_barrels, 5.0 if main_barrels else 0.0],
        [secondary_range, secondary_barrels, 5.0 if secondary_barrels else 0.0],
        [torpedo_range, torpedo_barrels, 18.0 if torpedo_barrels else 0.0],
    ], jnp.float32)


def _with_weapons(state, slot=0, **kwargs):
    return state._replace(class_weapons=state.class_weapons.at[slot].set(_weapons(**kwargs)))


def _with_torpedo_mount(state, slot=0, max_ammo=4, ammo=4, ready_at=0.0):
    mount = 2
    return state._replace(
        mount_present=state.mount_present.at[slot, mount].set(True),
        mount_group=state.mount_group.at[slot, mount].set(2),
        mount_max_ammo=state.mount_max_ammo.at[slot, mount].set(max_ammo),
        mount_ammo=state.mount_ammo.at[slot, mount].set(ammo),
        mount_ready_at_s=state.mount_ready_at_s.at[slot, mount].set(ready_at),
    )


def _order(name, state):
    inputs = ship_inputs(observe(state))
    return SCRIPTS[name](None, None, inputs, K(0))[0]


def test_charge_steams_full_at_nearest_contact_with_all_groups_nearest():
    state = blank()
    state = place(state, 0, x=X0, y=Y0, heading=0.0)                 # heading north
    state = place(state, 50, x=X0 + 10_000.0, y=Y0, heading=180.0)   # due east (starboard)
    state = _with_weapons(state, 0, main_range=20_000.0, main_barrels=4,
                          secondary_range=10_000.0, secondary_barrels=2,
                          torpedo_range=10_000.0, torpedo_barrels=2)
    act = _order("charge", state)
    assert TURN_DEG[int(act.turn[0])] == 90
    assert int(act.speed[0]) == 4
    assert act.target[0].tolist() == [1, 1, 1]


def test_charge_no_contact_steams_for_map_centre():
    state = place(blank(), 0, x=30_000.0, y=Y0, heading=0.0)
    state = _with_weapons(state, 0, main_range=20_000.0, main_barrels=4)
    act = _order("charge", state)
    assert TURN_DEG[int(act.turn[0])] == 90
    assert int(act.speed[0]) == 4
    assert act.target[0].tolist() == [0, 0, 0]


def test_gun_line_broadside_at_two_thirds():
    # R = 20 km; 14 km is 0.70 R, in the 0.65..0.75 broadside band.
    state = blank()
    state = place(state, 0, x=X0, y=Y0, heading=0.0)
    state = place(state, 50, x=X0, y=Y0 + 14_000.0, heading=180.0)   # due north
    state = _with_weapons(state, 0, main_range=20_000.0, main_barrels=4,
                          torpedo_range=10_000.0, torpedo_barrels=2)
    state = _with_torpedo_mount(state)
    act = _order("gun_line", state)
    assert TURN_DEG[int(act.turn[0])] == -90
    assert int(act.speed[0]) == 3
    assert act.target[0].tolist() == [1, 0, 0]   # main nearest, missing secondary holds, torp holds


def test_gun_line_closes_beyond_three_quarters_and_fleets_inside_065():
    close = blank()
    close = place(close, 0, x=X0, y=Y0, heading=0.0)
    close = place(close, 50, x=X0, y=Y0 + 16_000.0, heading=180.0)
    close = _with_weapons(close, 0, main_range=20_000.0, main_barrels=4)
    act = _order("gun_line", close)
    assert TURN_DEG[int(act.turn[0])] == 0
    assert int(act.speed[0]) == 4

    away = blank()
    away = place(away, 0, x=X0, y=Y0, heading=0.0)
    away = place(away, 50, x=X0, y=Y0 + 12_000.0, heading=180.0)
    away = _with_weapons(away, 0, main_range=20_000.0, main_barrels=4)
    act = _order("gun_line", away)
    assert TURN_DEG[int(act.turn[0])] == -180
    assert int(act.speed[0]) == 4


def test_torpedo_run_closes_and_fires_inside_80_percent_then_turns_away():
    # R = 10 km; enemy at 5 km is inside 0.8 R, tubes loaded (reload not running).
    state = blank()
    state = place(state, 0, x=X0, y=Y0, heading=0.0)
    state = place(state, 50, x=X0, y=Y0 + 5_000.0, heading=180.0)
    state = _with_weapons(state, 0, main_range=20_000.0, main_barrels=4,
                          secondary_range=10_000.0, secondary_barrels=2,
                          torpedo_range=10_000.0, torpedo_barrels=2)
    state = _with_torpedo_mount(state, max_ammo=4, ammo=3, ready_at=0.0)
    act = _order("torpedo_run", state)
    assert TURN_DEG[int(act.turn[0])] == 0
    assert int(act.speed[0]) == 4
    assert act.target[0].tolist() == [1, 1, 1]

    # Reload running (tubes have fired): steer away at full speed.
    reloading = state._replace(mount_ready_at_s=state.mount_ready_at_s.at[0, 2].set(100.0))
    act = _order("torpedo_run", reloading)
    assert TURN_DEG[int(act.turn[0])] == -180
    assert int(act.speed[0]) == 4

    # Beyond 0.8 R (14 > 8 km): close at full speed before firing.
    far = state._replace(pos=state.pos.at[50].set(jnp.array([X0, Y0 + 14_000.0])))
    far = far._replace(mount_ready_at_s=far.mount_ready_at_s.at[0, 2].set(100.0))
    act = _order("torpedo_run", far)
    assert TURN_DEG[int(act.turn[0])] == 0
    assert int(act.speed[0]) == 4


def test_torpedo_run_without_ammo_behaves_as_gun_line():
    state = blank()
    state = place(state, 0, x=X0, y=Y0, heading=0.0)
    state = place(state, 50, x=X0, y=Y0 + 14_000.0, heading=180.0)
    state = _with_weapons(state, 0, main_range=20_000.0, main_barrels=4,
                          torpedo_range=10_000.0, torpedo_barrels=2)
    state = _with_torpedo_mount(state, max_ammo=4, ammo=0, ready_at=0.0)
    act = _order("torpedo_run", state)
    assert TURN_DEG[int(act.turn[0])] == -90
    assert int(act.speed[0]) == 3
    assert act.target[0].tolist() == [1, 0, 0]


def test_focus_fire_steams_at_enemy_nearest_friendly_centroid_with_weakest():
    state = blank()
    state = place(state, 0, x=X0, y=Y0, heading=0.0)
    state = place(state, 1, x=X0 + 10_000.0, y=Y0, heading=0.0)      # shifts centroid 5 km east
    state = place(state, 50, x=X0, y=Y0 + 6_000.0, heading=180.0)    # nearest ship 0
    state = place(state, 51, x=X0 + 5_000.0, y=Y0 + 7_000.0, heading=180.0)  # nearest centroid
    for slot in (0, 1):
        state = _with_weapons(state, slot, main_range=20_000.0, main_barrels=4,
                              secondary_range=10_000.0, secondary_barrels=2,
                              torpedo_range=10_000.0, torpedo_barrels=2)
    act = _order("focus_fire", state)
    # Direction to enemy 51 (forward 7 km, starboard 5 km) is ~35.5 deg, snapped to 45.
    assert TURN_DEG[int(act.turn[0])] == 45
    assert int(act.speed[0]) == 4
    assert act.target[0].tolist() == [2, 2, 2]


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_script_handles_no_contact_and_no_torpedoes(name):
    state = place(blank(), 0, x=30_000.0, y=Y0, heading=0.0)
    state = _with_weapons(state, 0, main_range=20_000.0, main_barrels=4)
    inputs = ship_inputs(observe(state))
    act = SCRIPTS[name](None, None, inputs, K(0))[0]
    assert (act.target == 0).all()
    assert TURN_DEG[int(act.turn[0])] == 90
    assert int(act.speed[0]) == 4
