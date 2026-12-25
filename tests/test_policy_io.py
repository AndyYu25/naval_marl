import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import X0, Y0, blank, duel_env, place
from navalsim.observe import observe
from navalsim.policy_io import (
    ENTITY,
    OWN,
    TARGET,
    TURN_DEG,
    PolicyAction,
    ship_inputs,
    to_env_actions,
)
from navalsim.schema import MAP_M
from navalsim.sizes import Sizes

K = jax.random.PRNGKey


def _weapons(main_range=15_000.0, main_barrels=4.0, main_calibre=5.0,
             secondary_range=0.0, secondary_barrels=0.0, secondary_calibre=0.0,
             torpedo_range=0.0, torpedo_barrels=0.0, torpedo_calibre=0.0):
    return jnp.array([
        [main_range, main_barrels, main_calibre],
        [secondary_range, secondary_barrels, secondary_calibre],
        [torpedo_range, torpedo_barrels, torpedo_calibre],
    ], jnp.float32)


def _duel_state(enemy_x=120_000.0, enemy_y=Y0, own_heading=0.0,
                enemy_heading=180.0, own_weapons=None, enemy_weapons=None):
    state = blank()
    state = place(state, 0, x=X0, y=Y0, heading=own_heading)
    state = place(state, 50, x=enemy_x, y=enemy_y, heading=enemy_heading)
    weapons = state.class_weapons
    if own_weapons is not None:
        weapons = weapons.at[0].set(own_weapons)
    if enemy_weapons is not None:
        weapons = weapons.at[50].set(enemy_weapons)
    return state._replace(class_weapons=weapons)


def _entity(inputs, ship, entity_row):
    return {name: float(inputs.entities[ship, entity_row, col])
            for name, col in ENTITY.items()}


def _own(inputs, ship):
    return {name: float(inputs.own[ship, col]) for name, col in OWN.items()}


def _side0_inputs(inputs, n):
    return {field: getattr(inputs, field)[:n]
            for field in ("own", "entities", "present", "torpedoes", "target_mask")}


def test_ego_frame():
    # Ship 0 heads east (90 deg); enemy is 5 km due east.
    state = _duel_state(enemy_x=X0 + 5_000.0, own_heading=90.0,
                        own_weapons=_weapons())
    inputs = ship_inputs(observe(state))
    n = inputs.own.shape[0] // 2
    enemy = _entity(inputs, 0, n)
    assert enemy["forward_m"] == pytest.approx(5_000 / 20_000, abs=1e-5)
    assert enemy["starboard_m"] == pytest.approx(0.0, abs=1e-5)
    assert enemy["is_self"] == 0.0
    assert _entity(inputs, 0, 0)["is_self"] == 1.0


def test_unseen_enemy_leaks_nothing():
    a = _duel_state(enemy_x=X0 + 1_000.0, enemy_y=Y0 + 30_000.0,
                    enemy_heading=170.0, own_weapons=_weapons(),
                    enemy_weapons=_weapons(main_range=22_000.0))
    a = a._replace(health=a.health.at[50].set(0.7), speed=a.speed.at[50].set(8.0))
    b = _duel_state(enemy_x=X0 + 15_000.0, enemy_y=Y0 + 40_000.0,
                    enemy_heading=25.0, own_weapons=_weapons(),
                    enemy_weapons=_weapons(main_range=11_000.0))
    b = b._replace(health=b.health.at[50].set(0.2), speed=b.speed.at[50].set(2.0))
    n = 50
    inp_a = _side0_inputs(ship_inputs(observe(a)), n)
    inp_b = _side0_inputs(ship_inputs(observe(b)), n)
    jax.tree_util.tree_map(np.testing.assert_array_equal, inp_a, inp_b)


def test_unseen_enemy_cannot_be_targeted():
    state = _duel_state(enemy_x=X0 + 1_000.0, enemy_y=Y0 + 30_000.0,
                        own_weapons=_weapons())
    inputs = ship_inputs(observe(state))
    m = inputs.target_mask
    n = inputs.own.shape[0] // 2
    assert m.shape == (2 * n, 3, 4 + n)
    assert int(m[0, :, 1:].sum()) == 0
    assert bool(m[0, :, 0].all())


def test_visible_enemy_can_be_targeted():
    state = _duel_state(enemy_x=X0, enemy_y=Y0 + 5_000.0,
                        own_weapons=_weapons())
    inputs = ship_inputs(observe(state))
    m = inputs.target_mask
    n = inputs.own.shape[0] // 2
    assert bool(m[0, 0, :4].all())
    assert bool(m[0, 0, 4])
    assert not bool(m[0, 0, 5:].any())
    # A dead enemy is no longer present or targetable.
    state = state._replace(alive=state.alive.at[50].set(False))
    dead_inputs = ship_inputs(observe(state))
    assert not bool(dead_inputs.present[0, n:].any())
    assert int(dead_inputs.target_mask[0, :, 1:].sum()) == 0


def test_missing_weapon_group_only_holds():
    state = _duel_state(own_weapons=_weapons())
    inputs = ship_inputs(observe(state))
    n = inputs.own.shape[0] // 2
    assert inputs.target_mask[0, 2].tolist() == [True] + [False] * (3 + n)


def test_to_env_actions():
    state = _duel_state(own_heading=350.0)
    obs = observe(state)
    n = obs.ships.shape[1] // 2
    action = PolicyAction(
        turn=jnp.zeros(obs.ships.shape[1], jnp.int32).at[0].set(TURN_DEG.index(10)),
        speed=jnp.ones(obs.ships.shape[1], jnp.int32).at[0].set(4),
        target=jnp.zeros((obs.ships.shape[1], 3), jnp.int32)
        .at[0].set(jnp.array([4, 0, 1], jnp.int32)),
    )
    out = to_env_actions(action, obs)
    ahead_mps = 15.0  # TEST_STATS speed_ahead_mps for placed ships
    assert int(out["heading"][0]) == 0
    assert int(out["speed"][0]) == 25 + round(ahead_mps * 2)
    assert int(out["weapon_target"][0, 0]) == n
    assert int(out["weapon_target"][0, 1]) == -1
    assert int(out["weapon_target"][0, 2]) == 100


def test_weapon_range_visible_once_sighted():
    state = _duel_state(enemy_x=X0, enemy_y=Y0 + 5_000.0, own_weapons=_weapons(),
                        enemy_weapons=_weapons(main_range=15_000.0))
    inputs = ship_inputs(observe(state))
    n = inputs.own.shape[0] // 2
    assert _entity(inputs, 0, n)["main_range"] == pytest.approx(15_000 / 40_000)
    assert _entity(inputs, 0, 0)["main_range"] == pytest.approx(15_000 / 40_000)

    hidden = _duel_state(enemy_x=X0, enemy_y=Y0 + 30_000.0, own_weapons=_weapons(),
                         enemy_weapons=_weapons(main_range=15_000.0))
    hidden_inputs = ship_inputs(observe(hidden))
    assert _entity(hidden_inputs, 0, n)["main_range"] == 0.0


def test_obs_exposes_night_and_time_left():
    state = place(blank(night=True), 0)._replace(
        t=jnp.int32(1_440), time_limit_s=jnp.int32(3_600))
    obs = observe(state)
    assert bool(obs.night)
    assert float(obs.time_left) == pytest.approx((3_600 - 1_440) / 14_400)
    inputs = ship_inputs(obs)
    own = _own(inputs, 0)
    assert own["night"] == 1.0
    assert own["time_left"] == pytest.approx((3_600 - 1_440) / 14_400)


def test_draw_populates_weapon_summary_and_limit():
    env = duel_env(sizes=Sizes(1, 20, 16, 256), time_limit_steps=10,
                   distance_m=(5_000.0, 5_000.0))
    _, state = env.reset(K(0))
    assert state.class_weapons.shape == (2, 3, 3)
    assert int(state.time_limit_s) == 200
    assert float(state.class_weapons[0, 0, 0]) > 0.0
    assert bool(state.done) is False


def test_own_includes_supported_edges_and_weapon_state():
    state = _duel_state(own_weapons=_weapons())
    state = state._replace(
        pos=state.pos.at[0].set(jnp.array([30_000.0, 45_000.0])),
        mount_present=state.mount_present.at[0, 0].set(True),
        mount_group=state.mount_group.at[0, 0].set(0),
        mount_ammo=state.mount_ammo.at[0, 0].set(3),
        mount_max_ammo=state.mount_max_ammo.at[0, 0].set(4),
        mount_ready_at_s=state.mount_ready_at_s.at[0, 0].set(120.0),
    )
    inputs = ship_inputs(observe(state))
    own = _own(inputs, 0)
    assert own["to_west"] == pytest.approx(30_000 / MAP_M)
    assert own["to_east"] == pytest.approx(1 - 30_000 / MAP_M)
    assert own["to_south"] == pytest.approx(45_000 / MAP_M)
    assert own["to_north"] == pytest.approx(1 - 45_000 / MAP_M)
    assert own["main_ammo"] == pytest.approx(3 / 4)
    assert own["main_ready"] >= 0.0
