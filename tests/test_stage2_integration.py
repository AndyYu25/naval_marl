"""End-to-end Stage 2 integration tests for NavalEnv, movement, observe, and replay."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import Y0, run, two_ships
from navalsim.combat import binomial_hits, fire_substep
from navalsim.draw import compile_scenario, draw_battle
from navalsim.env import NavalEnv
from navalsim.observe import observe
from navalsim.replay import frame_of, meta_of
from navalsim.schema import WeaponMountData, load_classes, load_scenario
from navalsim.settings import (
    TARGET_HOLD,
    TARGET_NEAREST,
    default_hitpoints,
    default_point_value,
)
from navalsim.sighting import update_contacts, visible
from navalsim.state import MAX_SHIPS, STAT

DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(DATA / "classes")
K = jax.random.PRNGKey


def make_env(name="destroyer_duel", classes=None, training_multiplier=3.0, **changes):
    cls_map = CLASSES if classes is None else classes
    changes = {"start_kinds": ("opposed",), "night_share": 0.0, **changes}
    scenario = replace(load_scenario(DATA / "scenarios" / f"{name}.yaml", cls_map), **changes)
    return NavalEnv(compile_scenario(scenario, cls_map), training_multiplier=training_multiplier)


def _hold_and_fire(state, mode=TARGET_NEAREST):
    return {
        "heading": jnp.round(state.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full(MAX_SHIPS, 25, jnp.int32),  # stop
        "weapon_target": jnp.full((MAX_SHIPS, 2), mode, jnp.int32),
    }


def _place_duel(env, distance_m, heading0=0.0, heading1=180.0, key=K(0)):
    _, state = env.reset(key)
    pos = state.pos.at[0].set(jnp.array([75_000.0, Y0]))
    pos = pos.at[50].set(jnp.array([75_000.0, Y0 + distance_m]))
    hdg = state.heading_deg.at[0].set(heading0).at[50].set(heading1)
    spd = jnp.zeros(MAX_SHIPS)
    state = update_contacts(state._replace(pos=pos, heading_deg=hdg, speed=spd))
    return state


def test_compile_scenario_derives_defaults_and_honors_overrides():
    scenario = load_scenario(DATA / "scenarios" / "destroyer_duel.yaml", CLASSES)
    arrays = compile_scenario(scenario, CLASSES)
    names = sorted(CLASSES)
    idx = names.index("fletcher")
    assert float(arrays.class_hitpoints[idx]) == pytest.approx(
        default_hitpoints(CLASSES["fletcher"].displacement_t)
    )
    assert float(arrays.class_point_value[idx]) == pytest.approx(
        default_point_value(CLASSES["fletcher"].displacement_t)
    )

    custom = dict(CLASSES)
    custom["fletcher"] = replace(CLASSES["fletcher"], hitpoints=4321.0, point_value=99.0)
    custom_arrays = compile_scenario(scenario, custom)
    assert float(custom_arrays.class_hitpoints[idx]) == pytest.approx(4321.0)
    assert float(custom_arrays.class_point_value[idx]) == pytest.approx(99.0)


def test_stationary_in_range_duel_fires_and_damages():
    env = make_env(training_multiplier=3.0, time_limit_steps=50)
    state = _place_duel(env, 8_000.0)
    ammo_before = int(state.mount_ammo[0, 0])
    fired_any = False
    for step in range(5):
        obs, state, _, _, info = env.step_env(K(10 + step), state, _hold_and_fire(state))
        fired_any = fired_any or bool(info["fired"][0])
    assert fired_any
    assert int(state.mount_ammo[0, 0]) < ammo_before
    assert float(state.health[0]) < 1.0 or float(state.health[50]) < 1.0
    assert 0.0 <= float(state.health[0]) <= 1.0
    assert 0.0 <= float(state.health[50]) <= 1.0


def test_out_of_range_duel_does_not_fire():
    env = make_env(training_multiplier=3.0)
    state = _place_duel(env, 19_000.0)  # visible in day (20 km) but beyond 5" range (15 km)
    ammo_before = np.asarray(state.mount_ammo)
    ready_before = np.asarray(state.mount_ready_at_s)
    _, after, _, _, info = env.step_env(K(1), state, _hold_and_fire(state))
    assert not bool(info["fired"].any())
    np.testing.assert_array_equal(np.asarray(after.mount_ammo), ammo_before)
    np.testing.assert_array_equal(np.asarray(after.mount_ready_at_s), ready_before)
    assert float(after.health[0]) == 1.0 and float(after.health[50]) == 1.0


def test_firing_arc_controls_eligibility():
    custom = dict(CLASSES)
    arc_mount = WeaponMountData("main", 5.0, 5, 15.0, 15_000.0, ((-30.0, 30.0),), 100)
    for name in ("fletcher", "kagero"):
        custom[name] = replace(CLASSES[name], weapons=(arc_mount,))
    env = make_env(classes=custom)

    in_arc = _place_duel(env, 8_000.0, heading0=0.0, heading1=180.0)
    _, after_in, _, _, info_in = env.step_env(K(2), in_arc, _hold_and_fire(in_arc))
    assert bool(info_in["fired"][0]) and bool(info_in["fired"][50])

    out_arc = _place_duel(env, 8_000.0, heading0=90.0, heading1=270.0)
    _, after_out, _, _, info_out = env.step_env(K(2), out_arc, _hold_and_fire(out_arc))
    assert not bool(info_out["fired"].any())
    np.testing.assert_array_equal(np.asarray(after_out.mount_ammo), np.asarray(out_arc.mount_ammo))


def test_damage_tier_scales_top_speed():
    base = two_ships(5_000.0)
    top = float(base.class_stats[0, STAT["speed_ahead_mps"]])
    for hp, expected_mult in ((1.0, 1.0), (0.75, 0.9), (0.5, 0.7), (0.25, 0.45)):
        damaged = base._replace(
            health=base.health.at[0].set(hp),
            speed=base.speed.at[0].set(top * expected_mult),
        )
        ship = run(damaged, heading=0.0, speed=top, seconds=20, dt=2)
        assert ship.speed == pytest.approx(top * expected_mult, abs=1e-3)


def test_observe_weapons_hides_enemy_state():
    env = make_env()
    state = _place_duel(env, 8_000.0)
    obs, state, _, _, _ = env.step_env(K(3), state, _hold_and_fire(state))
    assert obs.weapons.shape == (2, MAX_SHIPS, 3, 2)
    assert float(obs.weapons[0, 0, 0, 0]) < 1.0   # side 0 sees own main ammo fraction
    assert not obs.weapons[0, 50].any()           # side 0 cannot see side 1 weapon state
    assert not obs.weapons[1, 0].any()            # side 1 cannot see side 0 weapon state
    assert float(obs.weapons[1, 50, 0, 0]) < 1.0  # side 1 sees own main ammo fraction


def test_sunk_ship_is_removed_from_obs_and_cannot_fire():
    env = make_env()
    state = _place_duel(env, 8_000.0)
    state = state._replace(health=state.health.at[50].set(0.0), alive=state.alive.at[50].set(False))
    obs, after, _, dones, info = env.step_env(K(4), state, _hold_and_fire(state))
    assert not bool(obs.mask[50])
    assert not bool(obs.ships[:, 50].any())
    assert not bool(obs.weapons[:, 50].any())
    assert not bool(info["fired"][50])
    assert bool(dones["__all__"])


def test_replay_frame_records_live_combat_state():
    env = make_env()
    state = _place_duel(env, 8_000.0)
    meta = meta_of(state, sorted(CLASSES))
    _, state, _, _, info = env.step_env(K(5), state, _hold_and_fire(state))
    frame = frame_of(state, meta)
    assert len(frame["health"]) == len(meta["ships"])
    assert len(frame["tier"]) == len(meta["ships"])
    assert len(frame["fired"]) > 0
    assert bool(info["fired"][0])


def test_combat_step_runs_under_jit_and_vmap():
    env = make_env("flotilla_action", start_kinds=("opposed",))
    _, states = jax.jit(jax.vmap(env.reset))(jax.vmap(K)(jnp.arange(3)))
    actions = {
        "heading": jnp.round(states.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full((3, MAX_SHIPS), 25, jnp.int32),
        "weapon_target": jnp.full((3, MAX_SHIPS, 2), TARGET_NEAREST, jnp.int32),
    }
    step = jax.jit(jax.vmap(env.step_env))
    obs, after, _, _, _ = step(jax.vmap(K)(jnp.arange(10, 13)), states, actions)
    assert jnp.isfinite(after.health).all()
    assert ((after.health >= 0.0) & (after.health <= 1.0)).all()
    assert obs.weapons.shape == (3, 2, MAX_SHIPS, 3, 2)


def test_equal_duel_is_side_swap_symmetric_in_distribution():
    env = make_env(time_limit_steps=30, training_multiplier=3.0)
    base = _place_duel(env, 8_000.0, heading0=0.0, heading1=180.0)
    # Force identical class on both slots for a pure side-swap check.
    base = base._replace(
        class_id=base.class_id.at[50].set(base.class_id[0]),
        mount_present=base.mount_present.at[50].set(base.mount_present[0]),
        mount_group=base.mount_group.at[50].set(base.mount_group[0]),
        mount_ammo=base.mount_ammo.at[50].set(base.mount_ammo[0]),
        mount_max_ammo=base.mount_max_ammo.at[50].set(base.mount_max_ammo[0]),
        max_hitpoints=base.max_hitpoints.at[50].set(base.max_hitpoints[0]),
        class_stats=base.class_stats.at[50].set(base.class_stats[0]),
    )
    actions = _hold_and_fire(base, mode=TARGET_NEAREST)

    def run_one(seed):
        s = base
        for t in range(5):
            _, s, _, _, _ = env.step_env(jax.random.PRNGKey(seed * 100 + t), s, actions)
        return s.health[0], s.health[50]

    h0, h1 = jax.jit(jax.vmap(run_one))(jnp.arange(64))
    assert float(jnp.mean(h0)) == pytest.approx(float(jnp.mean(h1)), abs=0.08)


def test_default_weapon_action_holds_fire():
    env = make_env()
    state = _place_duel(env, 8_000.0)
    ammo_before = np.asarray(state.mount_ammo)
    _, after, _, _, info = env.step_env(K(9), state, {
        "heading": jnp.zeros(MAX_SHIPS, jnp.int32),
        "speed": jnp.full(MAX_SHIPS, 25, jnp.int32),
    })
    assert not bool(info["fired"].any())
    np.testing.assert_array_equal(np.asarray(after.mount_ammo), ammo_before)


def _nine_gun_arrays():
    mount = WeaponMountData("main", 16.0, 9, 1.0, 30_000.0, ((-180.0, 180.0),), 100)
    custom = dict(CLASSES)
    for name in ("fletcher", "kagero"):
        custom[name] = replace(CLASSES[name], weapons=(mount,))
    scenario = replace(
        load_scenario(DATA / "scenarios" / "destroyer_duel.yaml", custom),
        start_kinds=("opposed",), night_share=0.0, distance_m=(8_000.0, 8_000.0),
    )
    return compile_scenario(scenario, custom)


def _nine_gun_duel_state(arrays):
    state = draw_battle(K(0), arrays)
    pos = state.pos.at[0].set(jnp.array([75_000.0, 70_000.0]))
    pos = pos.at[50].set(jnp.array([75_000.0, 78_000.0]))
    heading = state.heading_deg.at[0].set(0.0).at[50].set(180.0)
    speed = jnp.zeros(state.pos.shape[0])
    state = state._replace(
        pos=pos, heading_deg=heading, speed=speed,
        mount_present=state.mount_present.at[50].set(False),
        mount_group=state.mount_group.at[50].set(-1),
        mount_ammo=state.mount_ammo.at[50].set(0),
        mount_max_ammo=state.mount_max_ammo.at[50].set(0),
        max_hitpoints=state.max_hitpoints.at[50].set(1e9),
    )
    return update_contacts(state)


def _fire_once(state, arrays, training_multiplier=1e6):
    n = state.pos.shape[0]
    targets = jnp.full((n, 3), TARGET_NEAREST, jnp.int32)
    return fire_substep(K(0), state, arrays, targets, jnp.zeros(n, bool),
                        visible(state), 0.0, 2.0, training_multiplier)


def test_salvo_fires_every_barrel():
    arrays = _nine_gun_arrays()
    after = _fire_once(_nine_gun_duel_state(arrays), arrays)
    assert int(after.impacts.pending.sum()) == 1
    assert float(after.impacts.damage_hp.sum()) == pytest.approx(9 * 16 ** 3)


def test_salvo_spends_one_round_per_barrel():
    arrays = _nine_gun_arrays()
    state = _nine_gun_duel_state(arrays)
    before = int(state.mount_ammo[0, 0])
    after = _fire_once(state, arrays)
    assert int(after.mount_ammo[0, 0]) == before - 1
    assert int(after.mount_ammo[50].sum()) == 0


def test_hit_count_follows_binomial():
    keys = jax.random.split(K(7), 2000)
    hits = jax.vmap(binomial_hits, in_axes=(0, None, 0))(
        keys, jnp.int32(9), jnp.full(2000, 0.3))
    assert float(hits.mean()) == pytest.approx(2.7, abs=0.15)


def test_shell_counters():
    arrays = _nine_gun_arrays()
    env = NavalEnv(arrays, training_multiplier=1e6)
    state = _nine_gun_duel_state(arrays)
    _, after, _, _, info = env.step_env(K(1), state, _hold_and_fire(state))
    assert info["shells_fired"].tolist() == [9, 0]
    assert info["shell_hits"].tolist() == [9, 0]
    assert after.shells_fired.tolist() == [9, 0]
    assert after.shell_hits.tolist() == [9, 0]


def test_step_reports_dropped_counts():
    env = make_env()
    state = _place_duel(env, 8_000.0)
    state = state._replace(dropped_impacts=jnp.int32(3), dropped_torpedoes=jnp.int32(2))
    _, after, _, _, info = env.step_env(K(9), state, _hold_and_fire(state))
    assert info["dropped_impacts"] == int(after.dropped_impacts) - 3
    assert info["dropped_torpedoes"] == int(after.dropped_torpedoes) - 2
    assert int(after.dropped_impacts) >= 3 and int(after.dropped_torpedoes) >= 2
