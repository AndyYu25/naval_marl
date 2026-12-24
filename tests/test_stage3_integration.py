"""End-to-end Stage 3 integration tests for torpedoes, collisions, obs, and replays."""

import gzip
import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import X0, Y0, blank, place
from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.observe import observe
from navalsim.replay import frame_of, meta_of, read_replay, write_replay
from navalsim.schema import MAP_M, WeaponMountData, load_classes, load_scenario
from navalsim.settings import (
    GROUP_TORPEDO, MAX_OBS_TORPEDOES, TARGET_HOLD, TARGET_NEAREST,
    TORPEDO_CAPACITY_PER_SIDE,
)
from navalsim.sighting import update_contacts
from navalsim.state import MAX_SHIPS, STAT
from navalsim.torpedoes import empty_torpedo_pool

DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(DATA / "classes")
K = jax.random.PRNGKey


def make_env(name="destroyer_duel", classes=None, training_multiplier=3.0, **changes):
    cls_map = CLASSES if classes is None else classes
    changes = {"start_kinds": ("opposed",), "night_share": 0.0, **changes}
    scenario = replace(load_scenario(DATA / "scenarios" / f"{name}.yaml", cls_map), **changes)
    return NavalEnv(compile_scenario(scenario, cls_map), training_multiplier=training_multiplier)


def _place_duel(env, distance_m, heading0=0.0, heading1=180.0, key=K(0)):
    _, state = env.reset(key)
    pos = state.pos.at[0].set(jnp.array([75_000.0, Y0]))
    pos = pos.at[50].set(jnp.array([75_000.0, Y0 + distance_m]))
    hdg = state.heading_deg.at[0].set(heading0).at[50].set(heading1)
    spd = jnp.zeros(MAX_SHIPS)
    state = update_contacts(state._replace(pos=pos, heading_deg=hdg, speed=spd))
    return state


def _weapon_target_3col(torp_mode):
    wt = jnp.full((MAX_SHIPS, 3), TARGET_HOLD, jnp.int32)
    return wt.at[:, GROUP_TORPEDO].set(torp_mode)


def test_end_to_end_torpedo_duel_launches_travels_and_damages():
    env = make_env(time_limit_steps=60)
    # Broadside to each other so a 10-tube centred spread crosses the 115 m hull.
    state = _place_duel(env, 6_000.0, heading0=90.0, heading1=90.0)
    actions = {
        "heading": jnp.round(state.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full(MAX_SHIPS, 25, jnp.int32),  # stop
        "weapon_target": _weapon_target_3col(TARGET_NEAREST),
    }
    step = jax.jit(env.step_env)
    launched = 0
    hits = 0
    for k in range(25):
        _, state, _, _, info = step(K(100 + k), state, actions)
        assert not bool(info["fired"].any())  # guns held
        launched += int(info["torpedoes_launched"])
        hits += int(info["torpedo_hits"])
        if k == 0:
            assert int(info["torpedoes_launched"]) > 0
            assert bool(state.torpedoes.alive.any())
        if k < 10:
            assert bool(state.torpedoes.alive.any())
        if hits > 0 and min(float(state.health[0]), float(state.health[50])) < 1.0:
            break
    assert launched > 0
    assert hits > 0
    assert min(float(state.health[0]), float(state.health[50])) < 1.0
    assert ((state.health >= 0.0) & (state.health <= 1.0)).all()


def test_two_column_weapon_target_holds_torpedoes_and_rejects_bad_shape():
    env = make_env()
    state = _place_duel(env, 8_000.0)
    actions = {
        "heading": jnp.round(state.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full(MAX_SHIPS, 25, jnp.int32),
        "weapon_target": jnp.full((MAX_SHIPS, 2), TARGET_NEAREST, jnp.int32),
    }
    _, after, _, _, info = env.step_env(K(1), state, actions)
    assert int(info["torpedoes_launched"]) == 0
    assert not bool(after.torpedoes.alive.any())
    assert int(info["torpedo_hits"]) == 0

    bad_actions = {**actions, "weapon_target": jnp.full((MAX_SHIPS, 4), TARGET_NEAREST, jnp.int32)}
    with pytest.raises(ValueError):
        env.step_env(K(2), state, bad_actions)


def test_observe_weapons_three_groups_and_torpedoes_enemy_first_privacy():
    state = place(blank(), 0, x=X0, y=Y0)
    state = place(state, 50, x=X0, y=Y0 + 3_000.0)
    state = state._replace(
        mount_present=state.mount_present.at[0, 0].set(True),
        mount_group=state.mount_group.at[0, 0].set(GROUP_TORPEDO),
        mount_ammo=state.mount_ammo.at[0, 0].set(10),
        mount_max_ammo=state.mount_max_ammo.at[0, 0].set(20),
        mount_ready_at_s=state.mount_ready_at_s.at[0, 0].set(15.0),
        t=jnp.int32(5),
    )
    pool = empty_torpedo_pool()
    n_friend = 70
    fidx = np.arange(n_friend)
    pool = pool._replace(
        pos=pool.pos.at[fidx].set(jnp.tile(jnp.array([X0, Y0], jnp.float32), (n_friend, 1))),
        vel=pool.vel.at[fidx].set(jnp.tile(jnp.array([0.0, 10.0], jnp.float32), (n_friend, 1))),
        remaining_range_m=pool.remaining_range_m.at[fidx].set(5_000.0),
        warhead_hp=pool.warhead_hp.at[fidx].set(500.0),
        spot_range_m=pool.spot_range_m.at[fidx].set(1_500.0),
        shooter=pool.shooter.at[fidx].set(0),
        side=pool.side.at[fidx].set(0),
        cleared_shooter=pool.cleared_shooter.at[fidx].set(True),
        torp_id=pool.torp_id.at[fidx].set(jnp.arange(n_friend, dtype=jnp.int32)),
        alive=pool.alive.at[fidx].set(True),
    )
    eidx = np.array([TORPEDO_CAPACITY_PER_SIDE, TORPEDO_CAPACITY_PER_SIDE + 1])
    pool = pool._replace(
        pos=pool.pos.at[eidx].set(jnp.array([[X0, Y0 + 1_000.0], [X0, Y0 + 3_000.0]], jnp.float32)),
        vel=pool.vel.at[eidx].set(jnp.array([[0.0, -15.0], [0.0, -15.0]], jnp.float32)),
        remaining_range_m=pool.remaining_range_m.at[eidx].set(5_000.0),
        warhead_hp=pool.warhead_hp.at[eidx].set(1_000.0),
        spot_range_m=pool.spot_range_m.at[eidx].set(1_500.0),
        shooter=pool.shooter.at[eidx].set(50),
        side=pool.side.at[eidx].set(1),
        cleared_shooter=pool.cleared_shooter.at[eidx].set(True),
        torp_id=pool.torp_id.at[eidx].set(jnp.array([70, 71], jnp.int32)),
        alive=pool.alive.at[eidx].set(True),
    )
    obs = observe(state._replace(torpedoes=pool))
    assert obs.weapons.shape == (2, MAX_SHIPS, 3, 2)
    assert float(obs.weapons[0, 0, 2, 0]) == pytest.approx(0.5)
    assert float(obs.weapons[0, 0, 2, 1]) == pytest.approx(10.0)
    assert not obs.weapons[0, 0, 0].any() and not obs.weapons[0, 0, 1].any()
    assert not obs.weapons[0, 50].any()
    assert not obs.weapons[1, 0].any()

    assert obs.torpedoes.shape == (2, MAX_OBS_TORPEDOES, 6)
    row0 = np.asarray(obs.torpedoes[0, 0])
    assert row0[0] == pytest.approx(1.0)
    assert row0[1] == pytest.approx(X0 / MAP_M, abs=1e-6)
    assert row0[2] == pytest.approx((Y0 + 1_000.0) / MAP_M, abs=1e-6)
    assert row0[3] == pytest.approx(0.0)
    assert row0[4] == pytest.approx(-15.0 / 30.0, abs=1e-6)
    assert row0[5] == pytest.approx(0.0)  # spotted enemy, not friendly

    side0 = np.asarray(obs.torpedoes[0])
    present = side0[:, 0] > 0.5
    enemy_present = present & (side0[:, 5] < 0.5)
    friendly_present = present & (side0[:, 5] > 0.5)
    assert int(enemy_present.sum()) == 1
    assert int(friendly_present.sum()) == MAX_OBS_TORPEDOES - 1
    assert int(present.sum()) == MAX_OBS_TORPEDOES
    unseen_y = (Y0 + 3_000.0) / MAP_M
    assert not np.any(np.isclose(side0[present, 2], unseen_y, atol=1e-4))

    side1 = np.asarray(obs.torpedoes[1])
    seen1 = side1[side1[:, 0] > 0.5]
    assert len(seen1) == 2  # own torpedoes are always visible
    assert np.all(seen1[:, 5] > 0.5)

    # Even after side 1 loses all active ships, its own torpedoes stay visible.
    dead1 = state._replace(alive=state.alive.at[50].set(False))
    dead_side1 = np.asarray(observe(dead1._replace(torpedoes=pool)).torpedoes[1])
    gone_rows = dead_side1[dead_side1[:, 0] > 0.5]
    assert len(gone_rows) == 2
    assert np.all(gone_rows[:, 5] > 0.5)


def test_replay_frame_includes_torpedo_tracks_and_empty_list(tmp_path):
    empty_state = place(blank(), 0, x=X0, y=Y0)
    empty_state = place(empty_state, 50, x=X0, y=Y0 + 8_000.0)
    meta = meta_of(empty_state, sorted(CLASSES))
    empty_frame = frame_of(empty_state, meta)
    assert empty_frame["torpedoes"] == []

    env = make_env()
    state = _place_duel(env, 8_000.0, heading0=0.0, heading1=180.0)
    actions = {
        "heading": jnp.round(state.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full(MAX_SHIPS, 25, jnp.int32),
        "weapon_target": _weapon_target_3col(TARGET_NEAREST),
    }
    _, after, _, _, _ = env.step_env(K(7), state, actions)
    frame = frame_of(after, meta)
    entries = frame["torpedoes"]
    assert len(entries) > 0
    assert all(len(e) == 6 for e in entries)
    ids = [e[0] for e in entries]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert {e[1] for e in entries} <= {0, 1}
    for _, _, x, y, hdg, spd in entries:
        assert 0.0 <= x <= MAP_M and 0.0 <= y <= MAP_M
        assert 0.0 <= hdg < 360.0
        assert spd > 0.0

    pool = after.torpedoes
    alive = np.flatnonzero(np.asarray(pool.alive))
    order = alive[np.argsort(np.asarray(pool.torp_id)[alive], kind="stable")]
    world = np.asarray(pool.pos)[order]
    assert len(order) == len(entries)
    for entry, (x, y) in zip(entries, world):
        assert entry[2] == pytest.approx(round(float(x), 1), abs=1e-6)
        assert entry[3] == pytest.approx(round(float(y), 1), abs=1e-6)

    path = tmp_path / "stage3.json.gz"
    write_replay(path, [frame], meta)
    meta_back, frames_back = read_replay(path)
    assert meta_back == meta
    assert frames_back == [frame]

    legacy_path = tmp_path / "legacy.json.gz"
    legacy_frame = {k: v for k, v in empty_frame.items() if k != "torpedoes"}
    with gzip.open(legacy_path, "wt", encoding="utf-8") as f:
        json.dump({"version": 1, "meta": meta, "frames": [legacy_frame]}, f)
    legacy_meta, legacy_frames = read_replay(legacy_path)
    assert legacy_meta == meta
    assert legacy_frames == [legacy_frame]


def test_stage3_runs_under_jit_and_vmap():
    env = make_env("flotilla_action", start_kinds=("opposed",))
    _, states = jax.jit(jax.vmap(env.reset))(jax.vmap(K)(jnp.arange(3)))
    actions = {
        "heading": jnp.round(states.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full((3, MAX_SHIPS), 25, jnp.int32),
        "weapon_target": jnp.full((3, MAX_SHIPS, 3), TARGET_NEAREST, jnp.int32),
    }
    step = jax.jit(jax.vmap(env.step_env))
    obs, after, _, _, info = step(jax.vmap(K)(jnp.arange(20, 23)), states, actions)
    assert jnp.isfinite(after.health).all()
    assert ((after.health >= 0.0) & (after.health <= 1.0)).all()
    assert obs.weapons.shape == (3, 2, MAX_SHIPS, 3, 2)
    assert obs.torpedoes.shape == (3, 2, MAX_OBS_TORPEDOES, 6)
    assert info["torpedoes_launched"].shape == (3,)
    assert info["torpedo_hits"].shape == (3,)
    assert info["collisions"].shape == (3,)


def test_mirrored_torpedo_duel_is_side_swap_symmetric():
    mount = WeaponMountData(
        "torpedo", 21.0, 1, 1.0, 11_000.0, ((-180.0, 180.0),), 1,
        warhead_damage=400.0, spread_deg=0.0,
    )
    solo = replace(CLASSES["fletcher"], weapons=(mount,))
    custom = dict(CLASSES)
    custom["fletcher"] = solo
    custom["kagero"] = solo
    env = make_env(classes=custom, time_limit_steps=60)
    state = _place_duel(env, 3_000.0, heading0=0.0, heading1=180.0)
    actions = {
        "heading": jnp.round(state.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full(MAX_SHIPS, 25, jnp.int32),
        "weapon_target": _weapon_target_3col(TARGET_NEAREST),
    }
    step = jax.jit(env.step_env)
    launched = 0
    hits = 0
    for k in range(10):
        _, state, _, _, info = step(K(200 + k), state, actions)
        launched += int(info["torpedoes_launched"])
        hits += int(info["torpedo_hits"])
    assert launched == 2
    assert hits == 2
    assert float(state.health[0]) == pytest.approx(float(state.health[50]), rel=1e-4, abs=1e-5)
    assert float(state.health[0]) < 1.0
    assert jnp.isfinite(state.health).all()
