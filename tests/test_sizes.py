from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import CLASSES, DATA, duel_env
from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.schema import MAP_M, load_scenario
from navalsim.settings import TARGET_NEAREST
from navalsim.sizes import Sizes, sizes_for

K = jax.random.PRNGKey
DUEL = load_scenario(DATA / "scenarios" / "destroyer_duel.yaml", CLASSES)
FLOTILLA = load_scenario(DATA / "scenarios" / "flotilla_action.yaml", CLASSES)
FLOTILLA_ARRAYS = compile_scenario(FLOTILLA, CLASSES)


def test_sizes_for_small_scenarios():
    assert sizes_for(DUEL, CLASSES) == Sizes(1, 20, 16, 256)
    assert sizes_for(FLOTILLA, CLASSES) == Sizes(5, 100, 16, 256)


def test_sizes_are_hashable_plain_ints():
    sizes = Sizes()
    assert hash(sizes) == hash(Sizes())
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in sizes)
    assert sizes.ships == 100 and sizes.torpedoes_per_side == 512


def test_small_state_shapes():
    _, s = duel_env(sizes=Sizes(1, 20, 16, 256)).reset(K(0))
    assert s.pos.shape == (2, 2) and s.torpedoes.alive.shape == (40,)
    assert s.side.tolist() == [0, 1]
    assert s.impacts.pending.shape == (256,)


def _charge_actions(state):
    n = state.pos.shape[0]
    east = MAP_M / 2 - state.pos[:, 0]
    north = MAP_M / 2 - state.pos[:, 1]
    heading = jnp.round(jnp.degrees(jnp.arctan2(east, north))).astype(jnp.int32) % 360
    heading = jnp.where(state.alive, heading, 0)
    return {
        "heading": heading,
        "speed": jnp.where(state.alive, 74, 25).astype(jnp.int32),
        "weapon_target": jnp.full((n, 3), TARGET_NEAREST, jnp.int32),
    }


def _run_charge(env, steps=60):
    _, state = env.reset(K(0))
    step = jax.jit(env.step_env)
    for k in range(steps):
        _, state, _, _, _ = step(K(1000 + k), state, _charge_actions(state))
    return state


def test_same_seed_same_battle_at_any_size():
    small = _run_charge(duel_env(sizes=Sizes(1, 20, 16, 256)))
    full = _run_charge(duel_env(sizes=Sizes()))
    # Small side-1 slots begin at n=1, full side-1 slots at n=50.
    slot_map = jnp.array([0, 50])
    np.testing.assert_allclose(np.asarray(small.pos), np.asarray(full.pos[slot_map]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(small.health), np.asarray(full.health[slot_map]), atol=1e-5)
    assert small.mount_ammo.tolist() == full.mount_ammo[slot_map].tolist()
    assert small.alive.tolist() == full.alive[slot_map].tolist()
    assert int(small.t) == int(full.t)
    assert int(small.torpedoes.alive.sum()) == int(full.torpedoes.alive.sum())


def test_sizes_too_small_is_rejected():
    with pytest.raises(ValueError, match="1.*5"):
        NavalEnv(FLOTILLA_ARRAYS, sizes=Sizes(1, 100, 16, 256))


def test_env_num_agents_follows_sizes():
    assert duel_env(sizes=Sizes(1, 20, 16, 256)).num_agents == 2
    assert duel_env().num_agents == 100
