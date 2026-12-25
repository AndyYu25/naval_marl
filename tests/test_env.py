from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import Y0, advance, blank, place, two_ships
from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.observe import FEATURE, observe, ship_view
from navalsim.schema import load_classes, load_scenario
from navalsim.sighting import update_contacts

DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(DATA / "classes")
K = jax.random.PRNGKey


def make_env(name="destroyer_duel", **changes):
    changes = {"start_kinds": ("opposed",), "night_share": 0.0, **changes}
    scenario = replace(load_scenario(DATA / "scenarios" / f"{name}.yaml", CLASSES), **changes)
    return NavalEnv(compile_scenario(scenario, CLASSES))


def hold(state):
    """Orders that keep every ship doing what it is doing."""
    return {"heading": jnp.round(state.heading_deg).astype(int) % 360,
            "speed": jnp.round(state.speed * 2).astype(int) + 25}


def orders(heading, speed):
    return {"heading": jnp.full(100, heading), "speed": jnp.full(100, speed)}


@pytest.fixture(scope="module")
def duel():
    return make_env()


def test_step_is_20_seconds(duel):
    _, s = duel.reset(K(0))
    assert duel.step_env(K(1), s, hold(s))[1].t == 20


def test_empty_slots_are_zero(duel):
    obs, _ = duel.reset(K(0))
    assert not obs.mask[1] and not obs.ships[:, 1].any() and not obs.contacts[:, 1].any()


def test_unseen_enemy_is_hidden(duel):
    obs, _ = duel.reset(K(0))        # starts beyond sight
    assert not obs.sees[0, 50]
    assert not obs.ships[0, 50].any() and not obs.contacts[0, 50].any()
    assert obs.ships[0, 0, FEATURE["present"]] == 1


def test_enemy_health_is_only_a_tier():
    state = two_ships(5_000)
    state = state._replace(health=state.health.at[50].set(0.4))
    obs = observe(state)
    theirs, own = obs.ships[0, 50], obs.ships[1, 50]
    assert theirs[FEATURE["health"]] == 0
    assert theirs[FEATURE["tier"]] == pytest.approx(2 / 3)     # moderate
    assert own[FEATURE["health"]] == pytest.approx(0.4)


def test_contact_keeps_the_tier_seen_at_the_time():
    state = two_ships(10_000)
    state = update_contacts(state._replace(health=state.health.at[50].set(0.4)))
    state = state._replace(pos=state.pos.at[50, 1].set(Y0 + 60_000),
                           health=state.health.at[50].set(0.1))
    contact = observe(advance(state, steps=3)).contacts[0, 50]
    assert contact[FEATURE["present"]] == 1 and contact[FEATURE["tier"]] == pytest.approx(2 / 3)


def test_sighting_is_not_shared_instantly():
    state = place(two_ships(10_000), 1, y=Y0 - 15_000)   # 25 km from the enemy
    state = update_contacts(state)
    seer, present_seer = ship_view(observe(state), 0)
    _, present_blind = ship_view(observe(state), 1)
    assert present_seer[50] and not present_blind[50]

    later = observe(advance(state, steps=3))
    row, present = ship_view(later, 1)
    assert present[50] and row[50, FEATURE["age"]] > 0
    assert ship_view(later, 0)[0][50, FEATURE["age"]] == 0


def test_absent_ship_has_an_empty_view():
    state = advance(update_contacts(two_ships(10_000)), steps=3)
    entities, present = ship_view(observe(state), 7)
    assert not present.any() and not entities.any()


@pytest.mark.parametrize("field", ["alive", "withdrawn"])
def test_sunk_or_withdrawn_ship_is_masked(field):
    state = two_ships(5_000)
    state = state._replace(**{field: getattr(state, field).at[50].set(field == "withdrawn")})
    obs = observe(state)
    assert not obs.mask[50] and not obs.ships[:, 50].any()


def test_actions_map_to_heading_and_speed(duel):
    _, s = duel.reset(K(0))
    north_full = duel.step_env(K(1), s, orders(0, 74))[1]
    stop = duel.step_env(K(1), s, orders(0, 25))[1]
    assert north_full.speed[0] > s.speed[0] > stop.speed[0]


def test_out_of_range_actions_are_wrapped_and_clipped(duel):
    _, s = duel.reset(K(0))
    wild = duel.step_env(K(1), s, orders(450, 999))[1]
    sane = duel.step_env(K(1), s, orders(90, 74))[1]
    np.testing.assert_allclose(wild.pos, sane.pos)
    np.testing.assert_allclose(wild.heading_deg, sane.heading_deg)


def test_rewards_are_ship_shaped_and_zero_sum(duel):
    obs, s = duel.reset(K(0))
    _, _, rewards, _, info = duel.step_env(K(1), s, hold(s))
    assert rewards.shape == (100,)
    assert np.isfinite(np.asarray(rewards)).all()
    team = info["team_reward"]
    np.testing.assert_allclose(np.asarray(team[0]), -np.asarray(team[1]), atol=1e-6)
    empty = ~np.asarray(obs.mask)
    assert not np.asarray(rewards)[empty].any()


def run_steps(env, steps):
    _, state = env.reset(K(0))
    out = None
    for i in range(steps):
        out = env.step_env(K(i), state, hold(state))
        state = out[1]
    return out


def test_ends_at_time_limit():                       # limit 3 steps
    env = make_env(time_limit_steps=3)
    assert not run_steps(env, 2)[3]["__all__"]
    assert run_steps(env, 3)[3]["__all__"]


def test_ends_when_a_side_is_gone(duel):
    _, s = duel.reset(K(0))
    s = s._replace(alive=s.alive.at[50].set(False))
    dones = duel.step_env(K(1), s, hold(s))[3]
    assert dones["__all__"] and dones["ships"].all()


def test_runs_under_jit_and_vmap():
    env = make_env("fleet_action", start_kinds=("opposed", "meeting"))
    _, states = jax.jit(jax.vmap(env.reset))(jax.vmap(K)(jnp.arange(3)))
    step = jax.jit(jax.vmap(env.step_env, in_axes=(None, 0, None)))
    obs, after, _, dones, _ = step(K(0), states, orders(0, 74))
    assert after.t.shape == (3,) and obs.sees.shape == (3, 100, 100)
    assert not dones["__all__"].any()
