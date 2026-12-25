from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import CLASSES, DATA, X0, Y0, blank, duel_env, place
from navalsim.combat import empty_impact_queue, enqueue_hits, resolve_due_impacts
from navalsim.reward import credit_damage, outcome, points_destroyed, ship_reward, team_reward
from navalsim.schema import MAP_M
from navalsim.settings import (
    REWARD_DAMAGE,
    REWARD_INDIVIDUAL,
    REWARD_INFO,
    REWARD_SINK,
    REWARD_WIN,
    TARGET_NEAREST,
    TARGET_HOLD,
)
from navalsim.sizes import Sizes
from navalsim.state import STAT

K = jax.random.PRNGKey


def _two_ship_state(value=100.0, max_hp=1000.0):
    state = blank()
    state = place(state, 0, x=20_000.0, y=Y0, alive=True)
    state = place(state, 50, x=120_000.0, y=Y0, alive=True)
    state = state._replace(
        point_value=state.point_value.at[0].set(value).at[50].set(value),
        max_hitpoints=state.max_hitpoints.at[0].set(max_hp).at[50].set(max_hp),
    )
    return state


def test_team_reward_is_zero_sum():
    env = duel_env(sizes=Sizes(1, 20, 16, 256), distance_m=(5_000.0, 5_000.0))
    step = jax.jit(env.step_env)
    _, state = env.reset(K(0))

    def charge_actions(s):
        east = MAP_M / 2 - s.pos[:, 0]
        north = MAP_M / 2 - s.pos[:, 1]
        heading = jnp.round(jnp.degrees(jnp.arctan2(east, north))).astype(jnp.int32) % 360
        heading = jnp.where(s.alive, heading, 0)
        return {
            "heading": heading,
            "speed": jnp.where(s.alive, 74, 25).astype(jnp.int32),
            "weapon_target": jnp.full((s.pos.shape[0], 3), TARGET_NEAREST, jnp.int32),
        }

    for k in range(100):
        was_done = bool(state.done)
        _, state, ship_reward, _, info = step(K(1000 + k), state, charge_actions(state))
        team = info["team_reward"]
        np.testing.assert_allclose(np.asarray(team[0]), -np.asarray(team[1]), atol=1e-6)
        assert np.isfinite(np.asarray(ship_reward)).all()
        assert ship_reward.shape == (2,)
        if was_done:
            assert not bool(team.any()) and not bool(ship_reward.any())
        if bool(state.done):
            # Once finished, every further step pays nothing.
            _, later, later_ship_reward, _, later_info = step(
                K(2000 + k), state, charge_actions(state))
            assert not bool(later_info["team_reward"].any())
            assert not bool(later_ship_reward.any())


def test_sinking_pays_damage_bonus_and_win():
    before = _two_ship_state()
    after = before._replace(
        health=before.health.at[50].set(0.0),
        alive=before.alive.at[50].set(False),
        done=jnp.bool_(True),
    )
    team = team_reward(before, after)
    expected = REWARD_DAMAGE + REWARD_SINK + REWARD_WIN
    assert float(team[0]) == pytest.approx(expected, abs=1e-6)
    assert float(team[1]) == pytest.approx(-expected, abs=1e-6)


def test_small_points_difference_is_a_draw():
    before = _two_ship_state(value=100.0)
    after = before._replace(health=before.health.at[50].set(0.995))
    np.testing.assert_allclose(np.asarray(points_destroyed(after)), [0.5, 0.0], atol=1e-6)
    assert outcome(after).tolist() == [0, 0]
    assert outcome(after._replace(health=after.health.at[50].set(0.0))).tolist() == [1, -1]
    assert outcome(after._replace(health=after.health.at[0].set(0.0))).tolist() == [-1, 1]


def test_overkill_credit_is_split_and_capped():
    side = jnp.array([0, 0, 1])
    point_value = jnp.array([0.0, 0.0, 1000.0])
    health_before = jnp.array([1.0, 1.0, 0.1])
    health_after = jnp.array([1.0, 1.0, 0.0])
    credit = credit_damage(
        jnp.array([0, 1], jnp.int32),
        jnp.array([2, 2], jnp.int32),
        jnp.array([300.0, 100.0]),
        side, health_before, health_after, point_value,
    )
    np.testing.assert_allclose(np.asarray(credit), [75.0, 25.0, 0.0])

    friendly = credit_damage(
        jnp.array([0, -1], jnp.int32),
        jnp.array([1, 1], jnp.int32),
        jnp.array([10.0, 90.0]),
        side, jnp.ones(3), jnp.array([1.0, 0.5, 1.0]),
        jnp.array([0.0, 100.0, 0.0]),
    )
    np.testing.assert_allclose(np.asarray(friendly), [-50.0, 0.0, 0.0])


def test_no_reward_after_done():
    env = duel_env(sizes=Sizes(1, 20, 16, 256))
    _, state = env.reset(K(0))
    finished = state._replace(done=jnp.bool_(True))
    hold = {
        "heading": jnp.round(state.heading_deg).astype(jnp.int32) % 360,
        "speed": jnp.full(state.pos.shape[0], 25, jnp.int32),
    }
    _, after, rewards, _, info = env.step_env(K(9), finished, hold)
    assert bool(after.done)
    assert not bool(rewards.any()) and not bool(info["team_reward"].any())


def test_gun_impact_credits_shooter():
    state = _two_ship_state()
    queue, _ = enqueue_hits(
        empty_impact_queue(4),
        jnp.array([[True]]), jnp.array([[50]]), jnp.array([[500.0]]),
        jnp.array([[0.0]]), jnp.array([[0]]),
    )
    after = resolve_due_impacts(state._replace(impacts=queue), 0.0)
    assert float(after.health[50]) == pytest.approx(0.5)
    assert float(after.damage_credit[0]) == pytest.approx(50.0)


def test_information_reward_tracks_sightings():
    # Ship 0's 20 km day lookouts see ship 50 at 10 km; ship 50's 5 km lookouts
    # cannot see ship 0 at the same distance.
    before = _two_ship_state()
    after = before._replace(
        pos=before.pos.at[50].set(before.pos[0] + jnp.array([0.0, 10_000.0])),
        class_stats=before.class_stats.at[50, STAT["spot_day_m"]].set(5_000.0),
    )
    team = team_reward(before, after)
    assert float(team[0]) == pytest.approx(REWARD_INFO, abs=1e-7)
    assert float(team[1]) == pytest.approx(-REWARD_INFO, abs=1e-7)


def test_collisions_credit_no_one():
    from navalsim.collisions import resolve_collisions

    state = _two_ship_state()
    state = state._replace(pos=state.pos.at[50].set(state.pos[0] + jnp.array([0.0, 50.0])),
                           speed=state.speed.at[0].set(15.0))
    hit, count = resolve_collisions(state)
    assert int(count) == 1
    assert bool((hit.health < state.health).any())
    assert not bool(hit.damage_credit.any())


def test_ship_reward_adds_individual_damage_terms():
    before = _two_ship_state()
    after = before._replace(
        health=before.health.at[50].set(0.5),
        damage_credit=before.damage_credit.at[0].set(50.0),
    )
    team = jnp.array([0.0, 0.0])
    reward = ship_reward(before, after, team)
    assert float(reward[0]) == pytest.approx(REWARD_INDIVIDUAL * 50.0 / 100.0, abs=1e-6)
    assert float(reward[50]) == pytest.approx(-REWARD_INDIVIDUAL * 50.0 / 100.0, abs=1e-6)
    assert float(reward[1]) == 0.0 and float(reward[51]) == 0.0
