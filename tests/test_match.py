import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import duel_env
from navalsim.match import play, round_robin
from navalsim.scripts import SCRIPTS
from navalsim.sizes import Sizes

K = jax.random.PRNGKey
SMALL = Sizes(1, 20, 16, 256)


def _keys(n):
    return jnp.stack([K(i) for i in range(n)])


def _small_env(**kwargs):
    options = {"sizes": SMALL, "time_limit_steps": 12, "distance_m": (8_000.0, 8_000.0)}
    options.update(kwargs)
    return duel_env(**options)


def test_same_keys_give_same_result():
    env = _small_env()
    policies = (SCRIPTS["charge"], SCRIPTS["charge"])
    a = play(env, policies, (None, None), _keys(2))
    b = play(env, policies, (None, None), _keys(2))
    jax.tree_util.tree_map(np.testing.assert_array_equal, a, b)
    assert a.outcome.shape == (2, 2)
    assert a.points.shape == (2, 2)
    assert a.contact.shape == (2,)
    assert a.decisive.shape == (2,)
    assert a.duration_s.shape == (2,)
    assert a.hits_by_side.shape == (2, 2)
    assert a.shells_by_side.shape == (2, 2)
    assert bool(((a.duration_s > 0) & (a.duration_s <= 240)).all())
    assert not bool((a.duration_s == 240).all())  # early finishes freeze at done


def test_swapped_policies_on_mirrored_seeds_negate_outcome_in_distribution():
    env = _small_env(time_limit_steps=40, distance_m=(8_000.0, 8_000.0))
    keys = _keys(64)
    a = play(env, (SCRIPTS["charge"], SCRIPTS["gun_line"]), (None, None), keys)
    b = play(env, (SCRIPTS["gun_line"], SCRIPTS["charge"]), (None, None), keys)
    # Battle outcomes under swapped policies should mirror; sampling noise is
    # allowed, so compare 64-seed means rather than individual battles.
    diff = np.asarray(a.outcome[:, 0] + b.outcome[:, 0], np.float32)
    assert abs(float(diff.mean())) < 0.25
    assert bool(a.decisive.any())


def test_swap_sides_flag_matches_swapped_policies():
    env = _small_env()
    keys = _keys(3)
    b = play(env, (SCRIPTS["charge"], SCRIPTS["gun_line"]), (None, None), keys,
             swap_sides=True)
    c = play(env, (SCRIPTS["gun_line"], SCRIPTS["charge"]), (None, None), keys)
    np.testing.assert_array_equal(np.asarray(b.outcome), np.asarray(c.outcome))
    np.testing.assert_array_equal(np.asarray(b.points), np.asarray(c.points))
    np.testing.assert_array_equal(np.asarray(b.duration_s), np.asarray(c.duration_s))


def test_round_robin_reports_games_and_zero_drops():
    env = _small_env(time_limit_steps=4)
    table = round_robin(env, ("charge", "gun_line", "focus_fire"), 2)
    assert table["games"] == 3 * 2 * 2  # three pairs, both sides, two seeds
    scores = table["scores"]
    assert set(scores) == {"charge", "gun_line", "focus_fire"}
    for name, row in scores.items():
        assert row["games"] == 2 * 2 * 2
        assert row["wins"] + row["draws"] + row["losses"] == row["games"]
        assert 0.0 <= row["win_share"] <= 1.0
    for row in table["pairs"]:
        assert row["games"] == 4
        assert row["a_wins"] + row["draws"] + row["b_wins"] == 4
    assert table["dropped_impacts"] == 0
    assert table["dropped_torpedoes"] == 0
    assert 0.0 <= table["contact_rate"] <= 1.0
    assert 0.0 <= table["decisive_rate"] <= 1.0
    assert table["shells"] >= 0 and table["hits"] >= 0
