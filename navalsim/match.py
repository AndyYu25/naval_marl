"""Batch scripted matches, round-robin tables, and the simulator gate CLI."""

import argparse
import itertools
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.policy_io import PolicyAction, ship_inputs, to_env_actions
from navalsim.reward import outcome as battle_outcome
from navalsim.reward import points_destroyed
from navalsim.schema import load_classes, load_scenario
from navalsim.scripts import SCRIPTS
from navalsim.settings import DEFAULT_TRAINING_MULTIPLIER
from navalsim.sighting import side_sightings
from navalsim.sizes import sizes_for
from navalsim.state import DECISION_S


class MatchResult(NamedTuple):
    outcome: jax.Array       # [B, 2] int32 in {-1, 0, 1}
    points: jax.Array        # [B, 2] float32 points destroyed by each side
    contact: jax.Array       # [B] bool, some ship of a side saw an enemy
    decisive: jax.Array      # [B] bool, outcome is not a draw
    duration_s: jax.Array    # [B] float32 seconds until end
    hits_by_side: jax.Array  # [B, 2] int32 cumulative shell hits by firing side
    shells_by_side: jax.Array  # [B, 2] int32 cumulative shells fired by side
    dropped_impacts: jax.Array    # [B] int32
    dropped_torpedoes: jax.Array  # [B] int32


def _params_pair(params):
    if params is None:
        return None, None
    if isinstance(params, (tuple, list)) and len(params) == 2:
        return params[0], params[1]
    return params, params


def _tree_signature(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return (jax.tree_util.tree_structure(tree),
            tuple((getattr(leaf, "shape", ()), getattr(leaf, "dtype", type(leaf)))
                  for leaf in leaves))


def _run_play(params, keys, swap, env, fn0, fn1, max_steps):
    p0, p1 = params
    n_per = env.sizes.ships_per_side
    n_ships = 2 * n_per
    batch = keys.shape[0]
    side1 = jnp.arange(n_ships) >= n_per

    def init_one(key):
        return env.reset(key)

    obs, states = jax.vmap(init_one)(keys)

    def batch_init_carry(fn, inputs):
        init = getattr(fn, "init_carry", None)
        if init is None:
            return ()
        return jax.vmap(init)(inputs)

    init_inputs = jax.vmap(ship_inputs)(obs)
    carry0 = batch_init_carry(fn0, init_inputs)
    carry1 = batch_init_carry(fn1, init_inputs)

    contact = jnp.any(jax.vmap(side_sightings)(states), axis=(1, 2))

    def call(fn, params, carry, inputs, policy_keys):
        def one(c, inp, key):
            action, new_carry = fn(params, c, inp, key)
            return new_carry, action

        return jax.vmap(one)(carry, inputs, policy_keys)

    def combine(a, b):
        mask = side1.reshape((1, n_ships) + (1,) * (a.ndim - 2))
        side_zero = jnp.where(swap, b, a)
        side_one = jnp.where(swap, a, b)
        return jnp.where(mask, side_one, side_zero)

    def step(carry, step_idx):
        state, observation, c0, c1, seen = carry
        inputs = jax.vmap(ship_inputs)(observation)
        step_keys = jax.vmap(lambda key: jax.random.fold_in(key, step_idx))(keys)
        key0 = jax.vmap(lambda key: jax.random.fold_in(key, 1))(step_keys)
        key1 = jax.vmap(lambda key: jax.random.fold_in(key, 2))(step_keys)
        c0_next, action0 = call(fn0, p0, c0, inputs, key0)
        c1_next, action1 = call(fn1, p1, c1, inputs, key1)
        action = PolicyAction(
            turn=combine(action0.turn, action1.turn),
            speed=combine(action0.speed, action1.speed),
            target=combine(action0.target, action1.target),
        )
        env_actions = jax.vmap(to_env_actions)(action, observation)
        env_keys = jax.vmap(lambda key: jax.random.fold_in(key, 0))(step_keys)
        next_obs, next_states, _, _, _ = jax.vmap(env.step_env)(
            env_keys, state, env_actions)

        def freeze(old, new):
            mask = state.done.reshape((batch,) + (1,) * (old.ndim - 1))
            return jnp.where(mask, old, new)

        state = jax.tree_util.tree_map(freeze, state, next_states)
        observation = jax.tree_util.tree_map(freeze, observation, next_obs)
        seen = seen | jnp.any(jax.vmap(side_sightings)(state), axis=(1, 2))
        return (state, observation, c0_next, c1_next, seen), None

    (states, _, _, _, contact), _ = jax.lax.scan(
        step, (states, obs, carry0, carry1, contact), jnp.arange(max_steps))

    outcomes = jax.vmap(battle_outcome)(states)
    return MatchResult(
        outcome=outcomes,
        points=jax.vmap(points_destroyed)(states),
        contact=contact.astype(bool),
        decisive=(outcomes[:, 0] != 0),
        duration_s=states.t.astype(jnp.float32),
        hits_by_side=states.shell_hits,
        shells_by_side=states.shells_fired,
        dropped_impacts=states.dropped_impacts,
        dropped_torpedoes=states.dropped_torpedoes,
    )


def play(env, policies, params, keys, *, swap_sides=False):
    """Play a batch of battles (one key per battle), freezing each once done.

    policies = (side0_fn, side1_fn), each called as
    (params[side], carry, inputs, key) -> (PolicyAction, carry).
    Only each side's own slots are used from its action.
    swap_sides=True applies side1_fn's actions to side0 and vice versa without
    recompiling the same policy pair.
    """
    fn0, fn1 = policies
    p0, p1 = _params_pair(params)
    keys = jnp.asarray(keys)
    if keys.ndim == 1:
        keys = keys[None, :]
    if keys.ndim != 2 or keys.shape[-1] != 2:
        raise ValueError(f"keys must be PRNGKeys with shape [B, 2], got {keys.shape}")
    max_steps = int(np.asarray(env.arrays.time_limit_s)) // DECISION_S
    if max_steps <= 0:
        raise ValueError("scenario time limit must allow at least one decision step")

    cache = getattr(env, "_match_cache", None)
    if cache is None:
        cache = {}
        setattr(env, "_match_cache", cache)
    cache_key = (fn0, fn1, _tree_signature((p0, p1)),
                 keys.shape, str(keys.dtype), max_steps)
    compiled = cache.get(cache_key)
    if compiled is None:
        def run(params_, keys_, swap_):
            return _run_play(params_, keys_, swap_, env, fn0, fn1, max_steps)

        compiled = jax.jit(run)
        cache[cache_key] = compiled
    return compiled((p0, p1), keys, jnp.asarray(swap_sides, bool))


def _keys_for(seeds):
    if isinstance(seeds, (int, np.integer)):
        if int(seeds) <= 0:
            raise ValueError("seeds must be positive")
        return jnp.stack([jax.random.PRNGKey(i) for i in range(int(seeds))])
    array = jnp.asarray(seeds)
    if array.ndim == 2 and array.shape[-1] == 2:
        return array
    if array.ndim == 1:
        values = np.asarray(seeds).tolist()
        return jnp.stack([jax.random.PRNGKey(int(value)) for value in values])
    raise ValueError(f"seeds must be a count or key array, got shape {array.shape}")


def round_robin(env, names, seeds):
    """Play every unordered pair of scripts on both sides for the same seeds."""
    names = tuple(names)
    keys = _keys_for(seeds)
    n_keys = int(keys.shape[0])
    scores = {name: {"wins": 0, "draws": 0, "losses": 0, "games": 0,
                     "win_share": 0.0} for name in names}
    pairs = []
    all_contact = []
    all_decisive = []
    all_duration = []
    all_hits = []
    all_shells = []
    dropped_impacts = 0
    dropped_torpedoes = 0

    for i, j in itertools.combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        base = play(env, (SCRIPTS[a], SCRIPTS[b]), (None, None), keys)
        swapped = play(env, (SCRIPTS[a], SCRIPTS[b]), (None, None), keys,
                       swap_sides=True)
        a_outcome = np.concatenate([
            np.asarray(base.outcome[:, 0]),
            np.asarray(swapped.outcome[:, 1]),
        ])
        a_wins = int(np.sum(a_outcome > 0))
        draws = int(np.sum(a_outcome == 0))
        b_wins = int(np.sum(a_outcome < 0))
        games = int(a_outcome.size)
        contact = np.concatenate([np.asarray(base.contact), np.asarray(swapped.contact)])
        decisive = np.concatenate([np.asarray(base.decisive), np.asarray(swapped.decisive)])
        duration = np.concatenate([np.asarray(base.duration_s), np.asarray(swapped.duration_s)])
        hits = np.asarray(base.hits_by_side).sum(axis=0) + np.asarray(swapped.hits_by_side).sum(axis=0)
        shells = (np.asarray(base.shells_by_side).sum(axis=0)
                  + np.asarray(swapped.shells_by_side).sum(axis=0))
        drops_i = int(np.asarray(base.dropped_impacts).sum()
                      + np.asarray(swapped.dropped_impacts).sum())
        drops_t = int(np.asarray(base.dropped_torpedoes).sum()
                      + np.asarray(swapped.dropped_torpedoes).sum())

        pair = {
            "a": a, "b": b, "games": games,
            "a_wins": a_wins, "draws": draws, "b_wins": b_wins,
            "a_win_share": (a_wins + 0.5 * draws) / games,
            "contact_rate": float(contact.mean()),
            "decisive_rate": float(decisive.mean()),
            "mean_duration_s": float(duration.mean()),
            "mean_decisive_duration_s": float(duration[decisive].mean()) if decisive.any() else 0.0,
            "hits": int(hits.sum()), "shells": int(shells.sum()),
            "hit_rate": float(hits.sum() / shells.sum()) if shells.sum() else 0.0,
            "dropped_impacts": drops_i, "dropped_torpedoes": drops_t,
        }
        pairs.append(pair)

        for name, wins, losses in ((a, a_wins, b_wins), (b, b_wins, a_wins)):
            row = scores[name]
            row["wins"] += wins
            row["draws"] += draws
            row["losses"] += losses
            row["games"] += games
        for name in (a, b):
            row = scores[name]
            row["win_share"] = (row["wins"] + 0.5 * row["draws"]) / row["games"]

        all_contact.append(contact)
        all_decisive.append(decisive)
        all_duration.append(duration)
        all_hits.append(hits)
        all_shells.append(shells)
        dropped_impacts += drops_i
        dropped_torpedoes += drops_t

    if all_contact:
        contact = np.concatenate(all_contact)
        decisive = np.concatenate(all_decisive)
        duration = np.concatenate(all_duration)
        hits = np.sum(all_hits, axis=0)
        shells = np.sum(all_shells, axis=0)
        summary_contact = float(contact.mean())
        summary_decisive = float(decisive.mean())
        summary_duration = float(duration.mean())
        summary_decisive_duration = float(duration[decisive].mean()) if decisive.any() else 0.0
        games = int(contact.size)
    else:
        summary_contact = summary_decisive = summary_duration = 0.0
        summary_decisive_duration = 0.0
        hits = np.zeros(2)
        shells = np.zeros(2)
        games = 0
    total_hits = int(np.sum(hits))
    total_shells = int(np.sum(shells))
    return {
        "games": games,
        "pairs": pairs,
        "scores": scores,
        "contact_rate": summary_contact,
        "decisive_rate": summary_decisive,
        "mean_duration_s": summary_duration,
        "mean_decisive_duration_s": summary_decisive_duration,
        "hits": total_hits,
        "shells": total_shells,
        "hit_rate": total_hits / total_shells if total_shells else 0.0,
        "dropped_impacts": int(dropped_impacts),
        "dropped_torpedoes": int(dropped_torpedoes),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="destroyer_duel")
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--multiplier", type=float, default=DEFAULT_TRAINING_MULTIPLIER)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    classes = load_classes(root / "data" / "classes")
    scenario = load_scenario(root / "data" / "scenarios" / f"{args.scenario}.yaml", classes)
    arrays = compile_scenario(scenario, classes)
    env = NavalEnv(arrays, training_multiplier=args.multiplier,
                   sizes=sizes_for(scenario, classes))
    table = round_robin(env, tuple(SCRIPTS), args.seeds)
    print(json.dumps({"scenario": args.scenario, "multiplier": args.multiplier,
                      "seeds": args.seeds, **table}, indent=2))


if __name__ == "__main__":
    main()
