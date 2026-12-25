"""Record a demonstration battle in which every ship steams for the middle of the map
and fires all weapon groups, including torpedoes, at the nearest visible enemy.

    python -m navalsim.demo --scenario data/scenarios/fleet_action.yaml --out demo.json.gz
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp

from navalsim.draw import compile_scenario
from navalsim.env import N_SPEEDS, NavalEnv
from navalsim.replay import frame_of, meta_of, write_replay
from navalsim.schema import MAP_M, load_classes, load_scenario
from navalsim.settings import N_WEAPON_GROUPS, TARGET_NEAREST
from navalsim.sizes import sizes_for

CLASS_DIR = Path(__file__).parent.parent / "data" / "classes"


def _toward_centre(state):
    east, north = (MAP_M / 2 - state.pos).T
    heading = jnp.round(jnp.degrees(jnp.arctan2(east, north))).astype(int) % 360
    n_ships = state.pos.shape[0]
    return {
        "heading": heading,
        "speed": jnp.full(n_ships, N_SPEEDS - 1),
        "weapon_target": jnp.full((n_ships, N_WEAPON_GROUPS), TARGET_NEAREST, jnp.int32),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    classes = load_classes(CLASS_DIR)
    scenario = load_scenario(args.scenario, classes)
    sizes = sizes_for(scenario, classes)
    env = NavalEnv(compile_scenario(scenario, classes),
                   training_multiplier=1.0, sizes=sizes)
    step = jax.jit(env.step_env)
    key = jax.random.PRNGKey(args.seed)
    _, state = env.reset(key)
    meta = meta_of(state, sorted(classes))
    frames = [frame_of(state, meta)]
    for step_idx in range(args.steps):
        step_key = jax.random.fold_in(key, step_idx)
        _, state, _, dones, _ = step(step_key, state, _toward_centre(state))
        frames.append(frame_of(state, meta))
        if dones["__all__"]:
            break
    write_replay(args.out, frames, meta)
    print(f"wrote {args.out}: {len(meta['ships'])} ships, {len(frames)} frames")


if __name__ == "__main__":
    main()
