"""Reproducible compiled environment throughput benchmark."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.policy_io import ship_inputs, to_env_actions
from navalsim.schema import load_classes, load_scenario
from navalsim.scripts import charge
from navalsim.sizes import Sizes, sizes_for


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu", "tpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=50, help="timed decision steps per battle")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", default="fleet_action")
    parser.add_argument("--sized", action="store_true",
                        help="size arrays to the scenario and fly Charge on both sides")
    args = parser.parse_args(argv)
    for name in ("batch_size", "steps"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be zero or positive")
    return args


def _workload(batch_size, steps, device, seed, scenario_name="fleet_action", sized=False):
    root = Path(__file__).resolve().parent.parent
    classes = load_classes(root / "data" / "classes")
    scenario = load_scenario(root / "data" / "scenarios" / f"{scenario_name}.yaml", classes)
    sizes = sizes_for(scenario, classes) if sized else Sizes()
    device_obj = jax.devices(device)[0]
    arrays = jax.device_put(compile_scenario(scenario, classes), device_obj)
    env = NavalEnv(arrays, sizes=sizes)
    keys = jax.device_put(jnp.stack([jax.random.PRNGKey(seed + i) for i in range(batch_size)]), device_obj)

    def simulate(batch_keys):
        obs, states = jax.vmap(env.reset)(batch_keys)
        if sized:
            def step(carry, index):
                current, current_obs = carry
                step_keys = jax.vmap(lambda key: jax.random.fold_in(key, index))(batch_keys)
                inputs = jax.vmap(ship_inputs)(current_obs)
                policy_keys = jax.vmap(lambda key: jax.random.fold_in(key, 1))(step_keys)
                actions = jax.vmap(
                    lambda inp, key: charge(None, None, inp, key)[0])(inputs, policy_keys)
                env_actions = jax.vmap(to_env_actions)(actions, current_obs)
                env_keys = jax.vmap(lambda key: jax.random.fold_in(key, 0))(step_keys)
                next_obs, next_states, _, _, _ = jax.vmap(env.step_env)(
                    env_keys, current, env_actions)
                return (next_states, next_obs), None

            (states, _), _ = jax.lax.scan(step, (states, obs), jnp.arange(steps))
            return states

        headings = jnp.round(states.heading_deg).astype(jnp.int32) % 360
        speeds = jnp.clip(jnp.round(states.speed * 2).astype(jnp.int32) + 25, 0, 74)
        actions = {"heading": headings, "speed": speeds}

        def step(carry, index):
            current, _ = carry
            step_keys = jax.vmap(lambda key: jax.random.fold_in(key, index))(batch_keys)
            next_obs, next_states, _, _, _ = jax.vmap(env.step_env)(step_keys, current, actions)
            return (next_states, next_obs), None

        (states, _), _ = jax.lax.scan(step, (states, obs), jnp.arange(steps))
        return states

    return scenario, keys, jax.jit(simulate), device_obj, sizes


def run_benchmark(batch_size=8, warmup=5, steps=50, device="cpu", seed=0,
                  scenario_name="fleet_action", sized=False):
    if batch_size <= 0 or steps <= 0 or warmup < 0:
        raise ValueError("batch_size and steps must be positive; warmup must be nonnegative")
    scenario, keys, simulate, device_obj, sizes = _workload(
        batch_size, steps, device, seed, scenario_name, sized)

    start = time.perf_counter()
    first_states = simulate(keys)
    jax.block_until_ready(first_states.pos)
    compile_seconds = time.perf_counter() - start

    for _ in range(warmup):
        warmed = simulate(keys)
        jax.block_until_ready(warmed.pos)

    start = time.perf_counter()
    final = simulate(keys)
    jax.block_until_ready(final.pos)
    elapsed = time.perf_counter() - start

    active = np.asarray(final.alive & ~final.withdrawn).sum(axis=1).astype(int).tolist()
    ship_steps = int(sum(active) * steps)
    return {
        "platform": device_obj.platform,
        "device": device_obj.device_kind,
        "jax_version": jax.__version__,
        "scenario": scenario.name,
        "seed": seed,
        "batch_size": batch_size,
        "sized": sized,
        "sizes": sizes._asdict(),
        "allocated_slots": sizes.ships,
        "active_ships_per_battle": active,
        "timed_decision_steps": steps,
        "warmup_runs": warmup,
        "compile_seconds": compile_seconds,
        "elapsed_seconds": elapsed,
        "decisions_per_second": batch_size * steps / elapsed,
        "ship_decisions_per_second": ship_steps / elapsed,
        "final_t_seconds": np.asarray(final.t).astype(int).tolist(),
        "final_positions": np.asarray(final.pos).tolist(),
    }


def main(argv=None):
    args = parse_args(argv)
    result = run_benchmark(args.batch_size, args.warmup, args.steps,
                           args.device, args.seed, args.scenario, sized=args.sized)
    summary = {key: value for key, value in result.items()
               if key not in ("final_t_seconds", "final_positions")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
