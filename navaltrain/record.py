"""Scripted-battle recordings for imitation and critic training.

A recording is a directory ``<out>/<scenario>/`` holding one compressed NumPy
shard per battle (time-major sequence) plus ``manifest.json``.  Only the
teacher's ships are stored in the policy shards; the critic's ``global_state``
keeps full truth for the whole fleet.  Loading checks the public settings,
class YAML files and scenario YAML against the hash saved in the manifest.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.match import round_robin
from navalsim.observe import MAX_BATTLE_SECONDS
from navalsim.policy_io import (
    ENTITY,
    PolicyAction,
    ShipInputs,
    ship_inputs,
    to_env_actions,
)
from navalsim.schema import MAP_M, TYPES, load_classes, load_scenario
from navalsim.scripts import SCRIPTS
from navalsim.settings import (
    DEFAULT_TRAINING_MULTIPLIER,
    N_WEAPON_GROUPS,
    WEAPON_GROUPS,
)
from navalsim.sizes import sizes_for
from navalsim.state import DECISION_S, STATS, active, damage_tier

_ROOT = Path(__file__).resolve().parent.parent
_DATA = _ROOT / "data"
HELD_OUT_SEED = 1_000_000_000
DEFAULT_GAMMA = 0.999

ENTITY_SIZE = len(ENTITY)

_GLOBAL_STATS_SCALE = jnp.array([
    300.0, 40.0, 70_000.0, 25.0, 25.0, 1000.0, 0.2, 0.2, 35_000.0, 35_000.0,
    15.0, 1.0, 15.0, 1.0,
], jnp.float32)
_GLOBAL_WEAPON_SCALE = jnp.tile(
    jnp.array([40_000.0, 20.0, 18.0], jnp.float32), N_WEAPON_GROUPS)
_GLOBAL_WEAPON_NAMES = tuple(
    f"{group}_{part}" for group in WEAPON_GROUPS
    for part in ("range", "barrels", "calibre")
)
GLOBAL_FEATURES = (
    "present", "x", "y", "heading_sin", "heading_cos", "speed", "side",
    "health", "tier", "alive", "withdrawn", "point_value", "time_left", "night",
    *STATS, *(f"is_{t}" for t in TYPES), *_GLOBAL_WEAPON_NAMES,
)


class Batch(NamedTuple):
    inputs: ShipInputs       # teacher ships only, time-major
    global_state: jax.Array  # [T, 2n, len(GLOBAL_FEATURES)] full truth
    action: PolicyAction     # [T, n] / [T, n, 3] teacher actions
    alive: jax.Array         # [T, n] bool
    reset: jax.Array         # [T, n] bool, True on step 0
    returns: jax.Array       # [T, n] float32 discounted team return-to-go
    side: jax.Array = 0      # teacher's side (0 or 1)


def _public_settings():
    from navalsim import settings

    items = []
    for name in sorted(dir(settings)):
        if name.startswith("_"):
            continue
        value = getattr(settings, name)
        if isinstance(value, (bool, int, float, str, tuple, list, dict, type(None))):
            items.append((name, repr(value)))
    return items


def settings_hash(scenario_name):
    """SHA-256 over public settings constants, class YAMLs and the scenario YAML."""
    digest = hashlib.sha256()
    for name, value in _public_settings():
        digest.update(f"settings.{name}={value}\n".encode("utf-8"))
    classes_dir = _DATA / "classes"
    for path in sorted(classes_dir.glob("*.yaml")):
        digest.update(f"class:{path.name}\n".encode("utf-8"))
        digest.update(path.read_bytes())
        digest.update(b"\n")
    scenario_path = _DATA / "scenarios" / f"{scenario_name}.yaml"
    if not scenario_path.exists():
        raise ValueError(f"unknown scenario {scenario_name!r}: {scenario_path} missing")
    digest.update(f"scenario:{scenario_path.name}\n".encode("utf-8"))
    digest.update(scenario_path.read_bytes())
    return digest.hexdigest()


def global_state(state):
    """[ships, G] full-truth per-ship features for the central critic."""
    health = jnp.asarray(state.health, jnp.float32)
    n_ships = health.shape[0]
    present = active(state)
    pos = jnp.asarray(state.pos, jnp.float32)
    heading = jnp.radians(jnp.asarray(state.heading_deg, jnp.float32))
    tier = damage_tier(health)
    remaining = jnp.maximum(
        jnp.asarray(state.time_limit_s, jnp.float32)
        - jnp.asarray(state.t, jnp.float32),
        0.0,
    )
    time_left = jnp.broadcast_to(remaining / MAX_BATTLE_SECONDS, (n_ships,))
    night = jnp.broadcast_to(jnp.asarray(state.night, jnp.float32), (n_ships,))
    weapons = (jnp.asarray(state.class_weapons, jnp.float32).reshape(n_ships, -1)
               / _GLOBAL_WEAPON_SCALE)
    leading = jnp.stack([
        present.astype(jnp.float32),
        pos[:, 0] / MAP_M,
        pos[:, 1] / MAP_M,
        jnp.sin(heading),
        jnp.cos(heading),
        jnp.asarray(state.speed, jnp.float32) / 25.0,
        jnp.asarray(state.side, jnp.float32),
        health,
        tier.astype(jnp.float32) / 3.0,
        jnp.asarray(state.alive, jnp.float32),
        jnp.asarray(state.withdrawn, jnp.float32),
        jnp.asarray(state.point_value, jnp.float32) / 2000.0,
        time_left,
        night,
    ], axis=-1)
    fixed = jnp.concatenate([
        jnp.asarray(state.class_stats, jnp.float32) / _GLOBAL_STATS_SCALE,
        jax.nn.one_hot(jnp.asarray(state.type_id, jnp.int32), len(TYPES)).astype(jnp.float32),
        weapons,
    ], axis=-1)
    features = jnp.concatenate([leading, fixed], axis=-1).astype(jnp.float32)
    return jnp.where(present[:, None], features, 0.0).astype(jnp.float32)


def _script_name(fn, given="script"):
    if isinstance(given, str):
        return given
    for name, script in SCRIPTS.items():
        if script is fn:
            return name
    return getattr(fn, "__name__", "script")


def _resolve_script(script):
    if callable(script):
        fn = script
    elif isinstance(script, str) and script in SCRIPTS:
        fn = SCRIPTS[script]
    else:
        raise ValueError(
            f"unknown script {script!r}; choose from {tuple(SCRIPTS)}")
    name = script if isinstance(script, str) else _script_name(fn)
    return fn, name


def _make_env(scenario_name, multiplier=DEFAULT_TRAINING_MULTIPLIER):
    classes = load_classes(_DATA / "classes")
    scenario = load_scenario(_DATA / "scenarios" / f"{scenario_name}.yaml", classes)
    arrays = compile_scenario(scenario, classes)
    sizes = sizes_for(scenario, classes)
    return NavalEnv(arrays, training_multiplier=multiplier, sizes=sizes)


def select_teacher(scenarios=("destroyer_duel", "flotilla_action"), seeds=32,
                   multiplier=DEFAULT_TRAINING_MULTIPLIER):
    """Script with the highest mean win share (draws count half) across scenarios."""
    totals = {name: 0.0 for name in SCRIPTS}
    for scenario_name in scenarios:
        env = _make_env(scenario_name, multiplier)
        table = round_robin(env, tuple(SCRIPTS), seeds)
        for name, row in table["scores"].items():
            totals[name] += row["win_share"]
    return max(totals, key=lambda name: (totals[name], name))


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    try:
        head = (_ROOT / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = _ROOT / ".git" / head[5:]
            if ref.exists():
                return ref.read_text().strip()
        elif head:
            return head
    except Exception:
        pass
    return "unknown"


def _compile_recorder(env, teacher_fn, opp_fns, gamma):
    n = env.sizes.ships_per_side
    n_ships = 2 * n
    n_opp = len(opp_fns)
    max_steps = int(np.asarray(env.arrays.time_limit_s)) // DECISION_S

    @jax.jit
    def run_batch(keys, teacher_side, opp_index):
        batch = keys.shape[0]
        obs, state = jax.vmap(env.reset)(keys)
        ship_side = (jnp.arange(n_ships, dtype=jnp.int32) >= n).astype(jnp.int32)
        slots = (teacher_side[:, None] * n
                 + jnp.arange(n, dtype=jnp.int32)[None, :])

        def gather(x):
            if x.ndim == 2:
                idx = slots
            else:
                idx = slots.reshape((batch, n) + (1,) * (x.ndim - 2))
            return jnp.take_along_axis(x, idx, axis=1)

        def step(carry, step_idx):
            state, obs = carry
            inputs = jax.vmap(ship_inputs)(obs)
            step_keys = jax.vmap(
                lambda key: jax.random.fold_in(key, step_idx))(keys)
            act_t = jax.vmap(
                lambda inp, key: teacher_fn(None, None, inp, key)[0]
            )(inputs, step_keys)
            opp_actions = [
                jax.vmap(lambda inp, key, fn=fn: fn(None, None, inp, key)[0])(
                    inputs, step_keys)
                for fn in opp_fns
            ]
            opp_tree = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs, axis=0), *opp_actions)
            opp_act = jax.tree_util.tree_map(
                lambda x: jnp.take_along_axis(
                    x,
                    opp_index.reshape((1, batch) + (1,) * (x.ndim - 2)),
                    axis=0,
                )[0],
                opp_tree,
            )
            is_teacher = ship_side[None, :] == teacher_side[:, None]

            def choose(x_t, x_o):
                mask = is_teacher.reshape(
                    (batch, n_ships) + (1,) * (x_t.ndim - 2))
                return jnp.where(mask, x_t, x_o)

            action = PolicyAction(
                turn=choose(act_t.turn, opp_act.turn),
                speed=choose(act_t.speed, opp_act.speed),
                target=choose(act_t.target, opp_act.target),
            )

            teacher_inputs = ShipInputs(
                own=gather(inputs.own),
                entities=gather(inputs.entities),
                present=gather(inputs.present),
                torpedoes=gather(inputs.torpedoes),
                target_mask=gather(inputs.target_mask),
            )
            teacher_action = PolicyAction(
                turn=gather(act_t.turn),
                speed=gather(act_t.speed),
                target=gather(act_t.target),
            )
            teacher_alive = gather(active(state))
            fleet_state = jax.vmap(global_state)(state)

            env_actions = jax.vmap(to_env_actions)(action, obs)
            env_keys = jax.vmap(
                lambda key: jax.random.fold_in(key, 0))(step_keys)
            next_obs, next_states, _, _, info = jax.vmap(env.step_env)(
                env_keys, state, env_actions)
            team = info["team_reward"]  # [batch, 2]
            teacher_team = jnp.take_along_axis(
                team, teacher_side[:, None], axis=1)[:, 0]
            teacher_reward = jnp.broadcast_to(
                teacher_team[:, None], (batch, n))
            done_after = next_states.done

            def freeze(old, new):
                mask = state.done.reshape((batch,) + (1,) * (old.ndim - 1))
                return jnp.where(mask, old, new)

            next_states = jax.tree_util.tree_map(freeze, state, next_states)
            next_obs = jax.tree_util.tree_map(freeze, obs, next_obs)
            trajectory = (
                teacher_inputs, fleet_state, teacher_action, teacher_alive,
                teacher_reward, done_after,
            )
            return (next_states, next_obs), trajectory

        _, trajectory = jax.lax.scan(
            step, (state, obs), jnp.arange(max_steps))
        (teacher_inputs, fleet_state, teacher_action, teacher_alive,
         teacher_reward, done_after) = trajectory

        def backward(carry, reward):
            value = reward + gamma * carry
            return value, value

        _, reversed_returns = jax.lax.scan(
            backward, jnp.zeros((batch, n), jnp.float32),
            teacher_reward[::-1])
        returns = reversed_returns[::-1]

        return {
            "own": teacher_inputs.own,
            "entities": teacher_inputs.entities,
            "present": teacher_inputs.present,
            "torpedoes": teacher_inputs.torpedoes,
            "target_mask": teacher_inputs.target_mask,
            "global_state": fleet_state,
            "turn": teacher_action.turn,
            "speed": teacher_action.speed,
            "target": teacher_action.target,
            "alive": teacher_alive,
            "done_after": done_after,
            "returns": returns,
        }

    return run_batch, max_steps


def record(scenario, teacher, opponents, out_dir, ship_decisions=5_000_000,
           seed=0, *, batch_size=32, multiplier=DEFAULT_TRAINING_MULTIPLIER,
           gamma=DEFAULT_GAMMA):
    """Record teacher battles against ``opponents`` as compressed shards.

    Battles alternate the teacher's side and cycle opponents, stopping after a
    whole battle once at least ``ship_decisions`` teacher ship-decisions are
    stored.  Returns the manifest written beside the shards.
    """
    if ship_decisions <= 0:
        raise ValueError("ship_decisions must be positive")
    if seed < 0 or seed >= HELD_OUT_SEED:
        raise ValueError(f"recording seed must be in [0, {HELD_OUT_SEED})")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    teacher_fn, teacher_name = _resolve_script(teacher)
    if opponents is None:
        opponents = tuple(SCRIPTS)
    elif isinstance(opponents, (str, bytes)) or callable(opponents):
        opponents = (opponents,)
    opp_fns = []
    opp_names = []
    for item in opponents:
        fn, name = _resolve_script(item)
        opp_fns.append(fn)
        opp_names.append(name)
    if not opp_fns:
        raise ValueError("at least one opponent script is required")

    env = _make_env(scenario, multiplier)
    n = env.sizes.ships_per_side
    run_batch, max_steps = _compile_recorder(env, teacher_fn, opp_fns, float(gamma))
    if max_steps <= 0:
        raise ValueError("scenario time limit must allow at least one decision step")
    n_opp = len(opp_fns)

    out_dir = Path(out_dir)
    scenario_dir = out_dir / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    for old in scenario_dir.glob("shard_*.npz"):
        old.unlink()

    seeds_used = []
    total_decisions = 0
    next_battle = 0

    while total_decisions < ship_decisions:
        remaining = ship_decisions - total_decisions
        needed = int(math.ceil(remaining / float(n * max_steps)))
        chunk = max(1, min(batch_size, needed))
        if seed + next_battle + chunk > HELD_OUT_SEED:
            raise ValueError(
                f"recording seeds would reach held-out seed {HELD_OUT_SEED}")
        battle_indices = np.arange(next_battle, next_battle + chunk)
        battle_seeds = seed + battle_indices
        keys = jnp.stack([jax.random.PRNGKey(int(value)) for value in battle_seeds])
        sides = (battle_indices % 2).astype(np.int32)
        teacher_side = jnp.asarray(sides)
        opp_index = jnp.asarray(
            ((battle_indices // 2) % n_opp).astype(np.int32))
        result = run_batch(keys, teacher_side, opp_index)
        result_np = {name: np.asarray(value) for name, value in result.items()}

        stop = False
        for local_b in range(chunk):
            if total_decisions >= ship_decisions:
                stop = True
                break
            done = result_np["done_after"][:, local_b]
            finished = np.flatnonzero(done)
            length = int(finished[0]) + 1 if finished.size else max_steps
            alive = np.asarray(result_np["alive"][:length, local_b], bool)
            decisions = int(alive.sum())
            if decisions <= 0:
                continue

            shard_index = len(seeds_used)
            reset = np.zeros_like(alive)
            reset[0, :] = True
            np.savez_compressed(
                scenario_dir / f"shard_{shard_index:08d}.npz",
                input_own=np.asarray(result_np["own"][:length, local_b], np.float16),
                input_entities=np.asarray(
                    result_np["entities"][:length, local_b], np.float16),
                input_present=np.asarray(
                    result_np["present"][:length, local_b], bool),
                input_torpedoes=np.asarray(
                    result_np["torpedoes"][:length, local_b], np.float16),
                input_target_mask=np.asarray(
                    result_np["target_mask"][:length, local_b], bool),
                global_state=np.asarray(
                    result_np["global_state"][:length, local_b], np.float16),
                action_turn=np.asarray(
                    result_np["turn"][:length, local_b], np.int8),
                action_speed=np.asarray(
                    result_np["speed"][:length, local_b], np.int8),
                action_target=np.asarray(
                    result_np["target"][:length, local_b], np.int8),
                alive=alive,
                reset=reset,
                returns=np.asarray(
                    result_np["returns"][:length, local_b], np.float32),
                side=np.int32(sides[local_b]),
            )
            seeds_used.append(int(battle_seeds[local_b]))
            total_decisions += decisions

        del result, result_np
        next_battle += chunk
        if stop:
            break

    manifest = {
        "scenario": scenario,
        "teacher": teacher_name,
        "opponents": opp_names,
        "seeds": seeds_used,
        "commit": _git_commit(),
        "settings_hash": settings_hash(scenario),
        "ship_decisions": int(total_decisions),
        "target_ship_decisions": int(ship_decisions),
        "gamma": float(gamma),
        "multiplier": float(multiplier),
        "sizes": {
            "ships_per_side": int(env.sizes.ships_per_side),
            "torpedoes_per_side": int(env.sizes.torpedoes_per_side),
            "obs_torpedoes": int(env.sizes.obs_torpedoes),
            "impacts": int(env.sizes.impacts),
        },
    }
    (scenario_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_shards(dir, scenario):
    """Iterate time-major ``Batch`` sequences from ``<dir>/<scenario>`` shards.

    Raises ``ValueError`` before yielding if the saved ``settings_hash`` no
    longer matches the current settings, class YAML files and scenario YAML.
    """
    scenario_dir = Path(dir) / scenario
    manifest_path = scenario_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no recording manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenario_name = manifest.get("scenario", scenario)
    expected = settings_hash(scenario_name)
    recorded = manifest.get("settings_hash")
    if recorded != expected:
        raise ValueError(
            f"settings_hash mismatch for {scenario_name}: recording {recorded!r} "
            f"!= current {expected!r}; re-record with the current settings")
    paths = sorted(scenario_dir.glob("shard_*.npz"))

    def batches():
        for path in paths:
            with np.load(path) as shard:
                inputs = ShipInputs(
                    own=jnp.asarray(shard["input_own"]),
                    entities=jnp.asarray(shard["input_entities"]),
                    present=jnp.asarray(shard["input_present"], dtype=bool),
                    torpedoes=jnp.asarray(shard["input_torpedoes"]),
                    target_mask=jnp.asarray(shard["input_target_mask"], dtype=bool),
                )
                action = PolicyAction(
                    turn=jnp.asarray(shard["action_turn"]),
                    speed=jnp.asarray(shard["action_speed"]),
                    target=jnp.asarray(shard["action_target"]),
                )
                yield Batch(
                    inputs=inputs,
                    global_state=jnp.asarray(shard["global_state"]),
                    action=action,
                    alive=jnp.asarray(shard["alive"], dtype=bool),
                    reset=jnp.asarray(shard["reset"], dtype=bool),
                    returns=jnp.asarray(shard["returns"], dtype=jnp.float32),
                    side=(jnp.asarray(shard["side"])
                          if "side" in shard.files else 0),
                )

    return batches()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="flotilla_action")
    parser.add_argument("--teacher", default="auto",
                        help="script name, or auto to pick the best win share")
    parser.add_argument("--opponents", nargs="*", default=None,
                        help="opponent script names (default: all four)")
    parser.add_argument("--out", default="recordings")
    parser.add_argument("--ship-decisions", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--multiplier", type=float,
                        default=DEFAULT_TRAINING_MULTIPLIER)
    parser.add_argument("--teacher-seeds", type=int, default=32)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    teacher = args.teacher
    if teacher == "auto":
        teacher = select_teacher(seeds=args.teacher_seeds,
                                 multiplier=args.multiplier)
        print(f"selected teacher: {teacher}", flush=True)
    opponents = tuple(args.opponents) if args.opponents else tuple(SCRIPTS)
    manifest = record(
        args.scenario, teacher, opponents, args.out,
        ship_decisions=args.ship_decisions, seed=args.seed,
        batch_size=args.batch_size, multiplier=args.multiplier,
    )
    print(json.dumps({
        "scenario": manifest["scenario"],
        "teacher": manifest["teacher"],
        "shards": len(manifest["seeds"]),
        "ship_decisions": manifest["ship_decisions"],
        "manifest": str(Path(args.out) / args.scenario / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
