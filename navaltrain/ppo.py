"""MAPPO training on the compiled scenarios, with auto-reset and resumable state.

Each update rolls out fresh battles for one scenario (alternating scenarios by
update), then runs PPO epochs/minibatches over the learner's ship transitions.
Opponents are scripts with probability ``script_share`` and otherwise the
current policy or one of the saved snapshots; sides are drawn at reset.  Only
the learner's live ships contribute to the actor loss, and the central critic
regresses the team return-to-go from full-state features.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from navalsim.policy_io import PolicyAction, ShipInputs, ship_inputs, to_env_actions
from navalsim.scripts import SCRIPTS
from navalsim.state import active
from navaltrain.bc import load_checkpoint as load_bc_checkpoint
from navaltrain.network import Actor, Critic
from navaltrain.record import _make_env, global_state, settings_hash

DEFAULT_CHECKPOINT = "checkpoints/run1"
SCRIPT_NAMES = tuple(SCRIPTS)
SCRIPT_FNS = tuple(SCRIPTS.values())
VALUE_COEF = 0.5


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 1024
    rollout_steps: int = 64
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    minibatches: int = 8
    entropy: float = 0.01
    script_share: float = 0.5
    snapshot_every: int = 20
    snapshots: int = 8


def compute_gae(rewards, values, dones, *, gamma, gae_lambda, last_values):
    """Advantages and returns for a time-major [T, ...] rollout."""
    rewards = jnp.asarray(rewards, jnp.float32)
    values = jnp.asarray(values, jnp.float32)
    dones = jnp.asarray(dones, bool)
    last_values = jnp.asarray(last_values, jnp.float32)
    not_done = (~dones).astype(jnp.float32)
    next_values = jnp.concatenate([values[1:], last_values[None]], axis=0)
    deltas = rewards + gamma * next_values * not_done - values

    def backward(adv_next, xs):
        delta, nd = xs
        adv = delta + gamma * gae_lambda * nd * adv_next
        return adv, adv

    zeros = jnp.zeros_like(values[0])
    _, rev = jax.lax.scan(backward, zeros, (deltas[::-1], not_done[::-1]))
    advantages = rev[::-1]
    return advantages, advantages + values


def _resolve_fixed(name):
    if name is None:
        return None, None
    if callable(name):
        for script_name, fn in SCRIPTS.items():
            if fn is name:
                return fn, SCRIPT_NAMES.index(script_name)
        return name, 0
    if isinstance(name, str) and name in SCRIPTS:
        return SCRIPTS[name], SCRIPT_NAMES.index(name)
    raise ValueError(f"unknown opponent {name!r}; choose from {SCRIPT_NAMES}")


def _draw_side(key):
    return jax.random.randint(key, (), 0, 2, dtype=jnp.int32)


def _draw_opponent(key, script_share, num_policy):
    k_kind, k_script, k_policy = jax.random.split(key, 3)
    kind = jnp.where(jax.random.uniform(k_kind) < script_share, 0, 1).astype(jnp.int32)
    script = jax.random.randint(k_script, (), 0, len(SCRIPT_NAMES), dtype=jnp.int32)
    policy = jax.random.randint(k_policy, (), 0, num_policy, dtype=jnp.int32)
    return kind, script, policy


def _take_ships(inputs, idx):
    def take(x):
        shape = idx.shape + (1,) * (x.ndim - 2)
        return jnp.take_along_axis(x, idx.reshape(shape), axis=1)

    return ShipInputs(
        own=take(inputs.own), entities=take(inputs.entities),
        present=take(inputs.present), torpedoes=take(inputs.torpedoes),
        target_mask=take(inputs.target_mask),
    )


def _sample_action(logits, keys):
    def one(key, turn, speed, target):
        kt, ks, kg = jax.random.split(key, 3)
        return PolicyAction(
            turn=jax.random.categorical(kt, turn, axis=-1).astype(jnp.int32),
            speed=jax.random.categorical(ks, speed, axis=-1).astype(jnp.int32),
            target=jax.random.categorical(kg, target, axis=-1).astype(jnp.int32),
        )

    return jax.vmap(one)(keys, logits.turn, logits.speed, logits.target)


def _policy_act_one(actor, params, inputs, carry, reset, key):
    logits, new_carry = actor.apply(params, inputs, carry, reset)
    kt, ks, kg = jax.random.split(key, 3)
    action = PolicyAction(
        turn=jax.random.categorical(kt, logits.turn, axis=-1).astype(jnp.int32),
        speed=jax.random.categorical(ks, logits.speed, axis=-1).astype(jnp.int32),
        target=jax.random.categorical(kg, logits.target, axis=-1).astype(jnp.int32),
    )
    return action, new_carry


def _screen(logits, action):
    """Per-head log probabilities of ``action`` and their joint sum [..., n]."""
    lt = jax.nn.log_softmax(logits.turn, axis=-1)
    ls = jax.nn.log_softmax(logits.speed, axis=-1)
    lg = jax.nn.log_softmax(logits.target, axis=-1)
    a = jnp.take_along_axis(lt, action.turn[..., None], axis=-1)[..., 0]
    b = jnp.take_along_axis(ls, action.speed[..., None], axis=-1)[..., 0]
    c = jnp.take_along_axis(lg, action.target[..., None], axis=-1)[..., 0].mean(axis=-1)
    return a, b, c, a + b + c


def _entropy(logits):
    def ent(logp):
        p = jnp.exp(logp)
        return -jnp.sum(jnp.where(p > 0, p * logp, 0.0), axis=-1)

    lt = jax.nn.log_softmax(logits.turn, axis=-1)
    ls = jax.nn.log_softmax(logits.speed, axis=-1)
    lg = jax.nn.log_softmax(logits.target, axis=-1)
    return ent(lt) + ent(ls) + ent(lg).mean(axis=-1)


def _combine_actions(learner, opponent, side, n):
    batch = side.shape[0]
    total = 2 * n
    within = jnp.arange(n, dtype=jnp.int32)[None, :]
    learner_slots = (side[:, None] * n + within).reshape((batch * n,))
    opp_slots = ((1 - side[:, None]) * n + within).reshape((batch * n,))
    b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]

    def merge(l_val, o_val):
        trailing = l_val.shape[2:]
        out = jnp.zeros((batch, total) + trailing, l_val.dtype)
        flat = out.reshape((batch * total,) + trailing)
        flat = flat.at[learner_slots].set(l_val.reshape((batch * n,) + trailing))
        flat = flat.at[opp_slots].set(o_val.reshape((batch * n,) + trailing))
        return flat.reshape((batch, total) + trailing)

    return PolicyAction(
        turn=merge(learner.turn, opponent.turn),
        speed=merge(learner.speed, opponent.speed),
        target=merge(learner.target, opponent.target),
    )


def _select_batch(mask, old, new):
    def choose(a, b):
        shape = (mask.shape[0],) + (1,) * (a.ndim - 1)
        return jnp.where(mask.reshape(shape), b, a)

    return jax.tree_util.tree_map(choose, old, new)


def _rollout_core(config, env, actor, critic, fixed_fn, fixed_idx, params,
                  snapshots, key):
    batch = int(config.num_envs)
    steps = int(config.rollout_steps)
    n = int(env.sizes.ships_per_side)
    total = 2 * n
    width = int(actor.width)

    if snapshots is not None:
        stack = jax.tree_util.tree_map(
            lambda cur, saved: jnp.concatenate([cur[None], saved], axis=0),
            params["actor"], snapshots)
        num_policy = 1 + int(jax.tree_util.tree_leaves(snapshots)[0].shape[0])
    else:
        stack = jax.tree_util.tree_map(lambda cur: cur[None], params["actor"])
        num_policy = 1

    root_keys = jax.random.split(key, batch)
    pre = jax.vmap(lambda k: jax.random.split(k, 4))(root_keys)
    side0 = jax.vmap(_draw_side)(pre[:, 0])
    if fixed_fn is not None:
        kind0 = jnp.zeros((batch,), jnp.int32)
        script0 = jnp.full((batch,), fixed_idx, jnp.int32)
        policy0 = jnp.zeros((batch,), jnp.int32)
    else:
        kind0, script0, policy0 = jax.vmap(
            lambda k: _draw_opponent(k, config.script_share, num_policy))(pre[:, 1])
    obs0, state0 = jax.vmap(env.reset)(pre[:, 2])
    env_keys0 = pre[:, 3]

    zeros = jnp.zeros((batch, n, width), jnp.float32)
    carry = {
        "state": state0, "obs": obs0,
        "learner_carry": zeros, "opp_carry": zeros,
        "side": side0, "kind": kind0, "script_idx": script0, "policy_idx": policy0,
        "env_keys": env_keys0,
        "done_prev": jnp.zeros((batch,), bool),
        "running_return": jnp.zeros((batch,), jnp.float32),
    }

    branches = tuple(
        (lambda inp, k, fn=fn: fn(None, None, inp, k)[0]) for fn in SCRIPT_FNS)
    within = jnp.arange(n, dtype=jnp.int32)[None, :]

    def step(carry, step_idx):
        state, obs = carry["state"], carry["obs"]
        split = jax.vmap(lambda k: jax.random.split(k, 5))(carry["env_keys"])
        next_env_keys = split[:, 0]
        reset_side_keys = split[:, 1]
        reset_opp_keys = split[:, 2]
        reset_env_keys = split[:, 3]
        step_keys = split[:, 4]

        need_reset = carry["done_prev"]
        new_side = jax.vmap(_draw_side)(reset_side_keys)
        if fixed_fn is not None:
            new_kind = jnp.zeros((batch,), jnp.int32)
            new_script = jnp.full((batch,), fixed_idx, jnp.int32)
            new_policy = jnp.zeros((batch,), jnp.int32)
        else:
            new_kind, new_script, new_policy = jax.vmap(
                lambda k: _draw_opponent(k, config.script_share, num_policy))(reset_opp_keys)
        cand_obs, cand_state = jax.vmap(env.reset)(reset_env_keys)
        obs = _select_batch(need_reset, obs, cand_obs)
        state = _select_batch(need_reset, state, cand_state)
        side = jnp.where(need_reset, new_side, carry["side"])
        kind = jnp.where(need_reset, new_kind, carry["kind"])
        script_idx = jnp.where(need_reset, new_script, carry["script_idx"])
        policy_idx = jnp.where(need_reset, new_policy, carry["policy_idx"])
        reset_flag = need_reset | (step_idx == 0)

        learner_carry = jnp.where(
            reset_flag[:, None, None], jnp.zeros_like(carry["learner_carry"]),
            carry["learner_carry"])
        opp_carry = jnp.where(
            reset_flag[:, None, None], jnp.zeros_like(carry["opp_carry"]),
            carry["opp_carry"])
        carry_in = learner_carry
        running_in = jnp.where(reset_flag, 0.0, carry["running_return"])

        full_inputs = jax.vmap(ship_inputs)(obs)
        learner_idx = side[:, None] * n + within
        opp_idx = (1 - side[:, None]) * n + within
        learner_inputs = _take_ships(full_inputs, learner_idx)
        opp_inputs = _take_ships(full_inputs, opp_idx)

        gs = jax.vmap(global_state)(state)
        values = critic.apply(params["critic"], gs, side)

        logits, new_learner_carry = actor.apply(
            params["actor"], learner_inputs, learner_carry, reset_flag[:, None])
        learner_action = _sample_action(logits, step_keys)
        _, _, _, old_logp = _screen(logits, learner_action)

        if fixed_fn is not None:
            opp_action = jax.vmap(
                lambda inp, k: fixed_fn(None, None, inp, k)[0])(opp_inputs, step_keys)
            new_opp_carry = opp_carry
        else:
            script_actions = jax.vmap(
                lambda idx, inp, k: jax.lax.switch(idx, branches, inp, k))(
                script_idx, opp_inputs, step_keys)
            selected = jax.tree_util.tree_map(
                lambda leaf: jnp.take(leaf, policy_idx, axis=0), stack)
            policy_action, new_opp_carry = jax.vmap(
                lambda p, inp, c, r, k: _policy_act_one(actor, p, inp, c, r, k))(
                selected, opp_inputs, opp_carry, reset_flag, step_keys)
            is_script = (kind == 0)
            opp_action = PolicyAction(
                turn=jnp.where(is_script[:, None], script_actions.turn, policy_action.turn),
                speed=jnp.where(is_script[:, None], script_actions.speed, policy_action.speed),
                target=jnp.where(is_script[:, None, None], script_actions.target,
                                 policy_action.target),
            )

        full_action = _combine_actions(learner_action, opp_action, side, n)
        env_actions = jax.vmap(to_env_actions)(full_action, obs)
        env_step_keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(step_keys)
        next_obs, next_state, _, _, info = jax.vmap(env.step_env)(
            env_step_keys, state, env_actions)
        team = info["team_reward"]
        reward = jnp.take_along_axis(team, side[:, None], axis=1)[:, 0]
        alive = jnp.take_along_axis(jax.vmap(active)(state), learner_idx, axis=1)
        done_after = next_state.done
        running_out = running_in + reward
        finished_return = jnp.where(done_after, running_out, 0.0)
        running_next = jnp.where(done_after, 0.0, running_out)

        ys = {
            "inputs": learner_inputs,
            "action": learner_action,
            "old_logp": old_logp,
            "carry_in": carry_in,
            "reset": reset_flag,
            "alive": alive,
            "values": values,
            "rewards": reward,
            "dones": done_after,
            "side": side,
            "global_state": gs,
            "finished": done_after,
            "finished_return": finished_return,
        }
        next_carry = {
            "state": next_state, "obs": next_obs,
            "learner_carry": new_learner_carry, "opp_carry": new_opp_carry,
            "side": side, "kind": kind, "script_idx": script_idx,
            "policy_idx": policy_idx, "env_keys": next_env_keys,
            "done_prev": done_after, "running_return": running_next,
        }
        return next_carry, ys

    final_carry, ys = jax.lax.scan(step, carry, jnp.arange(steps, dtype=jnp.int32))
    last_gs = jax.vmap(global_state)(final_carry["state"])
    last_values = critic.apply(params["critic"], last_gs, final_carry["side"])
    advantages, returns = compute_gae(
        ys["rewards"], ys["values"], ys["dones"],
        gamma=config.gamma, gae_lambda=config.gae_lambda,
        last_values=last_values)
    return {
        "inputs": ys["inputs"],
        "action": ys["action"],
        "old_logp": ys["old_logp"],
        "carry_in": ys["carry_in"],
        "reset": ys["reset"],
        "episode_start": ys["reset"],
        "alive": ys["alive"],
        "values": ys["values"],
        "rewards": ys["rewards"],
        "dones": ys["dones"],
        "side": ys["side"],
        "global_state": ys["global_state"],
        "finished": ys["finished"],
        "finished_return": ys["finished_return"],
        "advantages": advantages,
        "returns": returns,
    }


def rollout(config, env, actor, critic, params, key, *, fixed_opponent=None,
            snapshots=None):
    """Run one rollout and return the time-major trajectory dictionary."""
    fixed_fn, fixed_idx = _resolve_fixed(fixed_opponent)
    fn = jax.jit(lambda p, s, k: _rollout_core(
        config, env, actor, critic, fixed_fn, fixed_idx, p, s, k))
    return fn(params, snapshots, key)


def _flatten_rollout(traj, config):
    steps = int(config.rollout_steps) * int(config.num_envs)
    m = int(config.minibatches)
    mb = max(1, (steps + m - 1) // m)
    padded_len = m * mb
    pad = padded_len - steps

    def flatten(x):
        return x.reshape((steps,) + x.shape[2:])

    def pad0(x):
        x = flatten(x)
        if pad == 0:
            return x
        widths = [(0, pad)] + [(0, 0)] * (x.ndim - 1)
        return jnp.pad(x, widths)

    inputs = traj["inputs"]
    action = traj["action"]
    data = {
        "inputs": ShipInputs(
            own=pad0(inputs.own), entities=pad0(inputs.entities),
            present=pad0(inputs.present), torpedoes=pad0(inputs.torpedoes),
            target_mask=pad0(inputs.target_mask)),
        "action": PolicyAction(
            turn=pad0(action.turn), speed=pad0(action.speed),
            target=pad0(action.target)),
        "old_logp": pad0(traj["old_logp"]),
        "carry": pad0(traj["carry_in"]),
        "reset": pad0(traj["reset"]),
        "alive": pad0(traj["alive"]),
        "advantages": pad0(traj["advantages"]),
        "returns": pad0(traj["returns"]),
        "side": pad0(traj["side"]),
        "global_state": pad0(traj["global_state"]),
        "valid": jnp.concatenate([
            jnp.ones((steps,), jnp.float32),
            jnp.zeros((pad,), jnp.float32),
        ]),
    }
    return data, padded_len, mb


def _minibatch_loss(params, data, actor, critic, config):
    logits, _ = actor.apply(params["actor"], data["inputs"], data["carry"],
                            data["reset"][:, None])
    _, _, _, joint = _screen(logits, data["action"])
    log_ratio = joint - data["old_logp"]
    ratio = jnp.exp(log_ratio)
    adv = data["advantages"][:, None]
    surr1 = ratio * adv
    surr2 = jnp.clip(ratio, 1.0 - config.clip, 1.0 + config.clip) * adv
    weight = data["alive"].astype(jnp.float32) * data["valid"][:, None]
    denom = jnp.maximum(weight.sum(), 1.0)
    actor_loss = -jnp.sum(jnp.minimum(surr1, surr2) * weight) / denom
    entropy = jnp.sum(_entropy(logits) * weight) / denom

    values = critic.apply(params["critic"], data["global_state"], data["side"])
    vdenom = jnp.maximum(data["valid"].sum(), 1.0)
    value_loss = jnp.sum(
        ((values - data["returns"]) ** 2) * data["valid"]) / vdenom
    loss = actor_loss + VALUE_COEF * value_loss - config.entropy * entropy
    metrics = {
        "loss": loss,
        "actor_loss": actor_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "approx_kl": jnp.sum(((ratio - 1.0) - log_ratio) * weight) / denom,
        "clip_frac": jnp.sum(
            (jnp.abs(ratio - 1.0) > config.clip).astype(jnp.float32) * weight) / denom,
    }
    return loss, metrics


def _make_train_step(env, config, actor, critic, fixed_fn, fixed_idx):
    optimizer = optax.adam(config.lr)

    def train_step(params, opt_state, snapshots, key):
        rollout_key, update_key = jax.random.split(key)
        traj = _rollout_core(config, env, actor, critic, fixed_fn, fixed_idx,
                             params, snapshots, rollout_key)
        data, padded_len, mb = _flatten_rollout(traj, config)
        epochs = int(config.epochs)
        m = int(config.minibatches)
        epoch_keys = jax.random.split(update_key, epochs)
        perms = jax.vmap(lambda k: jax.random.permutation(k, padded_len))(epoch_keys)
        minibatches = perms.reshape((epochs * m, mb))

        def scan_step(carry, idx):
            p, os_ = carry
            mb_data = jax.tree_util.tree_map(lambda x: x[idx], data)

            def objective(p_):
                return _minibatch_loss(p_, mb_data, actor, critic, config)

            (_, aux), grads = jax.value_and_grad(objective, has_aux=True)(p)
            updates, new_os = optimizer.update(grads, os_, p)
            new_p = optax.apply_updates(p, updates)
            return (new_p, new_os), aux

        (new_params, new_opt_state), aux = jax.lax.scan(
            scan_step, (params, opt_state), minibatches)
        mb_metrics = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), aux)

        finished = traj["finished"].astype(jnp.float32)
        count = finished.sum()
        finished_sum = (traj["finished_return"] * finished).sum()
        mean_rollout = traj["rewards"].sum(axis=0).mean()
        mean_episode = jnp.where(
            count > 0, finished_sum / jnp.maximum(count, 1.0), mean_rollout)
        metrics = dict(mb_metrics)
        metrics["mean_episode_return"] = mean_episode
        metrics["mean_rollout_return"] = mean_rollout
        metrics["completed_episodes"] = count
        return new_params, new_opt_state, metrics

    return jax.jit(train_step)


def _decode_hashes(data):
    raw = data.get("settings_hashes", data.get("settings_hash"))
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    return None


def _verify_hashes(stored, scenarios):
    current = {name: settings_hash(name)
               for name in sorted(set(stored) | set(scenarios))}
    for name, digest in current.items():
        if stored.get(name) != digest:
            raise ValueError(
                f"settings_hash mismatch for {name}: checkpoint {stored.get(name)!r} "
                f"!= current {digest!r}")


def save_checkpoint(path, *, params, opt_state, snapshots, key, update,
                    settings_hashes):
    payload = {
        "actor": params["actor"],
        "critic": params["critic"],
        "opt_state": flax.serialization.to_state_dict(opt_state),
        "snapshots": snapshots,
        "key": np.asarray(jax.device_get(key), dtype=np.uint32).tolist(),
        "update": int(update),
        "settings_hashes": json.dumps(
            {str(k): str(v) for k, v in settings_hashes.items()}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(flax.serialization.msgpack_serialize(payload))


def load_checkpoint(path):
    raw = flax.serialization.msgpack_restore(Path(path).read_bytes())
    if raw.get("key") is not None:
        raw["key"] = jnp.asarray(raw["key"], jnp.uint32)
    return raw


def _init_snapshots(actor_params, count):
    if count <= 0:
        return None
    return jax.tree_util.tree_map(
        lambda x: jnp.stack([x] * count, axis=0), actor_params)


def _fresh_params(config, scenario, actor, critic, key, fixed_fn, fixed_idx):
    env = _make_env(scenario)
    n = int(env.sizes.ships_per_side)
    init_key, key = jax.random.split(key)
    reset_key, state_key, init_key_a, init_key_c = jax.random.split(init_key, 4)
    obs, state = env.reset(reset_key)
    inputs = ship_inputs(obs)
    inputs = jax.tree_util.tree_map(lambda x: x[:n], inputs)
    carry = jnp.zeros((n, actor.width), jnp.float32)
    reset = jnp.zeros((n,), bool)
    actor_params = actor.init(init_key_a, inputs, carry, reset)
    critic_params = critic.init(init_key_c, global_state(state),
                                jnp.asarray(0, jnp.int32))
    return {"actor": actor_params, "critic": critic_params}, key


def _load_init(init_from, scenarios):
    if init_from is None:
        return None
    if isinstance(init_from, dict):
        data = dict(init_from)
    else:
        data = load_bc_checkpoint(init_from)
    hashes = _decode_hashes(data)
    if hashes is not None:
        _verify_hashes(hashes, scenarios)
    return {"actor": data["actor"], "critic": data["critic"]}


def train(config, init_from, out_dir, updates, resume=None, *,
          scenarios=("destroyer_duel", "flotilla_action"), fixed_opponent=None,
          actor=None, critic=None, seed=0, log_every=0):
    """Train MAPPO for ``updates`` total updates, saving resumable checkpoints."""
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("at least one scenario is required")
    if int(updates) < 0:
        raise ValueError("updates must be non-negative")
    if config.snapshot_every <= 0:
        raise ValueError("snapshot_every must be positive")
    actor = actor or Actor()
    critic = critic or Critic()
    fixed_fn, fixed_idx = _resolve_fixed(fixed_opponent)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    optimizer = optax.adam(config.lr)

    if resume is not None:
        raw = load_checkpoint(resume)
        stored = _decode_hashes(raw)
        if stored is None:
            raise ValueError("resume checkpoint has no settings_hash")
        _verify_hashes(stored, scenarios)
        params = {"actor": raw["actor"], "critic": raw["critic"]}
        key = jnp.asarray(raw["key"], jnp.uint32)
        start_update = int(raw["update"])
        snapshots = raw.get("snapshots")
        template = optimizer.init(params)
        opt_state = flax.serialization.from_state_dict(template, raw["opt_state"])
        hashes = dict(stored)
        hashes.update({name: settings_hash(name) for name in scenarios})
        if metrics_path.exists():
            kept = []
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if int(row.get("update", 0)) <= start_update:
                    kept.append(line)
            metrics_path.write_text(
                "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        mode = "a"
    else:
        init_params = _load_init(init_from, scenarios)
        key = jax.random.PRNGKey(seed)
        if init_params is None:
            params, key = _fresh_params(
                config, scenarios[0], actor, critic, key, fixed_fn, fixed_idx)
        else:
            params = init_params
        opt_state = optimizer.init(params)
        start_update = 0
        snapshots = _init_snapshots(params["actor"], config.snapshots)
        hashes = {name: settings_hash(name) for name in scenarios}
        mode = "w"

    if int(updates) < start_update:
        raise ValueError(f"updates={updates} is below checkpoint update {start_update}")

    envs = {}
    step_fns = {}
    with open(metrics_path, mode, encoding="utf-8") as log:
        for update in range(start_update + 1, int(updates) + 1):
            scenario = scenarios[(update - 1) % len(scenarios)]
            if scenario not in envs:
                env = _make_env(scenario)
                envs[scenario] = env
                step_fns[scenario] = _make_train_step(
                    env, config, actor, critic, fixed_fn, fixed_idx)
            key, update_key = jax.random.split(key)
            params, opt_state, raw_metrics = step_fns[scenario](
                params, opt_state, snapshots, update_key)
            if snapshots is not None and update % config.snapshot_every == 0:
                snapshots = jax.tree_util.tree_map(
                    lambda new, old: jnp.concatenate([new[None], old[:-1]], axis=0),
                    params["actor"], snapshots)
            if update == int(updates) or update % max(1, config.snapshot_every) == 0:
                save_checkpoint(
                    out_dir / "checkpoint.msgpack", params=params,
                    opt_state=opt_state, snapshots=snapshots, key=key,
                    update=update, settings_hashes=hashes)
            metrics_np = jax.device_get(raw_metrics)
            row = {"update": int(update), "scenario": scenario}
            for name, value in metrics_np.items():
                if name == "completed_episodes":
                    row[name] = int(np.asarray(value))
                else:
                    row[name] = float(np.asarray(value))
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            if log_every and update % log_every == 0:
                print(f"update {update}/{updates} {scenario} "
                      f"episode_return={row['mean_episode_return']:.4f} "
                      f"loss={row['loss']:.4f} actor={row['actor_loss']:.4f} "
                      f"value={row['value_loss']:.4f} "
                      f"entropy={row['entropy']:.4f}", flush=True)
    return params


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", default=None,
                        help="checkpoint to initialise actor/critic from")
    parser.add_argument("--out", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--scenarios", nargs="+",
                        default=["destroyer_duel", "flotilla_action"])
    parser.add_argument("--fixed-opponent", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--script-share", type=float, default=0.5)
    parser.add_argument("--snapshot-every", type=int, default=20)
    parser.add_argument("--snapshots", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = PPOConfig(
        num_envs=args.num_envs, rollout_steps=args.rollout_steps,
        gamma=args.gamma, gae_lambda=args.gae_lambda, clip=args.clip,
        lr=args.lr, epochs=args.epochs, minibatches=args.minibatches,
        entropy=args.entropy, script_share=args.script_share,
        snapshot_every=args.snapshot_every, snapshots=args.snapshots,
    )
    train(config, args.init, args.out, args.updates, resume=args.resume,
          scenarios=tuple(args.scenarios), fixed_opponent=args.fixed_opponent,
          seed=args.seed, log_every=args.log_every)
    print(json.dumps({
        "checkpoint": str(Path(args.out) / "checkpoint.msgpack"),
        "metrics": str(Path(args.out) / "metrics.jsonl"),
        "updates": args.updates,
        "scenarios": list(args.scenarios),
    }, indent=2))


if __name__ == "__main__":
    main()
