"""Tests for MAPPO: GAE, auto-reset, and resumable training."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from navalsim import settings
from navaltrain.network import Actor, Critic
from navaltrain.ppo import PPOConfig, compute_gae, rollout, train
from navaltrain.record import _make_env, global_state
from navalsim.policy_io import ship_inputs


def _small_config(**overrides):
    values = dict(
        num_envs=2,
        rollout_steps=2,
        epochs=1,
        minibatches=1,
        snapshots=1,
        snapshot_every=1,
    )
    values.update(overrides)
    return PPOConfig(**values)


def _small_modules():
    return Actor(width=16, heads=2, layers=1), Critic(width=16)


def _small_params():
    env = _make_env("destroyer_duel", 3.0)
    obs, state = env.reset(jax.random.PRNGKey(0))
    actor, critic = _small_modules()
    inputs = ship_inputs(obs)
    carries = jnp.zeros((inputs.own.shape[0], actor.width), jnp.float32)
    resets = jnp.zeros((inputs.own.shape[0],), bool)
    actor_params = actor.init(jax.random.PRNGKey(1), inputs, carries, resets)
    critic_params = critic.init(jax.random.PRNGKey(2), global_state(state),
                                jnp.asarray(0, jnp.int32))
    return env, actor, critic, {"actor": actor_params, "critic": critic_params}


def test_gae_matches_hand_computation_with_done():
    rewards = jnp.asarray([[1.0], [2.0], [3.0], [4.0]], jnp.float32)
    values = jnp.asarray([[0.5], [1.0], [1.5], [2.0]], jnp.float32)
    dones = jnp.asarray([[False], [True], [False], [False]])
    last_values = jnp.asarray([2.5], jnp.float32)

    advantages, returns = compute_gae(
        rewards, values, dones, gamma=0.9, gae_lambda=0.8,
        last_values=last_values,
    )

    # t=3: delta = 4 + .9*2.5 - 2 = 4.25
    # t=2: delta = 3 + .9*2 - 1.5 = 3.3; adv = 3.3 + .72*4.25 = 6.36
    # t=1: done, delta = 2 - 1 = 1; adv = 1
    # t=0: delta = 1 + .9*1 - .5 = 1.4; adv = 1.4 + .72*1 = 2.12
    expected_adv = np.asarray([[2.12], [1.0], [6.36], [4.25]], np.float32)
    expected_ret = expected_adv + np.asarray([[0.5], [1.0], [1.5], [2.0]], np.float32)
    np.testing.assert_allclose(np.asarray(advantages), expected_adv, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(returns), expected_ret, rtol=1e-5, atol=1e-5)


def test_finished_env_auto_resets_with_zero_gru_carry():
    env, actor, critic, params = _small_params()
    # Make battles end after three decision steps so resets happen inside rollout.
    env.arrays = env.arrays._replace(time_limit_s=jnp.int32(60))
    config = _small_config(num_envs=2, rollout_steps=4, snapshots=0)
    trajectory = rollout(config, env, actor, critic, params,
                         jax.random.PRNGKey(3))
    dones = np.asarray(trajectory["dones"], bool)
    starts = np.asarray(trajectory["episode_start"], bool)
    carry_in = np.asarray(trajectory["carry_in"])

    assert dones[:-1].any(), "expected at least one episode to finish within the rollout"
    resets_checked = 0
    for t in range(dones.shape[0] - 1):
        for b in np.flatnonzero(dones[t]):
            assert starts[t + 1, b]
            np.testing.assert_array_equal(carry_in[t + 1, b], 0.0)
            resets_checked += 1
    assert resets_checked > 0


def _metrics(path):
    text = (path / "metrics.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_resume_reproduces_next_update_metrics_exactly(tmp_path):
    actor, critic = _small_modules()
    config = _small_config()
    common = dict(scenarios=("destroyer_duel",), fixed_opponent="charge",
                  actor=actor, critic=critic, seed=7)
    first = tmp_path / "first"
    train(config, None, first, updates=1, **common)
    checkpoint = first / "checkpoint.msgpack"
    assert checkpoint.exists()

    baseline = tmp_path / "baseline"
    train(config, None, baseline, updates=2, **common)
    resumed = tmp_path / "resumed"
    train(config, None, resumed, updates=2, resume=checkpoint, **common)

    base_metrics = {row["update"]: row for row in _metrics(baseline)}
    resumed_metrics = {row["update"]: row for row in _metrics(resumed)}
    assert 2 in base_metrics and 2 in resumed_metrics
    assert resumed_metrics[2] == base_metrics[2]


def test_resume_refuses_changed_settings_hash(tmp_path, monkeypatch):
    actor, critic = _small_modules()
    config = _small_config()
    common = dict(scenarios=("destroyer_duel",), fixed_opponent="charge",
                  actor=actor, critic=critic, seed=11)
    first = tmp_path / "first"
    train(config, None, first, updates=1, **common)
    checkpoint = first / "checkpoint.msgpack"

    monkeypatch.setattr(settings, "REWARD_SINK", 0.5)
    with pytest.raises(ValueError, match="settings_hash"):
        train(config, None, tmp_path / "resumed", updates=2, resume=checkpoint,
              **common)
