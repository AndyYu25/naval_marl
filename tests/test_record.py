from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import duel_env
from navalsim import settings
from navalsim.scripts import SCRIPTS
from navalsim.schema import TYPES
from navalsim.sizes import Sizes
from navaltrain import record as record_module
from navaltrain.record import GLOBAL_FEATURES, global_state, load_shards, record, settings_hash

K = jax.random.PRNGKey


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    out = tmp_path_factory.mktemp("recordings")
    manifest = record("destroyer_duel", "focus_fire", tuple(SCRIPTS), out,
                      ship_decisions=60, seed=3)
    return out, manifest


def test_recorded_action_matches_teacher(recorded):
    out, manifest = recorded
    batch = next(load_shards(out, "destroyer_duel"))
    teacher = SCRIPTS[manifest["teacher"]]

    def act(inputs):
        return teacher(None, None, inputs, K(0))[0]

    predicted = jax.vmap(act)(batch.inputs)
    np.testing.assert_array_equal(np.asarray(predicted.turn), np.asarray(batch.action.turn))
    np.testing.assert_array_equal(np.asarray(predicted.speed), np.asarray(batch.action.speed))
    np.testing.assert_array_equal(np.asarray(predicted.target),
                                  np.asarray(batch.action.target))


def test_settings_change_refuses_to_load(recorded, monkeypatch):
    out, _ = recorded
    monkeypatch.setattr(settings, "REWARD_SINK", 0.5)
    with pytest.raises(ValueError, match="settings_hash"):
        next(load_shards(out, "destroyer_duel"))


def test_sequences_start_with_reset(recorded):
    out, _ = recorded
    for batch in load_shards(out, "destroyer_duel"):
        assert bool(batch.reset[0].all())
        if batch.reset.shape[0] > 1:
            assert not bool(batch.reset[1:].any())


def test_manifest_and_shard_dtypes(recorded):
    out, manifest = recorded
    scenario_dir = out / "destroyer_duel"
    assert (scenario_dir / "manifest.json").exists()
    assert manifest["scenario"] == "destroyer_duel"
    assert manifest["teacher"] in SCRIPTS
    assert manifest["settings_hash"] == settings_hash("destroyer_duel")
    assert manifest["commit"]
    assert len(manifest["seeds"]) >= 1

    shard_paths = sorted(scenario_dir.glob("shard_*.npz"))
    assert shard_paths
    with np.load(shard_paths[0]) as shard:
        assert shard["input_own"].dtype == np.float16
        assert shard["input_entities"].dtype == np.float16
        assert shard["global_state"].dtype == np.float16
        assert shard["action_turn"].dtype == np.int8
        assert shard["action_speed"].dtype == np.int8
        assert shard["action_target"].dtype == np.int8
        assert shard["input_present"].dtype == bool
        assert shard["input_target_mask"].dtype == bool
        assert shard["alive"].dtype == bool
        assert shard["reset"].dtype == bool
        assert shard["returns"].dtype == np.float32

    batches = list(load_shards(out, "destroyer_duel"))
    assert len(batches) == len(manifest["seeds"])
    for batch in batches:
        t, n, _ = batch.inputs.own.shape
        assert n == 1
        assert batch.inputs.entities.shape == (t, n, 2 * n, record_module.ENTITY_SIZE)
        assert batch.global_state.shape == (t, 2 * n, len(GLOBAL_FEATURES))
        assert batch.action.turn.shape == (t, n)
        assert batch.action.target.shape == (t, n, 3)
        assert batch.alive.shape == (t, n)
        assert batch.returns.shape == (t, n)
        assert np.isfinite(np.asarray(batch.returns)).all()


def test_global_state_is_full_truth_and_finite():
    env = duel_env(sizes=Sizes(1, 20, 16, 256))
    _, state = env.reset(K(0))
    gs = global_state(state)
    assert gs.shape == (2, len(GLOBAL_FEATURES))
    assert np.isfinite(np.asarray(gs)).all()
    enemy = int(np.asarray(state.side).tolist().index(1))
    hidden = state._replace(
        health=state.health.at[enemy].set(0.25),
        pos=state.pos.at[enemy].set(jnp.array([10_000.0, 20_000.0])),
    )
    changed = global_state(hidden)
    assert not np.array_equal(np.asarray(gs), np.asarray(changed))
