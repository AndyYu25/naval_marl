import jax
import jax.numpy as jnp
import numpy as np

from navaltrain.bc import actor_logits, load_checkpoint, train_bc
from navaltrain.network import Actor, Critic
from navaltrain.record import Batch, ENTITY_SIZE, GLOBAL_FEATURES
from navalsim.policy_io import OWN, PolicyAction, ShipInputs

K = jax.random.PRNGKey


def _small_batch(time_steps=8, n=1, seed=0):
    rng = np.random.default_rng(seed)
    ships = 2 * n
    own = jnp.asarray(rng.normal(size=(time_steps, n, len(OWN))), jnp.float32)
    entities = jnp.asarray(
        rng.normal(size=(time_steps, n, ships, ENTITY_SIZE)), jnp.float32)
    present = jnp.ones((time_steps, n, ships), bool)
    torpedoes = jnp.asarray(
        rng.normal(size=(time_steps, n, 16, 6)), jnp.float32)
    target_mask = jnp.ones((time_steps, n, 3, 4 + n), bool)
    inputs = ShipInputs(own=own, entities=entities, present=present,
                        torpedoes=torpedoes, target_mask=target_mask)
    cond_turn = np.asarray(own[:, :, 0]) > 0.0
    cond_speed = np.asarray(own[:, :, 1]) > 0.0
    turn = jnp.asarray(np.where(cond_turn, 0, 6), jnp.int32)
    speed = jnp.asarray(np.where(cond_speed, 0, 4), jnp.int32)
    target = jnp.zeros((time_steps, n, 3), jnp.int32)
    action = PolicyAction(turn=turn, speed=speed, target=target)
    global_state = jnp.asarray(
        rng.normal(size=(time_steps, ships, len(GLOBAL_FEATURES))), jnp.float32)
    global_state = global_state.at[:, :, 0].set(1.0)
    alive = jnp.ones((time_steps, n), bool)
    reset = jnp.zeros((time_steps, n), bool)
    reset = reset.at[0].set(True)
    returns = jnp.asarray(rng.normal(size=(time_steps, n)), jnp.float32)
    return Batch(inputs=inputs, global_state=global_state, action=action,
                 alive=alive, reset=reset, returns=returns, side=0)


def test_short_batch_pads_with_a_scalar_side(tmp_path):
    batch = _small_batch(time_steps=5, n=1, seed=1)
    short = batch._replace(side=jnp.asarray(0, jnp.int32))
    actor = Actor(width=16, heads=2, layers=1)
    critic = Critic(width=16)
    params = train_bc([short], K(1), 2, window=8,
                      actor=actor, critic=critic)
    assert set(params) == {"actor", "critic"}


def test_bc_overfits_a_small_batch(tmp_path):
    batch = _small_batch()
    actor = Actor(width=32, heads=2, layers=1)
    critic = Critic(width=32)
    checkpoint = tmp_path / "bc.msgpack"
    params = train_bc([batch], K(0), 200, window=batch.inputs.own.shape[0],
                      actor=actor, critic=critic, checkpoint_path=checkpoint)
    logits = actor_logits(actor, params["actor"], batch)
    predicted_turn = jnp.argmax(logits.turn, axis=-1)
    predicted_speed = jnp.argmax(logits.speed, axis=-1)
    predicted_target = jnp.argmax(logits.target, axis=-1)
    correct = (
        (predicted_turn == batch.action.turn)
        & (predicted_speed == batch.action.speed)
        & (predicted_target == batch.action.target).all(axis=-1)
    )
    accuracy = float(correct[batch.alive].mean())
    assert accuracy > 0.95, f"accuracy after 200 steps was {accuracy}"

    saved = load_checkpoint(checkpoint)
    assert saved["step"] == 200
    assert set(saved) >= {"actor", "critic"}
