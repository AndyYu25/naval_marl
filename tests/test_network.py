import jax
import jax.numpy as jnp
import numpy as np

from navaltrain.network import Actor, Critic
from navaltrain.record import ENTITY_SIZE, GLOBAL_FEATURES
from navalsim.policy_io import OWN, ShipInputs
from navalsim.settings import N_WEAPON_GROUPS

K = jax.random.PRNGKey


def _inputs(n, *, seed=0, batch=None, empty=False, target_mask=None):
    """Synthetic ShipInputs; ``batch`` adds a leading batch dimension."""
    rng = np.random.default_rng(seed)
    ships = 2 * n
    lead = () if batch is None else (batch,)
    own_shape = lead + (ships, len(OWN))
    entity_shape = lead + (ships, ships, ENTITY_SIZE)
    torpedo_shape = lead + (ships, 16, 6)
    if empty:
        own = jnp.zeros(own_shape, jnp.float32)
        entities = jnp.zeros(entity_shape, jnp.float32)
        present = jnp.zeros(lead + (ships, ships), bool)
        torpedoes = jnp.zeros(torpedo_shape, jnp.float32)
    else:
        own = jnp.asarray(rng.normal(size=own_shape), jnp.float32)
        entities = jnp.asarray(rng.normal(size=entity_shape), jnp.float32)
        present = jnp.ones(lead + (ships, ships), bool)
        torpedoes = jnp.asarray(rng.normal(size=torpedo_shape), jnp.float32)
        torpedoes = torpedoes.at[..., 0].set(1.0)
    if target_mask is None:
        target_mask = jnp.ones(lead + (ships, 3, 4 + n), bool)
    else:
        target_mask = jnp.asarray(target_mask, bool)
    return ShipInputs(own=own, entities=entities, present=present,
                      torpedoes=torpedoes, target_mask=target_mask)


def test_same_params_work_at_duel_and_flotilla_size():
    actor = Actor()
    duel = _inputs(1, seed=1)
    flotilla = _inputs(5, seed=2)
    carry1 = jnp.zeros((duel.own.shape[0], actor.width), jnp.float32)
    reset1 = jnp.zeros((duel.own.shape[0],), bool)
    params = actor.init(K(0), duel, carry1, reset1)

    logits1, carry1_out = actor.apply(params, duel, carry1, reset1)
    assert logits1.target.shape == (2, 3, 4 + 1)
    assert logits1.turn.shape == (2, 12)
    assert logits1.speed.shape == (2, 5)
    assert carry1_out.shape == (2, actor.width)

    carry5 = jnp.zeros((flotilla.own.shape[0], actor.width), jnp.float32)
    reset5 = jnp.zeros((flotilla.own.shape[0],), bool)
    logits5, carry5_out = actor.apply(params, flotilla, carry5, reset5)
    assert logits5.target.shape == (10, 3, 4 + 5)
    assert logits5.turn.shape == (10, 12)
    assert logits5.speed.shape == (10, 5)
    assert carry5_out.shape == (10, actor.width)
    assert all(bool(jnp.isfinite(x).all()) for x in logits5)


def test_finite_with_nothing_visible():
    actor = Actor()
    params_inputs = _inputs(1, seed=0)
    carry0 = jnp.zeros((2, actor.width), jnp.float32)
    reset = jnp.zeros((2,), bool)
    params = actor.init(K(0), params_inputs, carry0, reset)

    empty = _inputs(1, seed=0, batch=2, empty=True,
                    target_mask=np.zeros((2, 2, 3, 5), bool))
    carry = jnp.zeros((2, 2, actor.width), jnp.float32)
    reset_b = jnp.ones((2, 2), bool)
    logits, carry_out = actor.apply(params, empty, carry, reset_b)
    for field in logits:
        assert bool(jnp.isfinite(field).all())
        probs = jax.nn.softmax(field, axis=-1)
        assert bool(jnp.isfinite(probs).all())
    assert bool(jnp.isfinite(carry_out).all())


def test_masked_choices_have_zero_probability():
    actor = Actor()
    n = 2
    inputs = _inputs(n, seed=4)
    mask = np.zeros((2 * n, 3, 4 + n), bool)
    mask[:, :, 0] = True  # hold is always allowed
    mask[:, :, 2] = True  # weakest
    mask[:, 0, 4 + 1] = True  # one specific enemy for main guns
    inputs = inputs._replace(target_mask=jnp.asarray(mask))
    carry = jnp.zeros((2 * n, actor.width), jnp.float32)
    reset = jnp.zeros((2 * n,), bool)
    params = actor.init(K(0), inputs, carry, reset)
    logits, _ = actor.apply(params, inputs, carry, reset)
    probs = jax.nn.softmax(logits.target, axis=-1)
    masked = ~inputs.target_mask
    assert bool(masked.any())
    np.testing.assert_array_equal(np.asarray(probs)[np.asarray(masked)], 0.0)
    np.testing.assert_allclose(np.asarray(probs.sum(axis=-1)), 1.0, atol=1e-5)
