"""Policy actor and central critic networks (Flax Linen).

The actor is independent of the number of ship slots: entity rows are encoded
with a shared MLP, mixed by masked self-attention, pooled with torpedo tokens
and the ship's own row, passed through a GRU, then read out by turn/speed heads
and a target head whose enemy-k logits are dot products with that enemy's
entity embedding.  ``as_policy(actor, greedy)`` adapts the actor to the
``(params, carry, inputs, key) -> (PolicyAction, carry)`` interface used by
``navalsim.match.play``.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from navalsim.policy_io import PolicyAction, SPEED_CHOICES, TURN_DEG


class PolicyLogits(NamedTuple):
    turn: jax.Array    # [..., 12]
    speed: jax.Array   # [..., 5]
    target: jax.Array  # [..., 3, 4 + n], masked choices set to a large negative


def _masked_softmax(logits, mask, axis=-1):
    masked = jnp.where(mask, logits, -1e9)
    return jax.nn.softmax(masked, axis=axis)


class SelfAttentionBlock(nn.Module):
    width: int = 128
    heads: int = 4

    @nn.compact
    def __call__(self, x, present):
        # x: [..., ships, width], present: [..., ships] bool
        h = nn.LayerNorm()(x)
        qkv = nn.Dense(3 * self.width)(h)
        *lead, seq, _ = qkv.shape
        head_dim = self.width // self.heads
        qkv = qkv.reshape(*lead, seq, 3, self.heads, head_dim)
        q = qkv[..., :, 0, :, :]
        k = qkv[..., :, 1, :, :]
        v = qkv[..., :, 2, :, :]
        # move heads before the token axis: [..., heads, seq, head_dim]
        q = jnp.swapaxes(q, -3, -2)
        k = jnp.swapaxes(k, -3, -2)
        v = jnp.swapaxes(v, -3, -2)
        logits = jnp.einsum("...hqd,...hkd->...hqk", q, k) / jnp.sqrt(float(head_dim))
        key_mask = present[..., None, None, :]
        weights = _masked_softmax(logits, key_mask, axis=-1)
        attn = jnp.einsum("...hqk,...hkd->...hqd", weights, v)
        attn = jnp.swapaxes(attn, -3, -2).reshape(*lead, seq, self.width)
        x = x + nn.Dense(self.width)(attn)
        h = nn.LayerNorm()(x)
        h = nn.Dense(self.width)(h)
        h = nn.gelu(h)
        h = nn.Dense(self.width)(h)
        return x + h


class Actor(nn.Module):
    width: int = 128
    heads: int = 4
    layers: int = 2

    @nn.compact
    def __call__(self, inputs, carry, reset):
        own = jnp.asarray(inputs.own, jnp.float32)
        entities = jnp.asarray(inputs.entities, jnp.float32)
        present = jnp.asarray(inputs.present, bool)
        torpedoes = jnp.asarray(inputs.torpedoes, jnp.float32)
        target_mask = jnp.asarray(inputs.target_mask, bool)

        x = nn.Dense(self.width)(entities)
        x = nn.gelu(x)
        x = nn.Dense(self.width)(x)
        for i in range(self.layers):
            x = SelfAttentionBlock(width=self.width, heads=self.heads,
                                   name=f"block_{i}")(x, present)

        entity_mask = present.astype(jnp.float32)[..., None]
        entity_pool = ((x * entity_mask).sum(axis=-2)
                       / jnp.maximum(entity_mask.sum(axis=-2), 1.0))

        torpedo_present = torpedoes[..., 0] > 0.5
        torpedo_embed = nn.Dense(self.width)(torpedoes)
        torpedo_embed = nn.gelu(torpedo_embed)
        torpedo_mask = torpedo_present.astype(jnp.float32)[..., None]
        torpedo_pool = ((torpedo_embed * torpedo_mask).sum(axis=-2)
                        / jnp.maximum(torpedo_mask.sum(axis=-2), 1.0))

        own_embed = nn.Dense(self.width)(own)
        own_embed = nn.gelu(own_embed)
        own_embed = nn.Dense(self.width)(own_embed)

        fused = jnp.concatenate([entity_pool, torpedo_pool, own_embed], axis=-1)
        fused = nn.Dense(self.width)(fused)
        fused = nn.gelu(fused)

        h = jnp.asarray(carry, jnp.float32)
        reset_arr = jnp.asarray(reset, bool)
        reset_arr = jnp.broadcast_to(reset_arr, h.shape[:-1])
        h_in = jnp.where(reset_arr[..., None], jnp.zeros_like(h), h)
        new_carry, out = nn.GRUCell(features=self.width, name="gru")(h_in, fused)

        turn_logits = nn.Dense(len(TURN_DEG), name="turn")(out)
        speed_logits = nn.Dense(SPEED_CHOICES, name="speed")(out)

        shortcuts = nn.Dense(3 * 4, name="shortcut")(out)
        shortcuts = shortcuts.reshape(*out.shape[:-1], 3, 4)
        queries = nn.Dense(3 * self.width, name="target_query")(out)
        queries = queries.reshape(*out.shape[:-1], 3, self.width)

        n = entities.shape[-2] // 2
        enemy_embeddings = x[..., n:, :]
        enemy_logits = jnp.einsum("...gw,...nw->...gn", queries,
                                  enemy_embeddings) / jnp.sqrt(float(self.width))
        target_logits = jnp.concatenate([shortcuts, enemy_logits], axis=-1)
        target_logits = jnp.where(target_mask, target_logits, -1e9)

        logits = PolicyLogits(
            turn=turn_logits.astype(jnp.float32),
            speed=speed_logits.astype(jnp.float32),
            target=target_logits.astype(jnp.float32),
        )
        return logits, new_carry


class Critic(nn.Module):
    width: int = 128

    @nn.compact
    def __call__(self, global_state, side):
        gs = jnp.asarray(global_state, jnp.float32)
        side = jnp.broadcast_to(jnp.asarray(side, jnp.int32), gs.shape[:-2])
        present = gs[..., 0] > 0.5
        h = nn.Dense(self.width)(gs)
        h = nn.gelu(h)
        h = nn.Dense(self.width)(h)
        mask = present.astype(jnp.float32)[..., None]
        pooled = ((h * mask).sum(axis=-2)
                  / jnp.maximum(mask.sum(axis=-2), 1.0))
        side_onehot = jax.nn.one_hot(jnp.clip(side, 0, 1), 2).astype(jnp.float32)
        x = jnp.concatenate([pooled, side_onehot], axis=-1)
        x = nn.Dense(self.width)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.width)(x)
        x = nn.gelu(x)
        return nn.Dense(1)(x)[..., 0].astype(jnp.float32)


def _lead_shape(shape):
    return tuple(int(dim) for dim in shape)


def as_policy(actor, greedy):
    """Wrap an Actor module as a ``play`` policy function.

    Returned callable signature: ``(params, carry, inputs, key) ->
    (PolicyAction, carry)``.  Its ``init_carry(inputs)`` attribute returns the
    zero GRU carry matching ``inputs``' leading shape.
    """
    width = int(actor.width)

    def init_carry(inputs):
        return jnp.zeros(tuple(inputs.own.shape[:-1]) + (width,), jnp.float32)

    def policy(params, carry, inputs, key):
        reset = jnp.zeros(tuple(inputs.own.shape[:-1]), bool)
        logits, new_carry = actor.apply(params, inputs, carry, reset)
        lead = _lead_shape(logits.turn.shape[:-1])
        if greedy:
            turn = jnp.argmax(logits.turn, axis=-1)
            speed = jnp.argmax(logits.speed, axis=-1)
            target = jnp.argmax(logits.target, axis=-1)
        else:
            count = int(np.prod(lead)) if lead else 1
            keys = jax.random.split(key, count)
            flat_turn = logits.turn.reshape((count, -1))
            flat_speed = logits.speed.reshape((count, -1))
            flat_target = logits.target.reshape((count, 3, -1))
            turn = jax.vmap(lambda k, row: jax.random.categorical(k, row))(
                keys, flat_turn).reshape(lead)
            speed = jax.vmap(lambda k, row: jax.random.categorical(k, row))(
                keys, flat_speed).reshape(lead)
            target = jax.vmap(
                lambda k, rows: jax.vmap(
                    lambda r: jax.random.categorical(k, r))(rows)
            )(keys, flat_target).reshape(lead + (3,))
        action = PolicyAction(
            turn=turn.astype(jnp.int32),
            speed=speed.astype(jnp.int32),
            target=target.astype(jnp.int32),
        )
        return action, new_carry

    policy.init_carry = init_carry
    return policy
