"""Armor checks and hitpoint damage primitives."""

import jax.numpy as jnp


def effective_armor_in(thickness_in, quality):
    return jnp.asarray(thickness_in) * jnp.asarray(quality)


def penetrates(penetration_in, armor_thickness_in, armor_quality):
    return jnp.asarray(penetration_in) >= effective_armor_in(armor_thickness_in, armor_quality)


def hit_damage(calibre_in, penetrated, *, damage_per_cubic_in=1.0):
    full = damage_per_cubic_in * jnp.asarray(calibre_in) ** 3
    return full * jnp.where(penetrated, 1.0, 0.1)


def apply_damage(health, damage_hp, max_hitpoints):
    """Apply absolute hitpoint damage and return remaining health fraction."""
    remaining = jnp.maximum(jnp.asarray(health) * max_hitpoints - damage_hp, 0.0)
    return jnp.where(health > 0, remaining / max_hitpoints, 0.0)


def damage_multiplier(health):
    health = jnp.asarray(health)
    return jnp.where(health <= 0, 0.0,
                     jnp.where(health > 0.75, 1.0,
                               jnp.where(health > 0.5, 0.9,
                                         jnp.where(health > 0.25, 0.7, 0.45))))
