"""Pure gun-fire primitives. The tunable constants here are starting settings."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.damage import apply_damage


class WeaponMount(NamedTuple):
    group: str
    calibre_in: float
    barrels: int
    rounds_per_minute: float
    max_range_m: float
    firing_arc_deg: tuple[tuple[float, float], ...]
    ammunition: int


class MountState(NamedTuple):
    ammunition: jax.Array
    ready_at_s: jax.Array


class FireResult(NamedTuple):
    state: MountState
    fired: jax.Array


class ImpactQueue(NamedTuple):
    target: jax.Array
    damage_hp: jax.Array
    arrival_time_s: jax.Array
    pending: jax.Array


def fire_mount(mount, state, now_s, distance_m, target_bearing_deg, ship_heading_deg,
               sees_target, shooter_side, target_side, target_active):
    """Fire one salvo when sight, side, range, arc, reload, and ammunition allow it."""
    relative = (target_bearing_deg - ship_heading_deg) % 360
    in_arc = jnp.zeros_like(relative, dtype=bool)
    for start, end in mount.firing_arc_deg:
        sector = ((relative >= start) & (relative <= end) if start <= end
                  else ((relative >= start) | (relative <= end)))
        in_arc = in_arc | sector
    eligible = (jnp.asarray(sees_target) & (shooter_side != target_side) & target_active
                & (distance_m <= mount.max_range_m) & in_arc
                & (now_s >= state.ready_at_s)
                & (state.ammunition >= mount.barrels))
    new_state = MountState(
        ammunition=jnp.where(eligible, state.ammunition - mount.barrels, state.ammunition),
        ready_at_s=jnp.where(eligible,
                             now_s + 60.0 / mount.rounds_per_minute,
                             state.ready_at_s),
    )
    return FireResult(new_state, eligible)


def hit_probability(range_m, max_range_m, *, night=False, fire_control_quality=1.0,
                    target_length_m=100.0, target_beam_m=12.0, target_aspect_deg=90.0,
                    target_speed_mps=0.0, shooter_turning=False, shooter_health=1.0,
                    held_target_s=0.0, training_multiplier=3.0):
    """Starting monotonic hit model; all modifiers are explicit for calibration."""
    range_fraction = jnp.clip(1.0 - jnp.asarray(range_m) / max_range_m, 0.0, 1.0)
    size = jnp.clip((target_length_m + target_beam_m) / 112.0, 0.5, 1.5)
    aspect = 0.75 + 0.25 * jnp.abs(jnp.sin(jnp.radians(target_aspect_deg)))
    motion = 1.0 / (1.0 + jnp.maximum(target_speed_mps, 0.0) / 50.0)
    turning = jnp.where(shooter_turning, 0.8, 1.0)
    tier = jnp.where(shooter_health > 0.75, 1.0,
                     jnp.where(shooter_health > 0.5, 0.9,
                               jnp.where(shooter_health > 0.25, 0.7, 0.45)))
    tracking = jnp.minimum(1.5, 1.0 + jnp.maximum(held_target_s, 0.0) / 300.0)
    darkness = jnp.where(night, 0.5, 1.0)
    base = 0.5 * range_fraction * size * aspect * motion * turning
    base *= jnp.maximum(fire_control_quality, 0.0) * tier * tracking * darkness
    return jnp.clip(base * training_multiplier, 0.0, 1.0)


def salvo_hits(key, probability):
    """Draw a reproducible Bernoulli hit result from a caller-owned JAX key."""
    return jax.random.bernoulli(key, jnp.clip(probability, 0.0, 1.0))


def shell_flight_time_s(range_m, shell_speed_mps=800.0):
    """Return flight time using the selected constant average shell velocity."""
    return jnp.maximum(range_m, 0.0) / shell_speed_mps


def deck_hit_probability(range_m, max_range_m, *, close_share=0.1, far_share=0.7):
    """Linearly raise deck-hit share from close to maximum gun range."""
    fraction = jnp.clip(jnp.asarray(range_m) / max_range_m, 0.0, 1.0)
    return close_share + fraction * (far_share - close_share)


def penetration_at(range_m, range_points_m, penetration_inches):
    """Linearly interpolate a supplied historical penetration row and clamp its ends."""
    return jnp.interp(range_m, jnp.asarray(range_points_m), jnp.asarray(penetration_inches))


def select_target_shortcut(mode, seen, active, sides, health, point_value, distance_m, shooter_side):
    """Select a valid enemy deterministically; return -1 if no legal target exists."""
    legal = jnp.asarray(seen) & jnp.asarray(active) & (jnp.asarray(sides) != shooter_side)
    if mode == "nearest":
        score = jnp.asarray(distance_m)
    elif mode in ("weakest", "most_damaged"):
        score = jnp.asarray(health)
    elif mode == "most_expensive":
        score = -jnp.asarray(point_value)
    else:
        raise ValueError(f"unknown target shortcut {mode!r}")
    selected = jnp.argmin(jnp.where(legal, score, jnp.inf))
    return jnp.where(legal.any(), selected, -1)


def empty_impact_queue(capacity):
    return ImpactQueue(jnp.zeros(capacity, jnp.int32), jnp.zeros(capacity),
                       jnp.zeros(capacity), jnp.zeros(capacity, bool))


def schedule_impact(queue, target, damage_hp, arrival_time_s):
    """Store one pending hit in the first free slot; a full queue leaves state intact."""
    free = ~queue.pending
    slot = jnp.argmax(free)
    available = free.any()
    return ImpactQueue(
        queue.target.at[slot].set(jnp.where(available, target, queue.target[slot])),
        queue.damage_hp.at[slot].set(jnp.where(available, damage_hp, queue.damage_hp[slot])),
        queue.arrival_time_s.at[slot].set(
            jnp.where(available, arrival_time_s, queue.arrival_time_s[slot])),
        queue.pending.at[slot].set(available | queue.pending[slot]),
    )


def resolve_impacts(queue, now_s, health, max_hitpoints):
    """Apply all due impacts together and clear only those queue entries."""
    due = queue.pending & (queue.arrival_time_s <= now_s)
    targets = jnp.clip(queue.target, 0, health.shape[0] - 1)
    damage = jnp.zeros_like(health).at[targets].add(jnp.where(due, queue.damage_hp, 0.0))
    updated = apply_damage(health, damage, max_hitpoints)
    return queue._replace(pending=queue.pending & ~due), updated
