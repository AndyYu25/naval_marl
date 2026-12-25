"""Zero-sum team rewards, individual ship signals, and battle outcome."""

import jax
import jax.numpy as jnp

from navalsim.settings import (
    DRAW_MARGIN,
    REWARD_DAMAGE,
    REWARD_INDIVIDUAL,
    REWARD_INFO,
    REWARD_SINK,
    REWARD_WIN,
)

_EPS = 1e-6


def _fleet_value(state):
    """Mean of the two fleets' total point values, floored against division by zero."""
    value = jnp.asarray(state.point_value, jnp.float32)
    side = jnp.asarray(state.side, jnp.int32)
    total = _side_sums(value, side).sum() * 0.5
    return jnp.maximum(total, _EPS)


def _side_sums(values, side):
    """[2] sums of `values` over slots belonging to each side."""
    values = jnp.asarray(values, jnp.float32)
    one = (jnp.asarray(side, jnp.int32) == 1).astype(jnp.float32)
    return jnp.stack([(values * (1.0 - one)).sum(), (values * one).sum()])


def points_destroyed(state):
    """[2] points destroyed by each side (index = destroying side)."""
    value = jnp.asarray(state.point_value, jnp.float32)
    health = jnp.asarray(state.health, jnp.float32)
    removed = value * jnp.clip(1.0 - health, 0.0, 1.0)
    own_losses = _side_sums(removed, state.side)
    return own_losses[::-1]


def outcome(state):
    """[2] in {-1, 0, 1}: win, draw, or loss by net points destroyed."""
    destroyed = points_destroyed(state)
    margin = DRAW_MARGIN * _fleet_value(state)
    diff = destroyed[0] - destroyed[1]
    result = jnp.where(diff > margin, 1,
                       jnp.where(diff < -margin, -1, 0)).astype(jnp.int32)
    return jnp.stack([result, -result])


def credit_damage(shooter, target, damage_each, side, health_before, health_after,
                  point_value):
    """Credit the hitpoint fraction actually removed to each shooter's share.

    Shooters on the target's side get negative credit. Shooter -1 is ignored.
    Returns cumulative-credit deltas indexed by ship slot.
    """
    shooter = jnp.asarray(shooter, jnp.int32)
    target = jnp.asarray(target, jnp.int32)
    damage = jnp.asarray(damage_each, jnp.float32)
    side = jnp.asarray(side, jnp.int32)
    n_ships = side.shape[0]
    valid = ((shooter >= 0) & (shooter < n_ships)
             & (target >= 0) & (target < n_ships) & (damage > 0.0))
    safe_shooter = jnp.clip(shooter, 0, max(n_ships - 1, 0))
    safe_target = jnp.clip(target, 0, max(n_ships - 1, 0))
    delivered = jnp.where(valid, damage, 0.0)
    total_by_target = jax.ops.segment_sum(delivered, safe_target, num_segments=n_ships)
    share = delivered / jnp.maximum(total_by_target[safe_target], 1e-12)
    removed = jnp.clip(jnp.asarray(health_before, jnp.float32)[safe_target]
                       - jnp.asarray(health_after, jnp.float32)[safe_target], 0.0, 1.0)
    sign = jnp.where(side[safe_shooter] == side[safe_target], -1.0, 1.0)
    credit_each = share * removed * jnp.asarray(point_value, jnp.float32)[safe_target] * sign
    return jax.ops.segment_sum(credit_each, safe_shooter, num_segments=n_ships).astype(jnp.float32)


def team_reward(before, after):
    """Zero-sum team reward for one decision step; nothing after the battle ends."""
    value = jnp.asarray(after.point_value, jnp.float32)
    side = jnp.asarray(after.side, jnp.int32)
    normaliser = _fleet_value(after)
    before_health = jnp.asarray(before.health, jnp.float32)
    after_health = jnp.asarray(after.health, jnp.float32)

    removed = value * jnp.clip(before_health - after_health, 0.0, 1.0)
    own_losses = _side_sums(removed, side)
    damage = REWARD_DAMAGE * (own_losses[::-1] - own_losses) / normaliser

    sunk = ((before_health > 0.0) & (after_health <= 0.0)
            & ~jnp.asarray(before.withdrawn, bool)
            & ~jnp.asarray(after.withdrawn, bool))
    own_sunk = _side_sums(jnp.where(sunk, value, 0.0), side)
    sinking = REWARD_SINK * (own_sunk[::-1] - own_sunk) / normaliser

    from navalsim.sighting import side_sightings

    tracked = jnp.sum(jnp.asarray(side_sightings(after), jnp.float32) * value[None, :], axis=1)
    enemy_total = _side_sums(value, side)[::-1]
    share = tracked / jnp.maximum(enemy_total, _EPS)
    info = REWARD_INFO * (share[0] - share[1])
    information = jnp.stack([info, -info])

    first_done = (~jnp.asarray(before.done, bool)) & jnp.asarray(after.done, bool)
    win = jnp.where(first_done, REWARD_WIN * outcome(after).astype(jnp.float32), 0.0)

    total = damage + sinking + information + win
    return jnp.where(jnp.asarray(before.done, bool),
                     jnp.zeros(2, jnp.float32), total)


def ship_reward(before, after, team):
    """Per-ship reward: side team reward plus individual damage credit/loss."""
    value = jnp.asarray(after.point_value, jnp.float32)
    side = jnp.asarray(after.side, jnp.int32)
    n_ships = value.shape[0]
    credit_gain = (jnp.asarray(after.damage_credit, jnp.float32)
                   - jnp.asarray(before.damage_credit, jnp.float32))
    lost_fraction = jnp.clip(jnp.asarray(before.health, jnp.float32)
                             - jnp.asarray(after.health, jnp.float32), 0.0, 1.0)
    individual = REWARD_INDIVIDUAL * (credit_gain - value * lost_fraction) / _fleet_value(after)
    has_ship = ((jnp.asarray(after.max_hitpoints, jnp.float32) > 0.0) | (value > 0.0))
    reward = jnp.asarray(team, jnp.float32)[side] + individual
    reward = jnp.where(has_ship, reward, 0.0)
    return jnp.where(jnp.asarray(before.done, bool),
                     jnp.zeros(n_ships, jnp.float32), reward)
