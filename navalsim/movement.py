"""Turning and speed. Turn rate is speed over turning radius, so a stopped ship cannot turn."""

import jax.numpy as jnp

from navalsim.damage import damage_multiplier
from navalsim.schema import MAP_M
from navalsim.state import STAT, active


def substep_move(state, heading_cmd_deg, speed_cmd_mps, dt):
    stat = lambda name: state.class_stats[:, STAT[name]]
    moving = active(state)
    tier_mult = damage_multiplier(state.health)

    target = jnp.clip(
        speed_cmd_mps,
        -stat("speed_astern_mps") * tier_mult,
        stat("speed_ahead_mps") * tier_mult,
    )
    accel = jnp.where(target > state.speed, stat("accel_ahead_mps2"), stat("accel_astern_mps2"))
    speed = state.speed + jnp.clip(target - state.speed, -accel * dt, accel * dt)

    radius = jnp.maximum(stat("turn_radius_m"), 1.0)  # empty slots have no radius
    max_turn = jnp.degrees(jnp.abs(speed) / radius * dt)
    error = (heading_cmd_deg - state.heading_deg + 180) % 360 - 180
    heading = jnp.where(jnp.abs(error) <= max_turn, heading_cmd_deg,
                        state.heading_deg + jnp.sign(error) * max_turn) % 360

    h = jnp.radians(heading)
    pos = state.pos + (speed * dt)[:, None] * jnp.stack([jnp.sin(h), jnp.cos(h)], axis=-1)
    left = moving & ((pos < 0) | (pos > MAP_M)).any(axis=-1)

    return state._replace(
        pos=jnp.where(moving[:, None], pos, state.pos),
        heading_deg=jnp.where(moving, heading, state.heading_deg),
        speed=jnp.where(left, 0.0, jnp.where(moving, speed, state.speed)),
        withdrawn=state.withdrawn | left,
    )
