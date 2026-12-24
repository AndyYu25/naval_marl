"""Detection and delayed sharing of contacts. Sightings are sampled once per decision step."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.state import SHARE_LAG_STEPS, STAT, active, damage_tier


class Contacts(NamedTuple):
    """The shared picture per side: [2, ships] arrays, zero where nothing is known."""

    known: jax.Array
    pos: jax.Array
    heading: jax.Array
    speed: jax.Array
    tier: jax.Array
    age_s: jax.Array


def visible(state):
    """[observer, target]: does the observer see the target right now?"""
    radius = jnp.where(state.night, state.class_stats[:, STAT["spot_night_m"]],
                       state.class_stats[:, STAT["spot_day_m"]])
    distance = jnp.linalg.norm(state.pos[:, None] - state.pos[None, :], axis=-1)
    friendly = state.side[:, None] == state.side[None, :]
    on = active(state)
    return on[:, None] & on[None, :] & (friendly | (distance <= radius[:, None]))


def side_sightings(state):
    """[side, ship]: does any ship of that side see this enemy right now?"""
    enemy = state.side[None, :] != jnp.arange(2)[:, None]
    own = ~enemy
    return enemy & (own[:, :, None] & visible(state)[None]).any(axis=1)


def update_contacts(state):
    """Call once per decision step: publish the oldest sighting and record the newest."""
    h = state.contacts
    slot = h.count % SHARE_LAG_STEPS
    due = h.seen[slot] & (h.count >= SHARE_LAG_STEPS)
    return state._replace(contacts=h._replace(
        known=h.known | due,
        shared_pos=jnp.where(due[..., None], h.pos[slot], h.shared_pos),
        shared_heading=jnp.where(due, h.heading[slot], h.shared_heading),
        shared_speed=jnp.where(due, h.speed[slot], h.shared_speed),
        shared_tier=jnp.where(due, h.tier[slot], h.shared_tier),
        shared_time=jnp.where(due, h.time[slot], h.shared_time),
        seen=h.seen.at[slot].set(side_sightings(state)),
        pos=h.pos.at[slot].set(state.pos),
        heading=h.heading.at[slot].set(state.heading_deg),
        speed=h.speed.at[slot].set(state.speed),
        tier=h.tier.at[slot].set(damage_tier(state.health)),
        time=h.time.at[slot].set(state.t),
        count=h.count + 1,
    ))


def shared_contacts(state):
    h = state.contacts
    known = h.known & state.alive[None, :]  # a sinking is assumed to be noticed
    return Contacts(
        known=known,
        pos=jnp.where(known[..., None], h.shared_pos, 0),
        heading=jnp.where(known, h.shared_heading, 0),
        speed=jnp.where(known, h.shared_speed, 0),
        tier=jnp.where(known, h.shared_tier, 0),
        age_s=jnp.where(known, state.t - h.shared_time, 0),
    )
