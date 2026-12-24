"""Observation tables. Built per viewing side so that no hidden truth reaches a policy.

ships[s, j]    what side s knows about ship j right now: its own ships exactly, enemies
               only while some ship of side s sees them, and then without hitpoints.
contacts[s, j] the delayed shared picture of enemy j (last known, with its age).
sees[i, j]     whether ship i itself sees ship j.
mask[i]        slot i holds a ship that can act. For the trainer, not a policy input.

Use ship_view(obs, i) for what ship i may know: it never passes another ship's current
sighting on before the sharing delay."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.schema import TYPES
from navalsim.sighting import shared_contacts, side_sightings, visible
from navalsim.state import SIDE, STATS, active, damage_tier

_SCALE = {
    "length_m": 300, "beam_m": 40, "displacement_t": 70_000, "speed_ahead_mps": 25,
    "speed_astern_mps": 25, "turn_radius_m": 1000, "accel_ahead_mps2": 0.2,
    "accel_astern_mps2": 0.2, "spot_day_m": 35_000, "spot_night_m": 35_000,
    "deck_in": 15, "deck_quality": 1, "belt_in": 15, "belt_quality": 1,
}

FEATURES = ("present", "x", "y", "heading_sin", "heading_cos", "speed", "friendly",
            "health", "tier", "age", *STATS, *(f"is_{t}" for t in TYPES))
FEATURE = {name: i for i, name in enumerate(FEATURES)}


class Obs(NamedTuple):
    ships: jax.Array     # [2, ships, len(FEATURES)]
    contacts: jax.Array  # [2, ships, len(FEATURES)]
    sees: jax.Array      # [ships, ships]
    mask: jax.Array      # [ships]


def _rows(state, pos, heading_deg, speed, friendly, health, tier, age_s):
    """Feature rows; positions, motion and damage may differ per viewing side."""
    h = jnp.radians(heading_deg)
    shape = friendly.shape
    changing = [jnp.ones(shape), pos[..., 0] / 150_000, pos[..., 1] / 150_000,
                jnp.sin(h), jnp.cos(h), speed / 25, friendly, health, tier / 3, age_s / 600]
    fixed = jnp.concatenate([
        state.class_stats / jnp.array([_SCALE[name] for name in STATS], jnp.float32),
        jax.nn.one_hot(state.type_id, len(TYPES)),
    ], axis=-1)
    return jnp.concatenate([
        jnp.stack([jnp.broadcast_to(c, shape) for c in changing], axis=-1),
        jnp.broadcast_to(fixed, (*shape, fixed.shape[-1])),
    ], axis=-1)


def observe(state):
    on = active(state)
    friendly = state.side[None, :] == jnp.arange(2)[:, None]        # [2, ships]

    live = _rows(state, state.pos, state.heading_deg, state.speed, friendly,
                 jnp.where(friendly, state.health, 0), damage_tier(state.health),
                 jnp.zeros(friendly.shape))
    shown = on & (friendly | side_sightings(state))
    ships = jnp.where(shown[..., None], live, 0)

    c = shared_contacts(state)
    stale = _rows(state, c.pos, c.heading, c.speed, friendly,
                  jnp.zeros(friendly.shape), c.tier, c.age_s)
    contacts = jnp.where(c.known[..., None], stale, 0)

    return Obs(ships=ships, contacts=contacts, sees=visible(state), mask=on)


def ship_view(obs, i):
    """(entities[ships, F], present[ships]): own sightings first, else the shared contact."""
    side = SIDE[i]
    own = obs.sees[i]
    entities = jnp.where(own[:, None], obs.ships[side], obs.contacts[side])
    entities = jnp.where(obs.mask[i], entities, 0)
    return entities, entities[:, FEATURE["present"]] > 0
