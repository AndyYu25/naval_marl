"""State arrays and constants. Positions are metres (x east, y north); headings are
degrees clockwise from north; speeds are m/s. Slots 0-49 are side 0, 50-99 side 1."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.schema import MAX_PER_SIDE

MAX_SHIPS = 2 * MAX_PER_SIDE
DECISION_S = 20
SUBSTEP_S = 2
SHARE_LAG_STEPS = 3  # friendly contacts arrive this many decision steps late

# Columns of State.class_stats.
STATS = (
    "length_m", "beam_m", "displacement_t", "speed_ahead_mps", "speed_astern_mps",
    "turn_radius_m", "accel_ahead_mps2", "accel_astern_mps2", "spot_day_m", "spot_night_m",
    "deck_in", "deck_quality", "belt_in", "belt_quality",
)
STAT = {name: i for i, name in enumerate(STATS)}

SIDE = jnp.repeat(jnp.arange(2), MAX_PER_SIDE)


class ContactHistory(NamedTuple):
    """What each side saw at recent decision steps, and what has reached the shared picture."""

    seen: jax.Array          # [LAG, 2, ships] ring buffer of raw sightings
    pos: jax.Array           # [LAG, ships, 2]
    heading: jax.Array       # [LAG, ships]
    speed: jax.Array         # [LAG, ships]
    tier: jax.Array          # [LAG, ships] damage tier
    time: jax.Array          # [LAG] seconds of each snapshot
    count: jax.Array         # snapshots recorded so far
    known: jax.Array         # [2, ships] shared picture, per side
    shared_pos: jax.Array    # [2, ships, 2]
    shared_heading: jax.Array
    shared_speed: jax.Array
    shared_tier: jax.Array
    shared_time: jax.Array   # [2, ships] when the shared sighting was made


def empty_history():
    lag, n = SHARE_LAG_STEPS, MAX_SHIPS
    return ContactHistory(
        seen=jnp.zeros((lag, 2, n), bool), pos=jnp.zeros((lag, n, 2)),
        heading=jnp.zeros((lag, n)), speed=jnp.zeros((lag, n)),
        tier=jnp.zeros((lag, n), jnp.int32),
        time=jnp.zeros(lag, jnp.int32), count=jnp.int32(0),
        known=jnp.zeros((2, n), bool), shared_pos=jnp.zeros((2, n, 2)),
        shared_heading=jnp.zeros((2, n)), shared_speed=jnp.zeros((2, n)),
        shared_tier=jnp.zeros((2, n), jnp.int32),
        shared_time=jnp.zeros((2, n), jnp.int32),
    )


class State(NamedTuple):
    pos: jax.Array          # [ships, 2]
    heading_deg: jax.Array
    speed: jax.Array
    side: jax.Array
    alive: jax.Array        # False for sunk ships and empty slots
    withdrawn: jax.Array    # left the map
    health: jax.Array       # fraction of hitpoints left
    class_id: jax.Array     # index into the sorted class names
    type_id: jax.Array      # index into schema.TYPES
    class_stats: jax.Array  # [ships, len(STATS)]
    contacts: ContactHistory
    night: jax.Array
    t: jax.Array            # seconds


def damage_tier(health):
    """0 undamaged, 1 light, 2 moderate, 3 heavy, 4 sunk."""
    afloat_tier = ((health <= 0.75).astype(jnp.int32) + (health <= 0.5)
                   + (health <= 0.25))
    return jnp.where(health <= 0, 4, afloat_tier)


def active(state):
    """Ships that are on the map and afloat."""
    return state.alive & ~state.withdrawn
