"""State arrays and constants. Positions are metres (x east, y north); headings are
degrees clockwise from north; speeds are m/s. Slots 0-49 are side 0, 50-99 side 1."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.combat import ImpactQueue, empty_impact_queue
from navalsim.schema import MAX_PER_SIDE
from navalsim.settings import (
    IMPACT_CAPACITY, MAX_MOUNTS, N_WEAPON_GROUPS, TARGET_HOLD, TORPEDO_CAPACITY,
)
from navalsim.torpedoes import TorpedoPool, empty_torpedo_pool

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


def empty_history(n=MAX_SHIPS):
    lag = SHARE_LAG_STEPS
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
    max_hitpoints: jax.Array
    point_value: jax.Array
    fire_control_quality: jax.Array
    torpedo_protection: jax.Array # [ships] float32
    mount_present: jax.Array     # [ships, MAX_MOUNTS] bool
    mount_group: jax.Array       # [ships, MAX_MOUNTS] int32 (0=main, 1=secondary, 2=torpedo, -1=none)
    mount_ammo: jax.Array        # [ships, MAX_MOUNTS] int32
    mount_max_ammo: jax.Array    # [ships, MAX_MOUNTS] int32
    mount_ready_at_s: jax.Array  # [ships, MAX_MOUNTS] float32
    held_target: jax.Array       # [ships, N_WEAPON_GROUPS] int32
    held_target_s: jax.Array     # [ships, N_WEAPON_GROUPS] float32
    impacts: ImpactQueue
    fired_this_step: jax.Array   # [ships] bool
    torpedoes: TorpedoPool
    collision_active: jax.Array  # [ships, ships] bool
    dropped_impacts: jax.Array   # scalar int32 cumulative
    dropped_torpedoes: jax.Array # scalar int32 cumulative
    shells_fired: jax.Array      # [2] int32 cumulative by firing side
    shell_hits: jax.Array        # [2] int32 cumulative by firing side
    damage_credit: jax.Array     # [ships] float32 cumulative points credited
    done: jax.Array              # scalar bool, latches at battle end
    class_weapons: jax.Array     # [ships, N_WEAPON_GROUPS, 3] max range, total barrels, max calibre
    time_limit_s: jax.Array      # scalar int32 battle time limit in seconds


def empty_combat_fields():
    """Zero/default combat fields for hand-built test states."""
    zeros = jnp.zeros(MAX_SHIPS, jnp.float32)
    zero_mounts_i = jnp.zeros((MAX_SHIPS, MAX_MOUNTS), jnp.int32)
    return dict(
        max_hitpoints=zeros,
        point_value=zeros,
        fire_control_quality=jnp.ones(MAX_SHIPS, jnp.float32),
        torpedo_protection=zeros,
        mount_present=jnp.zeros((MAX_SHIPS, MAX_MOUNTS), bool),
        mount_group=jnp.full((MAX_SHIPS, MAX_MOUNTS), -1, jnp.int32),
        mount_ammo=zero_mounts_i,
        mount_max_ammo=zero_mounts_i,
        mount_ready_at_s=jnp.zeros((MAX_SHIPS, MAX_MOUNTS), jnp.float32),
        held_target=jnp.full((MAX_SHIPS, N_WEAPON_GROUPS), TARGET_HOLD, jnp.int32),
        held_target_s=jnp.zeros((MAX_SHIPS, N_WEAPON_GROUPS), jnp.float32),
        impacts=empty_impact_queue(IMPACT_CAPACITY),
        fired_this_step=jnp.zeros(MAX_SHIPS, bool),
        torpedoes=empty_torpedo_pool(TORPEDO_CAPACITY),
        collision_active=jnp.zeros((MAX_SHIPS, MAX_SHIPS), bool),
        dropped_impacts=jnp.int32(0),
        dropped_torpedoes=jnp.int32(0),
        shells_fired=jnp.zeros(2, jnp.int32),
        shell_hits=jnp.zeros(2, jnp.int32),
        damage_credit=zeros,
        done=jnp.bool_(False),
        class_weapons=jnp.zeros((MAX_SHIPS, N_WEAPON_GROUPS, 3), jnp.float32),
        time_limit_s=jnp.int32(14_400),
    )


def damage_tier(health):
    """0 undamaged, 1 light, 2 moderate, 3 heavy, 4 sunk."""
    afloat_tier = ((health <= 0.75).astype(jnp.int32) + (health <= 0.5)
                   + (health <= 0.25))
    return jnp.where(health <= 0, 4, afloat_tier)


def active(state):
    """Ships that are on the map and afloat."""
    return state.alive & ~state.withdrawn
