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

from navalsim.schema import MAP_M, TYPES
from navalsim.settings import MAX_OBS_TORPEDOES, N_WEAPON_GROUPS, WEAPON_GROUPS
from navalsim.sighting import shared_contacts, side_sightings, visible
from navalsim.state import STATS, active, damage_tier
from navalsim.torpedoes import compute_torpedo_visibility

MAX_BATTLE_SECONDS = 14_400.0
_WEAPON_ENTITY_SCALE = jnp.tile(jnp.array([40_000.0, 20.0, 18.0], jnp.float32),
                                N_WEAPON_GROUPS)
_WEAPON_ENTITY_FEATURES = tuple(
    f"{group}_{part}" for group in WEAPON_GROUPS
    for part in ("range", "barrels", "calibre")
)

_SCALE = {
    "length_m": 300, "beam_m": 40, "displacement_t": 70_000, "speed_ahead_mps": 25,
    "speed_astern_mps": 25, "turn_radius_m": 1000, "accel_ahead_mps2": 0.2,
    "accel_astern_mps2": 0.2, "spot_day_m": 35_000, "spot_night_m": 35_000,
    "deck_in": 15, "deck_quality": 1, "belt_in": 15, "belt_quality": 1,
}

FEATURES = ("present", "x", "y", "heading_sin", "heading_cos", "speed", "friendly",
            "health", "tier", "age", *STATS, *(f"is_{t}" for t in TYPES),
            *_WEAPON_ENTITY_FEATURES)
FEATURE = {name: i for i, name in enumerate(FEATURES)}


class Obs(NamedTuple):
    ships: jax.Array     # [2, ships, len(FEATURES)]
    contacts: jax.Array  # [2, ships, len(FEATURES)]
    sees: jax.Array      # [ships, ships]
    mask: jax.Array      # [ships]
    weapons: jax.Array   # [2, ships, N_WEAPON_GROUPS, 2] (ammo_frac, ready_in_s), own/friendly only
    torpedoes: jax.Array # [2, obs_torpedoes, 6] (present, x, y, vx, vy, friendly)
    night: jax.Array     # scalar bool
    time_left: jax.Array # scalar float32 remaining seconds / 14,400


def _rows(state, pos, heading_deg, speed, friendly, health, tier, age_s):
    """Feature rows; positions, motion and damage may differ per viewing side."""
    h = jnp.radians(heading_deg)
    shape = friendly.shape
    changing = [jnp.ones(shape), pos[..., 0] / 150_000, pos[..., 1] / 150_000,
                jnp.sin(h), jnp.cos(h), speed / 25, friendly, health, tier / 3, age_s / 600]
    weapons = (jnp.asarray(state.class_weapons, jnp.float32).reshape(
        state.class_weapons.shape[0], -1) / _WEAPON_ENTITY_SCALE)
    fixed = jnp.concatenate([
        state.class_stats / jnp.array([_SCALE[name] for name in STATS], jnp.float32),
        jax.nn.one_hot(state.type_id, len(TYPES)),
        weapons,
    ], axis=-1)
    return jnp.concatenate([
        jnp.stack([jnp.broadcast_to(c, shape) for c in changing], axis=-1),
        jnp.broadcast_to(fixed, (*shape, fixed.shape[-1])),
    ], axis=-1)


def observe(state, obs_torpedoes=MAX_OBS_TORPEDOES):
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

    group_rows = []
    for g in range(N_WEAPON_GROUPS):
        in_grp = state.mount_present & (state.mount_group == g)
        ammo_left = jnp.where(in_grp, state.mount_ammo, 0).sum(axis=-1)
        ammo_max = jnp.where(in_grp, state.mount_max_ammo, 0).sum(axis=-1)
        ammo_frac = jnp.where(ammo_max > 0, ammo_left / jnp.maximum(ammo_max, 1), 0.0)
        ready = jnp.where(in_grp, jnp.maximum(state.mount_ready_at_s - state.t, 0.0), jnp.inf).min(axis=-1)
        ready_in = jnp.where(in_grp.any(axis=-1), ready, 0.0)
        group_rows.append(jnp.stack([ammo_frac, ready_in], axis=-1))
    weapon_state = jnp.stack(group_rows, axis=1)  # [ships, N_WEAPON_GROUPS, 2]
    weapons = jnp.where((on[None, :] & friendly)[..., None, None], weapon_state[None, ...], 0.0)

    pool = state.torpedoes
    visibility = compute_torpedo_visibility(pool, state.pos, state.alive, state.withdrawn, state.side)
    dist = jnp.linalg.norm(state.pos[:, None, :] - pool.pos[None, :, :], axis=-1)
    torpedo_rows = []
    for s in (0, 1):
        own = on & (state.side == s)
        min_dist = jnp.where(own[:, None], dist, jnp.inf).min(axis=0)
        # With no active ships left on this side, own torpedoes are still
        # visible; give them a finite fallback distance so they still rank.
        min_dist = jnp.where(jnp.isfinite(min_dist), min_dist, 0.0)
        friendly_torp = pool.side == s
        vis = visibility[s]
        score = jnp.where(vis, min_dist + jnp.where(friendly_torp, 1e9, 0.0), jnp.inf)
        pick = jnp.argsort(score, stable=True)[:obs_torpedoes]
        chosen_present = vis[pick]
        p = pool.pos[pick]
        v = pool.vel[pick]
        present_f = chosen_present.astype(jnp.float32)
        torpedo_rows.append(jnp.stack([
            present_f,
            jnp.where(chosen_present, p[:, 0] / MAP_M, 0.0),
            jnp.where(chosen_present, p[:, 1] / MAP_M, 0.0),
            jnp.where(chosen_present, v[:, 0] / 30.0, 0.0),
            jnp.where(chosen_present, v[:, 1] / 30.0, 0.0),
            jnp.where(chosen_present, friendly_torp[pick].astype(jnp.float32), 0.0),
        ], axis=-1))
    torpedoes = jnp.stack(torpedo_rows, axis=0)  # [2, obs_torpedoes, 6]

    remaining_s = jnp.maximum(
        jnp.asarray(state.time_limit_s, jnp.float32) - jnp.asarray(state.t, jnp.float32),
        0.0,
    )
    return Obs(ships=ships, contacts=contacts, sees=visible(state), mask=on,
               weapons=weapons, torpedoes=torpedoes,
               night=jnp.asarray(state.night, bool),
               time_left=remaining_s / MAX_BATTLE_SECONDS)


def ship_view(obs, i):
    """(entities[ships, F], present[ships]): own sightings first, else the shared contact."""
    per_side = obs.sees.shape[0] // 2
    side = jnp.asarray(i) // per_side
    own = obs.sees[i]
    entities = jnp.where(own[:, None], obs.ships[side], obs.contacts[side])
    entities = jnp.where(obs.mask[i], entities, 0)
    return entities, entities[:, FEATURE["present"]] > 0
