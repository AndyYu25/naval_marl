"""Shared policy input features and action translation, built only from Obs."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.env import ASTERN_STEPS, N_SPEEDS
from navalsim.observe import FEATURE, ship_view
from navalsim.schema import MAP_M, TYPES
from navalsim.settings import (
    N_WEAPON_GROUPS,
    TARGET_HOLD,
    TARGET_MOST_EXPENSIVE,
    TARGET_NEAREST,
    TARGET_WEAKEST,
    WEAPON_GROUPS,
)
from navalsim.state import DECISION_S, STATS

TURN_DEG = (-180, -90, -45, -20, -10, -5, 0, 5, 10, 20, 45, 90)
SPEED_CHOICES = 5
_WEAPON_PARTS = ("range", "barrels", "calibre")
_CLASS_ENTITY_NAMES = (*STATS, *(f"is_{t}" for t in TYPES))
_WEAPON_ENTITY_NAMES = tuple(
    f"{group}_{part}" for group in WEAPON_GROUPS for part in _WEAPON_PARTS
)
ENTITY_NAMES = (
    "forward_m", "starboard_m", "rel_heading_sin", "rel_heading_cos",
    "speed", "health", "tier", "age", "friendly", "is_self", "seen_now",
    *_CLASS_ENTITY_NAMES, *_WEAPON_ENTITY_NAMES,
)
ENTITY = {name: i for i, name in enumerate(ENTITY_NAMES)}

OWN_NAMES = (
    "speed", "heading_sin", "heading_cos", "health",
    *(f"{g}_{part}" for g in WEAPON_GROUPS for part in ("ammo", "ready")),
    "to_west", "to_east", "to_south", "to_north", "night", "time_left",
)
OWN = {name: i for i, name in enumerate(OWN_NAMES)}

# Target-choice columns in target_mask[ships, 3, 4 + n]:
#   0 hold, 1 nearest, 2 weakest, 3 most expensive, 4+k enemy k (index within enemy side).
TARGET = {"hold": 0, "nearest": 1, "weakest": 2, "most_expensive": 3}
TORP_NAMES = ("present", "x", "y", "vx", "vy", "friendly")
TORP = {name: i for i, name in enumerate(TORP_NAMES)}

_READY_SCALE_S = 600.0


class PolicyAction(NamedTuple):
    turn: jax.Array   # [ships] int32 index into TURN_DEG
    speed: jax.Array  # [ships] int32 index: 0 astern, 1 stop, 2/3/4 ahead thirds
    target: jax.Array # [ships, 3] int32 target choice (TARGET / 4+k)


class ShipInputs(NamedTuple):
    own: jax.Array        # [ships, O]
    entities: jax.Array   # [ships, ships, E], own side first then enemy by within-side index
    present: jax.Array    # [ships, ships] bool
    torpedoes: jax.Array  # [ships, T, F]
    target_mask: jax.Array  # [ships, 3, 4 + n] bool


def ship_inputs(obs):
    """Convert a per-side Obs into per-ship ego-frame inputs without hidden truth."""
    n_ships = obs.ships.shape[1]
    n = n_ships // 2
    ship_idx = jnp.arange(n_ships, dtype=jnp.int32)
    side_of = (ship_idx // n).astype(jnp.int32)
    within = jnp.arange(n, dtype=jnp.int32)
    own_slots = side_of[:, None] * n + within[None, :]
    enemy_slots = (1 - side_of[:, None]) * n + within[None, :]
    order = jnp.concatenate([own_slots, enemy_slots], axis=1)

    views_ent, views_present = jax.vmap(ship_view, in_axes=(None, 0))(obs, ship_idx)
    ent = jnp.take_along_axis(views_ent, order[..., None], axis=1)
    present = jnp.take_along_axis(views_present, order, axis=1).astype(bool)
    seen_now = jnp.take_along_axis(obs.sees, order, axis=1).astype(bool)

    own_rows = obs.ships[side_of, ship_idx]
    self_x_m = own_rows[:, FEATURE["x"]] * MAP_M
    self_y_m = own_rows[:, FEATURE["y"]] * MAP_M
    self_hsin = own_rows[:, FEATURE["heading_sin"]]
    self_hcos = own_rows[:, FEATURE["heading_cos"]]

    dx = ent[..., FEATURE["x"]] * MAP_M - self_x_m[:, None]
    dy = ent[..., FEATURE["y"]] * MAP_M - self_y_m[:, None]
    forward_m = (dx * self_hsin[:, None] + dy * self_hcos[:, None]) / 20_000.0
    starboard_m = (dx * self_hcos[:, None] - dy * self_hsin[:, None]) / 20_000.0
    hsin = ent[..., FEATURE["heading_sin"]]
    hcos = ent[..., FEATURE["heading_cos"]]
    rel_sin = hsin * self_hcos[:, None] - hcos * self_hsin[:, None]
    rel_cos = hcos * self_hcos[:, None] + hsin * self_hsin[:, None]
    is_self = (order == ship_idx[:, None]).astype(jnp.float32)
    seen = seen_now.astype(jnp.float32)
    leading = jnp.stack([
        forward_m, starboard_m, rel_sin, rel_cos,
        ent[..., FEATURE["speed"]], ent[..., FEATURE["health"]],
        ent[..., FEATURE["tier"]], ent[..., FEATURE["age"]],
        ent[..., FEATURE["friendly"]], is_self, seen,
    ], axis=-1)
    class_feats = jnp.stack(
        [ent[..., FEATURE[name]] for name in _CLASS_ENTITY_NAMES], axis=-1)
    weapon_feats = jnp.stack(
        [ent[..., FEATURE[name]] for name in _WEAPON_ENTITY_NAMES], axis=-1)
    entities = jnp.concatenate([leading, class_feats, weapon_feats], axis=-1)
    entities = jnp.where(present[..., None], entities, 0.0).astype(jnp.float32)

    weapon_state = obs.weapons[side_of, ship_idx]
    own_cols = [
        own_rows[:, FEATURE["speed"]], own_rows[:, FEATURE["heading_sin"]],
        own_rows[:, FEATURE["heading_cos"]], own_rows[:, FEATURE["health"]],
    ]
    for group in range(N_WEAPON_GROUPS):
        own_cols.append(weapon_state[:, group, 0])
        own_cols.append(weapon_state[:, group, 1] / _READY_SCALE_S)
    x_norm = own_rows[:, FEATURE["x"]]
    y_norm = own_rows[:, FEATURE["y"]]
    own_cols.extend([
        x_norm, 1.0 - x_norm, y_norm, 1.0 - y_norm,
        jnp.broadcast_to(jnp.asarray(obs.night, jnp.float32), (n_ships,)),
        jnp.broadcast_to(jnp.asarray(obs.time_left, jnp.float32), (n_ships,)),
    ])
    own = jnp.stack(own_cols, axis=-1).astype(jnp.float32)
    within_self = ship_idx - side_of * n
    self_present = present[ship_idx, within_self]
    own = jnp.where(self_present[:, None], own, 0.0)

    torpedoes = obs.torpedoes[side_of].astype(jnp.float32)

    group_present = jnp.stack([
        own_rows[:, FEATURE[f"{g}_barrels"]] > 0.0 for g in WEAPON_GROUPS
    ], axis=1)  # [ships, 3]
    present_enemy = present[:, n:]
    any_enemy = present_enemy.any(axis=1)
    can_target = group_present & any_enemy[:, None]
    target_mask = jnp.zeros((n_ships, N_WEAPON_GROUPS, 4 + n), bool)
    target_mask = target_mask.at[:, :, TARGET["hold"]].set(True)
    target_mask = target_mask.at[:, :, 1:4].set(can_target[:, :, None])
    specific = group_present[:, :, None] & present_enemy[:, None, :]
    target_mask = target_mask.at[:, :, 4:].set(specific)

    return ShipInputs(own=own, entities=entities, present=present,
                      torpedoes=torpedoes, target_mask=target_mask)


def to_env_actions(action, obs):
    """Map PolicyAction indices to env heading/speed/weapon_target arrays."""
    n_ships = obs.ships.shape[1]
    n = n_ships // 2
    ship_idx = jnp.arange(n_ships, dtype=jnp.int32)
    side_of = (ship_idx // n).astype(jnp.int32)
    own_rows = obs.ships[side_of, ship_idx]

    hsin = own_rows[:, FEATURE["heading_sin"]]
    hcos = own_rows[:, FEATURE["heading_cos"]]
    heading = jnp.round(jnp.degrees(jnp.arctan2(hsin, hcos))).astype(jnp.int32) % 360
    turn = jnp.clip(jnp.asarray(action.turn, jnp.int32), 0, len(TURN_DEG) - 1)
    heading = (heading + jnp.asarray(TURN_DEG, jnp.int32)[turn]) % 360

    ahead = own_rows[:, FEATURE["speed_ahead_mps"]] * 25.0
    astern = own_rows[:, FEATURE["speed_astern_mps"]] * 25.0
    choice = jnp.clip(jnp.asarray(action.speed, jnp.int32), 0, SPEED_CHOICES - 1)
    speed_mps = jnp.where(
        choice == 0, -astern,
        jnp.where(choice == 1, 0.0,
                  jnp.where(choice == 2, ahead / 3.0,
                            jnp.where(choice == 3, 2.0 * ahead / 3.0, ahead))))
    speed = jnp.clip(
        ASTERN_STEPS + jnp.round(speed_mps * DECISION_S / 10.0),
        0, N_SPEEDS - 1,
    ).astype(jnp.int32)

    targets = jnp.asarray(action.target, jnp.int32)
    hold_mapped = jnp.where(
        targets == TARGET["hold"], TARGET_HOLD,
        jnp.where(targets == TARGET["nearest"], TARGET_NEAREST,
                  jnp.where(targets == TARGET["weakest"], TARGET_WEAKEST,
                            jnp.where(targets == TARGET["most_expensive"],
                                      TARGET_MOST_EXPENSIVE, TARGET_HOLD))))
    enemy_base = (1 - side_of) * n
    specific = enemy_base[:, None] + jnp.clip(targets - 4, 0, n - 1)
    weapon_target = jnp.where(targets >= 4, specific, hold_mapped).astype(jnp.int32)

    return {"heading": heading.astype(jnp.int32), "speed": speed,
            "weapon_target": weapon_target}
