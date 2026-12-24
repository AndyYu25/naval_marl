"""Draw one battle from a scenario. Every output shape is fixed, so draws can be
jitted, vmapped, and later stacked across scenarios."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from navalsim.schema import (FORMATION_SPACING_M, FORMATIONS, MAP_M, MAX_PER_SIDE,
                             START_KINDS, TYPES)
from navalsim.state import MAX_SHIPS, SIDE, STATS, State, empty_history

_GROUPS = len(TYPES) + 1          # up to one limit per type, plus "unlimited"
_CENTRE = MAP_M / 2
_CLEARANCE_M = 1000.0             # gap kept between the two formations at the start


class ScenarioArrays(NamedTuple):
    counts: jax.Array        # [2] ships per side
    weights: jax.Array       # [2, classes]
    class_stats: jax.Array   # [classes, stats]
    class_type: jax.Array    # [classes]
    group_of_type: jax.Array # [2, types] limit group of each type
    group_min: jax.Array     # [2, groups]
    group_max: jax.Array     # [2, groups]
    formations: jax.Array    # [len(FORMATIONS)] allowed
    start_kinds: jax.Array   # [len(START_KINDS)] allowed
    distance_m: jax.Array    # [2] min, max
    night_share: jax.Array
    time_limit_s: jax.Array
    mirrored: jax.Array


def compile_scenario(scenario, classes):
    names = sorted(classes)
    weights = np.zeros((2, len(names)), np.float32)
    group_of_type = np.full((2, len(TYPES)), _GROUPS - 1, np.int32)
    group_min = np.zeros((2, _GROUPS), np.int32)
    group_max = np.full((2, _GROUPS), MAX_PER_SIDE, np.int32)
    for s in range(2):
        for name, weight in scenario.pools[s].items():
            weights[s, names.index(name)] = weight
        for g, limit in enumerate(scenario.type_limits[s]):
            for ship_type in limit.types:
                group_of_type[s, TYPES.index(ship_type)] = g
            group_min[s, g], group_max[s, g] = limit.min, limit.max
    return ScenarioArrays(
        counts=jnp.array(scenario.ships_per_side, jnp.int32),
        weights=jnp.array(weights),
        class_stats=jnp.array([[getattr(classes[n], f) for f in STATS] for n in names], jnp.float32),
        class_type=jnp.array([TYPES.index(classes[n].type) for n in names], jnp.int32),
        group_of_type=jnp.array(group_of_type),
        group_min=jnp.array(group_min),
        group_max=jnp.array(group_max),
        formations=jnp.array([f in scenario.formations for f in FORMATIONS]),
        start_kinds=jnp.array([k in scenario.start_kinds for k in START_KINDS]),
        distance_m=jnp.array(scenario.distance_m, jnp.float32),
        night_share=jnp.float32(scenario.night_share),
        time_limit_s=jnp.int32(scenario.time_limit_steps * 20),
        mirrored=jnp.bool_(scenario.mirrored),
    )


def _pick(key, allowed):
    """Uniform choice among the True entries."""
    return jax.random.categorical(key, jnp.where(allowed, 0.0, -jnp.inf))


def _draw_classes(key, a, s):
    """Weighted class draw, one ship at a time, keeping every type limit satisfiable."""
    count = a.counts[s]
    group = a.group_of_type[s][a.class_type]          # limit group of each class
    low, high = a.group_min[s], a.group_max[s]

    def step(filled, inputs):
        i, k = inputs
        in_play = i < count
        deficit = jnp.maximum(low - filled, 0).sum()
        eligible = (a.weights[s] > 0) & (filled[group] < high[group])
        # Once only the unmet minimums are left to place, draw from those groups.
        eligible &= jnp.where(count - i <= deficit, filled[group] < low[group], True)
        logits = jnp.where(eligible, jnp.log(jnp.maximum(a.weights[s], 1e-30)), -jnp.inf)
        choice = jax.random.categorical(k, jnp.where(in_play, logits, 0.0))
        filled = filled.at[group[choice]].add(in_play.astype(jnp.int32))
        return filled, choice

    keys = jax.random.split(key, MAX_PER_SIDE)
    _, classes = jax.lax.scan(step, jnp.zeros(_GROUPS, jnp.int32),
                              (jnp.arange(MAX_PER_SIDE), keys))
    return classes


def _formation(kind, count):
    """Ship offsets as (forward, starboard), centred on the formation, and its radius."""
    k = jnp.arange(MAX_PER_SIDE, dtype=jnp.float32)
    gap = FORMATION_SPACING_M
    row, arm = jnp.ceil(k / 2), jnp.where(k % 2 == 1, 1.0, -1.0)
    diagonal = gap * jnp.sqrt(0.5)
    shapes = jnp.stack([
        jnp.stack([-gap * k, jnp.zeros_like(k)], axis=-1),            # line ahead
        jnp.stack([jnp.zeros_like(k), gap * k], axis=-1),             # line abreast
        jnp.stack([-diagonal * row, arm * diagonal * row], axis=-1),  # wedge
    ])
    mask = (jnp.arange(MAX_PER_SIDE) < count)[:, None]
    offsets = shapes[kind]
    offsets = offsets - jnp.where(mask, offsets, 0).sum(axis=0) / count
    offsets = jnp.where(mask, offsets, 0)
    return offsets, jnp.linalg.norm(offsets, axis=-1).max()


def _unit(heading_deg):
    """Unit vectors forward and to starboard for a heading."""
    h = jnp.radians(heading_deg)
    return jnp.stack([jnp.sin(h), jnp.cos(h)]), jnp.stack([jnp.cos(h), -jnp.sin(h)])


def draw_battle(key, a):
    (k_class0, k_class1, k_form0, k_form1, k_kind, k_dist, k_bearing,
     k_head0, k_head1, k_night) = jax.random.split(key, 10)

    mirrored = a.mirrored
    classes0 = _draw_classes(k_class0, a, 0)
    classes1 = jnp.where(mirrored, classes0, _draw_classes(k_class1, a, 1))
    form0 = _pick(k_form0, a.formations)
    form1 = jnp.where(mirrored, form0, _pick(k_form1, a.formations))
    offsets0, radius0 = _formation(form0, a.counts[0])
    offsets1, radius1 = _formation(form1, a.counts[1])

    meeting = _pick(k_kind, a.start_kinds) == START_KINDS.index("meeting")
    low, high = a.distance_m
    low = jnp.where(meeting, low / 2, low)
    distance = jax.random.uniform(k_dist, minval=low, maxval=high)
    distance = jnp.maximum(distance, radius0 + radius1 + _CLEARANCE_M)

    bearing = jax.random.uniform(k_bearing, maxval=360.0)  # from side 0 toward side 1
    head0 = jnp.where(meeting, jax.random.uniform(k_head0, maxval=360.0), bearing)
    other = jax.random.uniform(k_head1, maxval=360.0)
    head1 = jnp.where(meeting, jnp.where(mirrored, head0 + 180, other), bearing + 180) % 360

    toward, _ = _unit(bearing)

    def place(offsets, heading, centre):
        forward, starboard = _unit(heading)
        return centre + offsets[:, :1] * forward + offsets[:, 1:] * starboard

    pos = jnp.concatenate([
        place(offsets0, head0, _CENTRE - toward * distance / 2),
        place(offsets1, head1, _CENTRE + toward * distance / 2),
    ])
    slot = jnp.arange(MAX_SHIPS)
    alive = slot % MAX_PER_SIDE < a.counts[SIDE]
    class_id = jnp.where(alive, jnp.concatenate([classes0, classes1]), 0)
    stats = jnp.where(alive[:, None], a.class_stats[class_id], 0)

    # Each fleet starts at two thirds of its slowest ship's speed.
    top = jnp.where(alive, stats[:, STATS.index("speed_ahead_mps")], jnp.inf)
    cruise = top.reshape(2, MAX_PER_SIDE).min(axis=1) * 2 / 3

    return State(
        pos=jnp.where(alive[:, None], pos, 0),
        heading_deg=jnp.where(alive, jnp.repeat(jnp.stack([head0 % 360, head1]), MAX_PER_SIDE), 0),
        speed=jnp.where(alive, cruise[SIDE], 0),
        side=SIDE,
        alive=alive,
        withdrawn=jnp.zeros(MAX_SHIPS, bool),
        health=jnp.where(alive, 1.0, 0.0),
        class_id=class_id,
        type_id=jnp.where(alive, a.class_type[class_id], 0),
        class_stats=stats,
        contacts=empty_history(),
        night=jax.random.bernoulli(k_night, a.night_share),
        t=jnp.int32(0),
    )
