"""Draw one battle from a scenario. Every output shape is fixed, so draws can be
jitted, vmapped, and later stacked across scenarios."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from navalsim.combat import empty_impact_queue
from navalsim.schema import (FORMATION_SPACING_M, FORMATIONS, MAP_M, MAX_PER_SIDE,
                             START_KINDS, TYPES)
from navalsim.settings import (GROUP_TORPEDO, IMPACT_CAPACITY, MAX_ARC_SECTORS,
                               MAX_MOUNTS, N_WEAPON_GROUPS, TARGET_HOLD,
                               WEAPON_GROUPS,
                               default_hitpoints, default_point_value,
                               default_torpedo_speed_mps,
                               default_torpedo_spot_range_m,
                               default_torpedo_spread_deg,
                               default_torpedo_warhead_hp)
from navalsim.sizes import Sizes, validate_sizes
from navalsim.state import STATS, State, empty_history
from navalsim.torpedoes import empty_torpedo_pool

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
    class_hitpoints: jax.Array          # [classes]
    class_point_value: jax.Array        # [classes]
    class_fire_control: jax.Array       # [classes]
    class_torpedo_protection: jax.Array # [classes]
    mount_present: jax.Array            # [classes, MAX_MOUNTS] bool
    mount_group: jax.Array              # [classes, MAX_MOUNTS] int32 (0=main, 1=secondary, 2=torpedo)
    mount_calibre_in: jax.Array         # [classes, MAX_MOUNTS]
    mount_barrels: jax.Array            # [classes, MAX_MOUNTS] int32
    mount_rpm: jax.Array                # [classes, MAX_MOUNTS]
    mount_max_range_m: jax.Array        # [classes, MAX_MOUNTS]
    mount_ammo: jax.Array               # [classes, MAX_MOUNTS] int32
    mount_arcs: jax.Array               # [classes, MAX_MOUNTS, MAX_ARC_SECTORS, 2]
    mount_arc_present: jax.Array        # [classes, MAX_MOUNTS, MAX_ARC_SECTORS] bool
    mount_torp_speed_mps: jax.Array     # [classes, MAX_MOUNTS]
    mount_torp_warhead_hp: jax.Array    # [classes, MAX_MOUNTS]
    mount_torp_spot_range_m: jax.Array  # [classes, MAX_MOUNTS]
    mount_torp_spread_deg: jax.Array    # [classes, MAX_MOUNTS]


def compile_scenario(scenario, classes):
    names = sorted(classes)
    n_classes = len(names)
    weights = np.zeros((2, n_classes), np.float32)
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

    class_hitpoints = np.zeros(n_classes, np.float32)
    class_point_value = np.zeros(n_classes, np.float32)
    class_fire_control = np.ones(n_classes, np.float32)
    class_torpedo_protection = np.zeros(n_classes, np.float32)
    mount_present = np.zeros((n_classes, MAX_MOUNTS), bool)
    mount_group = np.full((n_classes, MAX_MOUNTS), -1, np.int32)
    mount_calibre_in = np.zeros((n_classes, MAX_MOUNTS), np.float32)
    mount_barrels = np.zeros((n_classes, MAX_MOUNTS), np.int32)
    mount_rpm = np.zeros((n_classes, MAX_MOUNTS), np.float32)
    mount_max_range_m = np.zeros((n_classes, MAX_MOUNTS), np.float32)
    mount_ammo = np.zeros((n_classes, MAX_MOUNTS), np.int32)
    mount_arcs = np.zeros((n_classes, MAX_MOUNTS, MAX_ARC_SECTORS, 2), np.float32)
    mount_arc_present = np.zeros((n_classes, MAX_MOUNTS, MAX_ARC_SECTORS), bool)
    mount_torp_speed_mps = np.zeros((n_classes, MAX_MOUNTS), np.float32)
    mount_torp_warhead_hp = np.zeros((n_classes, MAX_MOUNTS), np.float32)
    mount_torp_spot_range_m = np.zeros((n_classes, MAX_MOUNTS), np.float32)
    mount_torp_spread_deg = np.zeros((n_classes, MAX_MOUNTS), np.float32)

    for c_idx, name in enumerate(names):
        cls = classes[name]
        class_hitpoints[c_idx] = (default_hitpoints(cls.displacement_t)
                                  if cls.hitpoints is None else cls.hitpoints)
        class_point_value[c_idx] = (default_point_value(cls.displacement_t)
                                    if cls.point_value is None else cls.point_value)
        class_fire_control[c_idx] = cls.fire_control_quality
        class_torpedo_protection[c_idx] = cls.torpedo_protection
        weapon_mounts = [m for m in cls.weapons if m.group in WEAPON_GROUPS]
        if len(weapon_mounts) > MAX_MOUNTS:
            raise ValueError(f"class {name!r} has {len(weapon_mounts)} weapon mounts (max {MAX_MOUNTS})")
        for m_idx, mount in enumerate(weapon_mounts):
            if len(mount.firing_arc_deg) > MAX_ARC_SECTORS:
                raise ValueError(
                    f"class {name!r} mount {m_idx} has {len(mount.firing_arc_deg)} arcs (max {MAX_ARC_SECTORS})"
                )
            mount_present[c_idx, m_idx] = True
            group_idx = WEAPON_GROUPS.index(mount.group)
            mount_group[c_idx, m_idx] = group_idx
            mount_calibre_in[c_idx, m_idx] = mount.calibre_in
            mount_barrels[c_idx, m_idx] = mount.barrels
            mount_rpm[c_idx, m_idx] = mount.rounds_per_minute
            mount_max_range_m[c_idx, m_idx] = mount.max_range_m
            mount_ammo[c_idx, m_idx] = mount.ammunition
            for a_idx, (start, end) in enumerate(mount.firing_arc_deg):
                mount_arcs[c_idx, m_idx, a_idx] = (start, end)
                mount_arc_present[c_idx, m_idx, a_idx] = True
            if group_idx == GROUP_TORPEDO:
                mount_torp_speed_mps[c_idx, m_idx] = (
                    default_torpedo_speed_mps(mount.calibre_in)
                    if mount.speed_mps is None else mount.speed_mps
                )
                mount_torp_warhead_hp[c_idx, m_idx] = (
                    default_torpedo_warhead_hp(mount.calibre_in)
                    if mount.warhead_damage is None else mount.warhead_damage
                )
                mount_torp_spot_range_m[c_idx, m_idx] = (
                    default_torpedo_spot_range_m(mount.calibre_in)
                    if mount.spot_range_m is None else mount.spot_range_m
                )
                mount_torp_spread_deg[c_idx, m_idx] = (
                    default_torpedo_spread_deg(mount.calibre_in)
                    if mount.spread_deg is None else mount.spread_deg
                )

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
        class_hitpoints=jnp.array(class_hitpoints),
        class_point_value=jnp.array(class_point_value),
        class_fire_control=jnp.array(class_fire_control),
        class_torpedo_protection=jnp.array(class_torpedo_protection),
        mount_present=jnp.array(mount_present),
        mount_group=jnp.array(mount_group),
        mount_calibre_in=jnp.array(mount_calibre_in),
        mount_barrels=jnp.array(mount_barrels),
        mount_rpm=jnp.array(mount_rpm),
        mount_max_range_m=jnp.array(mount_max_range_m),
        mount_torp_speed_mps=jnp.array(mount_torp_speed_mps),
        mount_torp_warhead_hp=jnp.array(mount_torp_warhead_hp),
        mount_torp_spot_range_m=jnp.array(mount_torp_spot_range_m),
        mount_torp_spread_deg=jnp.array(mount_torp_spread_deg),
        mount_ammo=jnp.array(mount_ammo),
        mount_arcs=jnp.array(mount_arcs),
        mount_arc_present=jnp.array(mount_arc_present),
    )


def _pick(key, allowed):
    """Uniform choice among the True entries."""
    return jax.random.categorical(key, jnp.where(allowed, 0.0, -jnp.inf))


def _draw_classes(key, a, s, capacity):
    """Weighted class draw, one ship at a time, keeping every type limit satisfiable."""
    count = a.counts[s]
    group = a.group_of_type[s][a.class_type]          # limit group of each class
    low, high = a.group_min[s], a.group_max[s]

    def step(filled, i):
        in_play = i < count
        deficit = jnp.maximum(low - filled, 0).sum()
        eligible = (a.weights[s] > 0) & (filled[group] < high[group])
        # Once only the unmet minimums are left to place, draw from those groups.
        eligible &= jnp.where(count - i <= deficit, filled[group] < low[group], True)
        logits = jnp.where(eligible, jnp.log(jnp.maximum(a.weights[s], 1e-30)), -jnp.inf)
        choice = jax.random.categorical(jax.random.fold_in(key, i),
                                        jnp.where(in_play, logits, 0.0))
        filled = filled.at[group[choice]].add(in_play.astype(jnp.int32))
        return filled, choice

    _, classes = jax.lax.scan(step, jnp.zeros(_GROUPS, jnp.int32),
                              jnp.arange(capacity, dtype=jnp.int32))
    return classes


def _formation(kind, count, capacity):
    """Ship offsets as (forward, starboard), centred on the formation, and its radius."""
    k = jnp.arange(capacity, dtype=jnp.float32)
    gap = FORMATION_SPACING_M
    row, arm = jnp.ceil(k / 2), jnp.where(k % 2 == 1, 1.0, -1.0)
    diagonal = gap * jnp.sqrt(0.5)
    shapes = jnp.stack([
        jnp.stack([-gap * k, jnp.zeros_like(k)], axis=-1),            # line ahead
        jnp.stack([jnp.zeros_like(k), gap * k], axis=-1),             # line abreast
        jnp.stack([-diagonal * row, arm * diagonal * row], axis=-1),  # wedge
    ])
    mask = (jnp.arange(capacity) < count)[:, None]
    offsets = shapes[kind]
    offsets = offsets - jnp.where(mask, offsets, 0).sum(axis=0) / count
    offsets = jnp.where(mask, offsets, 0)
    return offsets, jnp.linalg.norm(offsets, axis=-1).max()


def _unit(heading_deg):
    """Unit vectors forward and to starboard for a heading."""
    h = jnp.radians(heading_deg)
    return jnp.stack([jnp.sin(h), jnp.cos(h)]), jnp.stack([jnp.cos(h), -jnp.sin(h)])


def draw_battle(key, a, sizes=Sizes()):
    validate_sizes(a, sizes)
    n, n_ships = sizes.ships_per_side, sizes.ships
    (k_class0, k_class1, k_form0, k_form1, k_kind, k_dist, k_bearing,
     k_head0, k_head1, k_night) = jax.random.split(key, 10)

    mirrored = a.mirrored
    classes0 = _draw_classes(k_class0, a, 0, n)
    classes1 = jnp.where(mirrored, classes0, _draw_classes(k_class1, a, 1, n))
    form0 = _pick(k_form0, a.formations)
    form1 = jnp.where(mirrored, form0, _pick(k_form1, a.formations))
    offsets0, radius0 = _formation(form0, a.counts[0], n)
    offsets1, radius1 = _formation(form1, a.counts[1], n)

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
    slot = jnp.arange(n_ships)
    side = (slot // n).astype(jnp.int32)
    within = slot % n
    alive = within < a.counts[side]
    class_id = jnp.where(alive, jnp.concatenate([classes0, classes1]), 0)
    stats = jnp.where(alive[:, None], a.class_stats[class_id], 0)

    # Each fleet starts at two thirds of its slowest ship's speed.
    top = jnp.where(alive, stats[:, STATS.index("speed_ahead_mps")], jnp.inf)
    cruise = top.reshape(2, n).min(axis=1) * 2 / 3

    m_present = jnp.where(alive[:, None], a.mount_present[class_id], False)
    m_ammo = jnp.where(m_present, a.mount_ammo[class_id], 0)
    n_classes = a.mount_present.shape[0]
    class_weapons = jnp.zeros((n_classes, N_WEAPON_GROUPS, 3), jnp.float32)
    for group in range(N_WEAPON_GROUPS):
        in_group = a.mount_present & (a.mount_group == group)
        class_weapons = class_weapons.at[:, group, 0].set(
            jnp.max(jnp.where(in_group, a.mount_max_range_m, 0.0), axis=1))
        class_weapons = class_weapons.at[:, group, 1].set(
            jnp.sum(jnp.where(in_group, a.mount_barrels, 0), axis=1).astype(jnp.float32))
        class_weapons = class_weapons.at[:, group, 2].set(
            jnp.max(jnp.where(in_group, a.mount_calibre_in, 0.0), axis=1))
    return State(
        pos=jnp.where(alive[:, None], pos, 0),
        heading_deg=jnp.where(alive, jnp.repeat(jnp.stack([head0 % 360, head1]), n), 0),
        speed=jnp.where(alive, cruise[side], 0),
        side=side,
        alive=alive,
        withdrawn=jnp.zeros(n_ships, bool),
        health=jnp.where(alive, 1.0, 0.0),
        class_id=class_id,
        type_id=jnp.where(alive, a.class_type[class_id], 0),
        class_stats=stats,
        contacts=empty_history(n_ships),
        night=jax.random.bernoulli(k_night, a.night_share),
        t=jnp.int32(0),
        max_hitpoints=jnp.where(alive, a.class_hitpoints[class_id], 0.0),
        point_value=jnp.where(alive, a.class_point_value[class_id], 0.0),
        fire_control_quality=jnp.where(alive, a.class_fire_control[class_id], 1.0),
        torpedo_protection=jnp.where(alive, a.class_torpedo_protection[class_id], 0.0),
        mount_present=m_present,
        mount_group=jnp.where(m_present, a.mount_group[class_id], -1),
        mount_ammo=m_ammo,
        mount_max_ammo=m_ammo,
        mount_ready_at_s=jnp.zeros((n_ships, MAX_MOUNTS), jnp.float32),
        held_target=jnp.full((n_ships, N_WEAPON_GROUPS), TARGET_HOLD, jnp.int32),
        held_target_s=jnp.zeros((n_ships, N_WEAPON_GROUPS), jnp.float32),
        impacts=empty_impact_queue(sizes.impacts),
        fired_this_step=jnp.zeros(n_ships, bool),
        torpedoes=empty_torpedo_pool(2 * sizes.torpedoes_per_side),
        collision_active=jnp.zeros((n_ships, n_ships), bool),
        dropped_impacts=jnp.int32(0),
        dropped_torpedoes=jnp.int32(0),
        shells_fired=jnp.zeros(2, jnp.int32),
        shell_hits=jnp.zeros(2, jnp.int32),
        damage_credit=jnp.zeros(n_ships, jnp.float32),
        done=jnp.bool_(False),
        class_weapons=jnp.where(alive[:, None, None], class_weapons[class_id], 0.0),
        time_limit_s=a.time_limit_s,
    )
