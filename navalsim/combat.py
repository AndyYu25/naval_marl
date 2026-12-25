"""Pure gun-fire primitives. The tunable constants here are starting settings."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.damage import apply_damage, damage_multiplier, hit_damage, penetrates
from navalsim.reward import credit_damage
from navalsim.settings import (
    DAMAGE_PER_CUBIC_IN,
    HIT_CURVE_BASE,
    HIT_CURVE_RANGE_FRACTION,
    MAX_ARC_SECTORS,
    MAX_MOUNTS,
    N_GUN_GROUPS,
    SHELL_SPEED_MPS,
    TARGET_MOST_DAMAGED,
    TARGET_MOST_EXPENSIVE,
    TARGET_NEAREST,
    TARGET_WEAKEST,
    penetration_curve_in,
)


class WeaponMount(NamedTuple):
    group: str
    calibre_in: float
    barrels: int
    rounds_per_minute: float
    max_range_m: float
    firing_arc_deg: tuple[tuple[float, float], ...]
    ammunition: int


class MountState(NamedTuple):
    ammunition: jax.Array
    ready_at_s: jax.Array


class FireResult(NamedTuple):
    state: MountState
    fired: jax.Array


class ImpactQueue(NamedTuple):
    target: jax.Array
    damage_hp: jax.Array
    arrival_time_s: jax.Array
    pending: jax.Array
    shooter: jax.Array       # [cap] int32 ship slot; -1 unknown


def fire_mount(mount, state, now_s, distance_m, target_bearing_deg, ship_heading_deg,
               sees_target, shooter_side, target_side, target_active):
    """Fire one salvo when sight, side, range, arc, reload, and ammunition allow it."""
    relative = (target_bearing_deg - ship_heading_deg + 180) % 360 - 180
    in_arc = jnp.zeros_like(relative, dtype=bool)
    for start, end in mount.firing_arc_deg:
        sector = ((relative >= start) & (relative <= end) if start <= end
                  else ((relative >= start) | (relative <= end)))
        in_arc = in_arc | sector
    eligible = (jnp.asarray(sees_target) & (shooter_side != target_side) & target_active
                & (distance_m <= mount.max_range_m) & in_arc
                & (now_s >= state.ready_at_s)
                & (state.ammunition > 0))
    new_state = MountState(
        ammunition=jnp.where(eligible, state.ammunition - 1, state.ammunition),
        ready_at_s=jnp.where(eligible,
                             now_s + 60.0 / mount.rounds_per_minute,
                             state.ready_at_s),
    )
    return FireResult(new_state, eligible)


def hit_probability(range_m, max_range_m, *, night=False, fire_control_quality=1.0,
                    target_length_m=100.0, target_beam_m=12.0, target_aspect_deg=90.0,
                    target_speed_mps=0.0, shooter_turning=False, shooter_health=1.0,
                    held_target_s=0.0, training_multiplier=3.0):
    """Starting monotonic hit model; all modifiers are explicit for calibration."""
    range_fraction = jnp.clip(jnp.asarray(range_m) / jnp.maximum(max_range_m, 1e-6), 0.0, 1.0)
    base = jnp.interp(range_fraction, jnp.asarray(HIT_CURVE_RANGE_FRACTION, jnp.float32),
                      jnp.asarray(HIT_CURVE_BASE, jnp.float32))
    size = jnp.clip((target_length_m + target_beam_m) / 112.0, 0.5, 1.5)
    aspect = 0.75 + 0.25 * jnp.abs(jnp.sin(jnp.radians(target_aspect_deg)))
    motion = 1.0 / (1.0 + jnp.maximum(target_speed_mps, 0.0) / 50.0)
    turning = jnp.where(shooter_turning, 0.8, 1.0)
    tier = jnp.where(shooter_health > 0.75, 1.0,
                     jnp.where(shooter_health > 0.5, 0.9,
                               jnp.where(shooter_health > 0.25, 0.7, 0.45)))
    tracking = jnp.minimum(1.5, 1.0 + jnp.maximum(held_target_s, 0.0) / 300.0)
    darkness = jnp.where(night, 0.5, 1.0)
    base = base * size * aspect * motion * turning
    base *= jnp.maximum(fire_control_quality, 0.0) * tier * tracking * darkness
    return jnp.clip(base * training_multiplier, 0.0, 1.0)


def salvo_hits(key, probability):
    """Draw a reproducible Bernoulli hit result from a caller-owned JAX key."""
    return jax.random.bernoulli(key, jnp.clip(probability, 0.0, 1.0))


def binomial_hits(key, barrels, probability):
    """Draw how many of a mount's barrels hit, Binomial(barrels, probability)."""
    return jax.random.binomial(key, barrels, jnp.clip(probability, 0.0, 1.0))


def shell_flight_time_s(range_m, shell_speed_mps=800.0):
    """Return flight time using the selected constant average shell velocity."""
    return jnp.maximum(range_m, 0.0) / shell_speed_mps


def deck_hit_probability(range_m, max_range_m, *, close_share=0.1, far_share=0.7):
    """Linearly raise deck-hit share from close to maximum gun range."""
    fraction = jnp.clip(jnp.asarray(range_m) / max_range_m, 0.0, 1.0)
    return close_share + fraction * (far_share - close_share)


def penetration_at(range_m, range_points_m, penetration_inches):
    """Linearly interpolate a supplied historical penetration row and clamp its ends."""
    return jnp.interp(range_m, jnp.asarray(range_points_m), jnp.asarray(penetration_inches))


def select_target_shortcut(mode, seen, active, sides, health, point_value, distance_m, shooter_side):
    """Select a valid enemy deterministically; return -1 if no legal target exists."""
    legal = jnp.asarray(seen) & jnp.asarray(active) & (jnp.asarray(sides) != shooter_side)
    if mode == "nearest":
        score = jnp.asarray(distance_m)
    elif mode in ("weakest", "most_damaged"):
        score = jnp.asarray(health)
    elif mode == "most_expensive":
        score = -jnp.asarray(point_value)
    else:
        raise ValueError(f"unknown target shortcut {mode!r}")
    selected = jnp.argmin(jnp.where(legal, score, jnp.inf))
    return jnp.where(legal.any(), selected, -1)


def empty_impact_queue(capacity):
    return ImpactQueue(jnp.zeros(capacity, jnp.int32), jnp.zeros(capacity),
                       jnp.zeros(capacity), jnp.zeros(capacity, bool),
                       jnp.full(capacity, -1, jnp.int32))


def schedule_impact(queue, target, damage_hp, arrival_time_s, shooter=-1):
    """Store one pending hit in the first free slot; a full queue leaves state intact."""
    free = ~queue.pending
    slot = jnp.argmax(free)
    available = free.any()
    return ImpactQueue(
        queue.target.at[slot].set(jnp.where(available, target, queue.target[slot])),
        queue.damage_hp.at[slot].set(jnp.where(available, damage_hp, queue.damage_hp[slot])),
        queue.arrival_time_s.at[slot].set(
            jnp.where(available, arrival_time_s, queue.arrival_time_s[slot])),
        queue.pending.at[slot].set(available | queue.pending[slot]),
        queue.shooter.at[slot].set(jnp.where(available, shooter, queue.shooter[slot])),
    )


def resolve_impacts(queue, now_s, health, max_hitpoints):
    """Apply all due impacts together and clear only those queue entries."""
    due = queue.pending & (queue.arrival_time_s <= now_s)
    targets = jnp.clip(queue.target, 0, health.shape[0] - 1)
    damage = jnp.zeros_like(health).at[targets].add(jnp.where(due, queue.damage_hp, 0.0))
    updated = apply_damage(health, damage, max_hitpoints)
    return queue._replace(pending=queue.pending & ~due), updated


def resolve_group_targets(weapon_target, sees, on, side, health, point_value, dist_m):
    """Resolve per-(ship, group) action codes to valid visible enemy slots or -1."""
    n_ships = on.shape[0]

    def one_ship(i):
        nearest = select_target_shortcut(
            "nearest", sees[i], on, side, health, point_value, dist_m[i], side[i]
        )
        weakest = select_target_shortcut(
            "weakest", sees[i], on, side, health, point_value, dist_m[i], side[i]
        )
        expensive = select_target_shortcut(
            "most_expensive", sees[i], on, side, health, point_value, dist_m[i], side[i]
        )
        raw = weapon_target[i]
        is_slot = (raw >= 0) & (raw < n_ships)
        picked = jnp.where(
            is_slot, raw,
            jnp.where(raw == TARGET_NEAREST, nearest,
                      jnp.where((raw == TARGET_WEAKEST) | (raw == TARGET_MOST_DAMAGED), weakest,
                                jnp.where(raw == TARGET_MOST_EXPENSIVE, expensive, -1))),
        )
        idx = jnp.clip(picked, 0, n_ships - 1)
        legal = (on[i] & (picked >= 0) & (picked < n_ships)
                 & sees[i, idx] & (side[i] != side[idx]) & on[idx])
        return jnp.where(legal, picked, -1)

    return jax.vmap(one_ship)(jnp.arange(n_ships))


def enqueue_hits(queue, hit, target, damage_hp, arrival_s, shooter):
    """Enqueue all True entries of hit[ships, mounts] in ship-then-mount order.

    The k-th hit takes the k-th free slot; hits beyond the remaining capacity are
    counted in the returned dropped total. Returns (queue, dropped).
    """
    h = jnp.asarray(hit, bool)
    shape = h.shape
    flat = lambda x: jnp.broadcast_to(jnp.asarray(x), shape).reshape(-1)

    hits = flat(h)
    targets = flat(target).astype(jnp.int32)
    damages = flat(damage_hp).astype(jnp.float32)
    arrivals = flat(arrival_s).astype(jnp.float32)
    shooters = flat(shooter).astype(jnp.int32)

    rank = jnp.cumsum(hits, dtype=jnp.int32) - 1
    capacity = queue.pending.shape[0]
    free_slots = jnp.argsort(queue.pending, stable=True)
    free_count = (~queue.pending).sum()
    ok = hits & (rank < free_count)
    slot = jnp.where(ok, free_slots[jnp.clip(rank, 0, capacity - 1)], capacity)
    put = lambda arr, values: arr.at[slot].set(values, mode="drop")
    updated = queue._replace(
        target=put(queue.target, targets),
        damage_hp=put(queue.damage_hp, damages),
        arrival_time_s=put(queue.arrival_time_s, arrivals),
        pending=put(queue.pending, jnp.ones_like(hits)),
        shooter=put(queue.shooter, shooters),
    )
    dropped = hits.sum() - ok.sum()
    return updated, dropped.astype(jnp.int32)


def resolve_due_impacts(state, now_s):
    """Apply all queued shell impacts due at or before now_s and sink zero-HP ships.

    Hits in flight toward a ship that has withdrawn do no damage. Every due entry
    still leaves the queue so it cannot fire later.
    """
    n_ships = state.health.shape[0]
    safe_max_hp = jnp.maximum(state.max_hitpoints, 1.0)
    queue = state.impacts
    due = queue.pending & (queue.arrival_time_s <= now_s)
    targets = jnp.clip(queue.target, 0, n_ships - 1)
    void = due & state.withdrawn[targets]
    safe_queue = queue._replace(damage_hp=jnp.where(void, 0.0, queue.damage_hp))
    queue, health = resolve_impacts(safe_queue, now_s, state.health, safe_max_hp)
    credit = credit_damage(
        safe_queue.shooter, safe_queue.target,
        jnp.where(due, safe_queue.damage_hp, 0.0),
        state.side, state.health, health, state.point_value,
    )
    alive = state.alive & (health > 0.0)
    return state._replace(impacts=queue, health=health, alive=alive,
                          damage_credit=state.damage_credit + credit)


def in_firing_arc(rel_deg, arcs, arc_present):
    """[ships, mounts] bool: is the relative bearing inside any present sector?"""
    start, end = arcs[..., 0], arcs[..., 1]
    rel = jnp.asarray(rel_deg)[..., None]
    sector = jnp.where(start <= end, (rel >= start) & (rel <= end),
                       (rel >= start) | (rel <= end))
    return (arc_present & sector).any(axis=-1)


def mount_random_keys(key, state, n_mounts):
    """Draw keys keyed by (side, index within side, mount), independent of array size."""
    n_ships = state.pos.shape[0]
    per_side = max(n_ships // 2, 1)
    slots = jnp.arange(n_ships)
    side = state.side.astype(jnp.int32)
    within = slots - side * per_side

    def ship_keys(s, i):
        return jax.vmap(
            lambda mount: jax.random.fold_in(
                jax.random.fold_in(jax.random.fold_in(key, s), i), mount
            )
        )(jnp.arange(n_mounts))

    return jax.vmap(ship_keys)(side, within)


def fire_substep(key, state, arrays, weapon_target, shooter_turning, sees, now_s, dt,
                 training_multiplier):
    """Resolve targeting, mount eligibility, salvo rolls, armor checks, and queued hits."""
    from navalsim.state import STAT, active

    n_ships = state.pos.shape[0]
    n_mounts = state.mount_group.shape[1]
    on = active(state)
    delta = state.pos[None, :, :] - state.pos[:, None, :]
    dist_m = jnp.linalg.norm(delta, axis=-1)
    bearing_deg = jnp.degrees(jnp.arctan2(delta[..., 0], delta[..., 1])) % 360.0

    resolved = resolve_group_targets(
        weapon_target, sees, on, state.side, state.health, state.point_value, dist_m
    )
    same_target = (resolved == state.held_target) & (resolved >= 0)
    held_target_s = jnp.where(same_target, state.held_target_s + dt, 0.0)

    cids = state.class_id
    is_gun = (state.mount_present & (state.mount_group >= 0)
              & (state.mount_group < N_GUN_GROUPS))
    grp = jnp.clip(state.mount_group, 0, N_GUN_GROUPS - 1)
    ship_idx = jnp.arange(n_ships)[:, None]
    tgt = resolved[ship_idx, grp]
    tgt_ok = tgt >= 0
    tgt_idx = jnp.clip(tgt, 0, n_ships - 1)

    d = dist_m[ship_idx, tgt_idx]
    b = bearing_deg[ship_idx, tgt_idx]
    rel = (b - state.heading_deg[:, None] + 180.0) % 360.0 - 180.0

    arcs = arrays.mount_arcs[cids]                  # [ships, mounts, sectors, 2]
    arc_on = arrays.mount_arc_present[cids]         # [ships, mounts, sectors]
    in_arc = in_firing_arc(rel, arcs, arc_on)

    max_range = arrays.mount_max_range_m[cids]
    rpm = arrays.mount_rpm[cids]
    calibre = arrays.mount_calibre_in[cids]
    rate_mult = damage_multiplier(state.health)[:, None]
    reload_s = 60.0 / jnp.maximum(rpm * jnp.maximum(rate_mult, 1e-6), 1e-6)

    eligible = (on[:, None] & is_gun & tgt_ok
                & (d <= max_range) & in_arc
                & (now_s >= state.mount_ready_at_s)
                & (state.mount_ammo > 0))

    new_ammo = jnp.where(eligible, state.mount_ammo - 1, state.mount_ammo)
    new_ready = jnp.where(eligible, now_s + reload_s, state.mount_ready_at_s)

    target_aspect = b + 180.0 - state.heading_deg[tgt_idx]
    p_hit = hit_probability(
        d, jnp.maximum(max_range, 1.0),
        night=state.night,
        fire_control_quality=state.fire_control_quality[:, None],
        target_length_m=state.class_stats[tgt_idx, STAT["length_m"]],
        target_beam_m=state.class_stats[tgt_idx, STAT["beam_m"]],
        target_aspect_deg=target_aspect,
        target_speed_mps=jnp.abs(state.speed[tgt_idx]),
        shooter_turning=shooter_turning[:, None],
        shooter_health=state.health[:, None],
        held_target_s=held_target_s[ship_idx, grp],
        training_multiplier=training_multiplier,
    )

    k_hit, k_deck = jax.random.split(key, 2)
    hit_keys = mount_random_keys(k_hit, state, n_mounts)
    deck_keys = mount_random_keys(k_deck, state, n_mounts)
    barrels = arrays.mount_barrels[cids].astype(jnp.int32)
    hits = jnp.where(
        eligible,
        jax.vmap(jax.vmap(binomial_hits))(hit_keys, barrels, jnp.clip(p_hit, 0.0, 1.0)),
        0,
    ).astype(jnp.int32)

    p_deck = deck_hit_probability(d, jnp.maximum(max_range, 1.0))
    deck_hits = jnp.where(
        eligible & (hits > 0),
        jax.vmap(jax.vmap(binomial_hits))(deck_keys, hits, jnp.clip(p_deck, 0.0, 1.0)),
        0,
    ).astype(jnp.int32)
    pen_in = penetration_curve_in(calibre, d, max_range)
    deck_pen = penetrates(pen_in, state.class_stats[tgt_idx, STAT["deck_in"]],
                          state.class_stats[tgt_idx, STAT["deck_quality"]])
    belt_pen = penetrates(pen_in, state.class_stats[tgt_idx, STAT["belt_in"]],
                          state.class_stats[tgt_idx, STAT["belt_quality"]])
    deck_damage = hit_damage(calibre, deck_pen, damage_per_cubic_in=DAMAGE_PER_CUBIC_IN)
    belt_damage = hit_damage(calibre, belt_pen, damage_per_cubic_in=DAMAGE_PER_CUBIC_IN)
    dmg_hp = deck_hits * deck_damage + (hits - deck_hits) * belt_damage
    arrival_s = now_s + shell_flight_time_s(d, shell_speed_mps=SHELL_SPEED_MPS)

    shooter = jnp.broadcast_to(jnp.arange(n_ships, dtype=jnp.int32)[:, None], hits.shape)
    new_queue, dropped = enqueue_hits(
        state.impacts, hits > 0, tgt_idx, dmg_hp, arrival_s, shooter)
    fired = eligible.any(axis=-1)
    side = state.side.astype(jnp.int32)
    fired_shells = jnp.where(eligible, barrels, 0).sum(axis=1)
    hit_shells = jnp.where(eligible, hits, 0).sum(axis=1)
    add_fired = jnp.zeros(2, jnp.int32).at[side].add(fired_shells)
    add_hits = jnp.zeros(2, jnp.int32).at[side].add(hit_shells)
    return state._replace(
        mount_ammo=new_ammo,
        mount_ready_at_s=new_ready,
        held_target=resolved,
        held_target_s=held_target_s,
        impacts=new_queue,
        dropped_impacts=state.dropped_impacts + dropped,
        shells_fired=state.shells_fired + add_fired,
        shell_hits=state.shell_hits + add_hits,
        fired_this_step=state.fired_this_step | fired,
    )
