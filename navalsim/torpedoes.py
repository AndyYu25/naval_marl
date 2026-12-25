"""Pure JAX torpedo pool, geometry, launch, and movement primitives."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from navalsim.combat import in_firing_arc
from navalsim.damage import apply_damage, damage_multiplier
from navalsim.reward import credit_damage
from navalsim.schema import MAP_M
from navalsim.settings import GROUP_TORPEDO, TORPEDO_CAPACITY


class TorpedoPool(NamedTuple):
    pos: jax.Array               # [cap, 2] metres
    vel: jax.Array               # [cap, 2] m/s
    remaining_range_m: jax.Array # [cap]
    warhead_hp: jax.Array        # [cap]
    spot_range_m: jax.Array      # [cap]
    shooter: jax.Array           # [cap] int32 ship slot
    side: jax.Array              # [cap] int32 launching side
    cleared_shooter: jax.Array   # [cap] bool, latched on exiting shooter OBB
    torp_id: jax.Array           # [cap] int32 monotonic replay id
    alive: jax.Array             # [cap] bool
    next_id: jax.Array           # scalar int32


def empty_torpedo_pool(capacity: int = TORPEDO_CAPACITY) -> TorpedoPool:
    return TorpedoPool(
        pos=jnp.zeros((capacity, 2), jnp.float32),
        vel=jnp.zeros((capacity, 2), jnp.float32),
        remaining_range_m=jnp.zeros(capacity, jnp.float32),
        warhead_hp=jnp.zeros(capacity, jnp.float32),
        spot_range_m=jnp.zeros(capacity, jnp.float32),
        shooter=jnp.zeros(capacity, jnp.int32),
        side=jnp.zeros(capacity, jnp.int32),
        cleared_shooter=jnp.zeros(capacity, bool),
        torp_id=jnp.zeros(capacity, jnp.int32),
        alive=jnp.zeros(capacity, bool),
        next_id=jnp.int32(0),
    )


def solve_lead_angle(shooter_pos, target_pos, target_vel, torp_speed):
    """Return (heading_deg, has_solution) for the earliest positive intercept."""
    shooter_pos = jnp.asarray(shooter_pos, jnp.float32)
    target_pos = jnp.asarray(target_pos, jnp.float32)
    target_vel = jnp.asarray(target_vel, jnp.float32)
    speed = jnp.asarray(torp_speed, jnp.float32)
    r = target_pos - shooter_pos
    vv = jnp.dot(target_vel, target_vel)
    rv = jnp.dot(r, target_vel)
    rr = jnp.dot(r, r)
    a = vv - speed * speed
    b = 2.0 * rv
    c = rr
    disc = b * b - 4.0 * a * c
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0))
    quad = jnp.abs(a) >= 1e-6
    denom = jnp.where(quad, 2.0 * a, 1.0)
    t_plus = (-b + sqrt_disc) / denom
    t_minus = (-b - sqrt_disc) / denom
    positive = lambda t: (t > 1e-6) & jnp.isfinite(t)
    t_quad = jnp.minimum(jnp.where(positive(t_plus), t_plus, jnp.inf),
                         jnp.where(positive(t_minus), t_minus, jnp.inf))
    quad_has = quad & (disc >= 0.0) & jnp.isfinite(t_quad) & (t_quad > 0.0)

    linear = ~quad
    b_guard = jnp.where(jnp.abs(b) > 1e-6, b, 1.0)
    t_lin = -c / b_guard
    lin_has = linear & (jnp.abs(b) > 1e-6) & (t_lin > 1e-6)
    t = jnp.where(quad_has, t_quad, jnp.where(lin_has, t_lin, 0.0))
    has_solution = quad_has | lin_has
    intercept = r + target_vel * t
    direct = jnp.degrees(jnp.arctan2(r[0], r[1])) % 360.0
    lead = jnp.degrees(jnp.arctan2(intercept[0], intercept[1])) % 360.0
    heading = jnp.where(has_solution, lead, direct)
    return heading, has_solution


def spread_headings_deg(center_deg, count, spread_deg, max_count):
    """Evenly spaced headings across [center - spread/2, center + spread/2]."""
    k = jnp.arange(max_count, dtype=jnp.float32)
    center = jnp.asarray(center_deg, jnp.float32)
    count = jnp.asarray(count, jnp.float32)
    spread = jnp.asarray(spread_deg, jnp.float32)
    offset = _spread_offset(k, count, spread)
    return (center + offset) % 360.0


def _slab(o, d, half):
    """Slab interval per axis, handling parallel/zero-length segments branchlessly."""
    parallel = jnp.abs(d) < 1e-9
    inside = jnp.abs(o) <= half
    safe_d = jnp.where(parallel, 1.0, d)
    t_lo = (-half - o) / safe_d
    t_hi = (half - o) / safe_d
    nonparallel_enter = jnp.minimum(t_lo, t_hi)
    nonparallel_exit = jnp.maximum(t_lo, t_hi)
    enter = jnp.where(parallel, jnp.where(inside, 0.0, 1.0), nonparallel_enter)
    exit_ = jnp.where(parallel, jnp.where(inside, 1.0, 0.0), nonparallel_exit)
    return enter, exit_


def segment_obb_hit_u(p0, p1, box_center, box_heading_deg, length_m, beam_m):
    """Exact 2D slab test of segment [p0, p1] against an oriented box."""
    p0 = jnp.asarray(p0, jnp.float32)
    p1 = jnp.asarray(p1, jnp.float32)
    center = jnp.asarray(box_center, jnp.float32)
    h = jnp.radians(jnp.asarray(box_heading_deg, jnp.float32))
    forward = jnp.array([jnp.sin(h), jnp.cos(h)], jnp.float32)
    starboard = jnp.array([jnp.cos(h), -jnp.sin(h)], jnp.float32)
    rel0 = p0 - center
    rel1 = p1 - center
    o = jnp.array([jnp.dot(rel0, forward), jnp.dot(rel0, starboard)], jnp.float32)
    q = jnp.array([jnp.dot(rel1, forward), jnp.dot(rel1, starboard)], jnp.float32)
    d = q - o
    half = jnp.array([jnp.asarray(length_m, jnp.float32) * 0.5,
                      jnp.asarray(beam_m, jnp.float32) * 0.5], jnp.float32)
    t_enter_axis, t_exit_axis = _slab(o, d, half)
    enter = jnp.maximum(jnp.max(t_enter_axis), 0.0)
    exit_ = jnp.minimum(jnp.min(t_exit_axis), 1.0)
    hit = enter <= exit_
    u = jnp.where(hit, enter, jnp.inf).astype(jnp.float32)
    return hit, u


def _spread_offset(k, count, spread):
    """One spread offset; vectorized by spread_headings_deg, scalar in launch."""
    return jnp.where((count > 1) & (k < count),
                     -0.5 * spread + k * spread / jnp.maximum(count - 1.0, 1.0),
                     0.0)


def insert_torpedo_in_side(pool, side, pos, vel, remaining_range_m, warhead_hp,
                           spot_range_m, shooter):
    """Insert into the first free slot of this side's partition, or skip."""
    capacity = pool.alive.shape[0]
    per_side = capacity // 2
    side_idx = jnp.asarray(side, jnp.int32)
    lo = side_idx * per_side
    slots = jnp.arange(capacity)
    in_partition = (slots >= lo) & (slots < lo + per_side)
    free = (~pool.alive) & in_partition
    inserted = free.any()
    slot = jnp.argmax(free)

    def put(arr, value):
        old = arr[slot]
        value = jnp.asarray(value, dtype=arr.dtype)
        return arr.at[slot].set(jnp.where(inserted, value, old))

    new_pool = pool._replace(
        pos=put(pool.pos, jnp.asarray(pos, jnp.float32)),
        vel=put(pool.vel, jnp.asarray(vel, jnp.float32)),
        remaining_range_m=put(pool.remaining_range_m, remaining_range_m),
        warhead_hp=put(pool.warhead_hp, warhead_hp),
        spot_range_m=put(pool.spot_range_m, spot_range_m),
        shooter=put(pool.shooter, shooter),
        side=put(pool.side, side_idx),
        cleared_shooter=put(pool.cleared_shooter, False),
        torp_id=put(pool.torp_id, pool.next_id),
        alive=put(pool.alive, True),
        next_id=jnp.where(inserted, pool.next_id + 1, pool.next_id),
    )
    return new_pool, inserted


def compute_torpedo_visibility(pool, pos, alive, withdrawn, side):
    """[observer side, torpedo] visibility: own always, enemy only when spotted."""
    pos = jnp.asarray(pos, jnp.float32)
    alive = jnp.asarray(alive, bool)
    withdrawn = jnp.asarray(withdrawn, bool)
    side = jnp.asarray(side, jnp.int32)
    active_ships = alive & ~withdrawn
    dist = jnp.linalg.norm(pos[:, None, :] - pool.pos[None, :, :], axis=-1)
    close = dist <= pool.spot_range_m[None, :]
    rows = []
    for s in (0, 1):
        own_ship = active_ships & (side == s)
        spotted = (own_ship[:, None] & close).any(axis=0)
        rows.append(pool.alive & ((pool.side == s) | spotted))
    return jnp.stack(rows, axis=0)


def advance_torpedoes(state, dt):
    """Move live torpedoes, resolve swept hits, and latch shooter clearance."""
    from navalsim.state import STAT, active

    pool = state.torpedoes
    on = active(state)
    p0 = pool.pos
    p1 = p0 + pool.vel * dt
    step_dist = jnp.linalg.norm(pool.vel, axis=-1) * dt
    n_ships = state.pos.shape[0]
    shooters = jnp.clip(pool.shooter, 0, n_ships - 1)

    h_ship = jnp.radians(state.heading_deg)
    fwd = jnp.stack([jnp.sin(h_ship), jnp.cos(h_ship)], axis=-1)
    stbd = jnp.stack([jnp.cos(h_ship), -jnp.sin(h_ship)], axis=-1)
    lengths = state.class_stats[:, STAT["length_m"]]
    beams = state.class_stats[:, STAT["beam_m"]]

    # Ships have already moved this substep in NavalEnv, so test the torpedo
    # against each ship's OBB in that ship's frame: relative start uses the
    # ship's previous position and relative end its current position. This is
    # exact for constant ship velocity/orientation and avoids a moving shooter
    # appearing to overtake its own just-cleared torpedo.
    ship_vel = state.speed[:, None] * jnp.stack([jnp.sin(h_ship), jnp.cos(h_ship)], axis=-1)
    ship_prev = state.pos - ship_vel * dt
    rel0 = p0[:, None, :] - ship_prev[None, :, :]
    rel1 = p1[:, None, :] - state.pos[None, :, :]
    local0_f = jnp.sum(rel0 * fwd[None, :, :], axis=-1)
    local0_s = jnp.sum(rel0 * stbd[None, :, :], axis=-1)
    local1_f = jnp.sum(rel1 * fwd[None, :, :], axis=-1)
    local1_s = jnp.sum(rel1 * stbd[None, :, :], axis=-1)
    half_f = 0.5 * lengths[None, :]
    half_s = 0.5 * beams[None, :]
    enter_f, exit_f = _slab(local0_f, local1_f - local0_f, half_f)
    enter_s, exit_s = _slab(local0_s, local1_s - local0_s, half_s)
    enter = jnp.maximum(jnp.maximum(enter_f, enter_s), 0.0)
    exit_ = jnp.minimum(jnp.minimum(exit_f, exit_s), 1.0)
    hit = enter <= exit_
    u = jnp.where(hit, enter, jnp.inf)

    self_mask = ((shooters[:, None] == jnp.arange(n_ships)[None, :])
                 & (~pool.cleared_shooter[:, None]))
    candidates = on[None, :] & ~self_mask
    valid_hits = pool.alive[:, None] & candidates & hit
    u = jnp.where(valid_hits, u, jnp.inf)
    min_u = jnp.min(u, axis=1)
    tgt = jnp.argmin(u, axis=1)
    torp_hit = pool.alive & jnp.isfinite(min_u)
    safe_tgt = jnp.clip(tgt, 0, n_ships - 1)
    damage_each = jnp.where(
        torp_hit, pool.warhead_hp * (1.0 - state.torpedo_protection[safe_tgt]), 0.0)
    damage = jnp.zeros_like(state.health).at[safe_tgt].add(damage_each)
    health = apply_damage(state.health, damage, jnp.maximum(state.max_hitpoints, 1.0))
    alive_ships = state.alive & (health > 0.0)
    hits_count = jnp.sum(torp_hit).astype(jnp.int32)

    new_remaining = pool.remaining_range_m - step_dist
    inside_map = ((p1 >= 0.0) & (p1 <= MAP_M)).all(axis=-1)
    survive = pool.alive & (~torp_hit) & (new_remaining > 0.0) & inside_map

    shooter_rel = p1 - state.pos[shooters]
    shooter_local_f = jnp.sum(shooter_rel * fwd[shooters], axis=-1)
    shooter_local_s = jnp.sum(shooter_rel * stbd[shooters], axis=-1)
    shooter_obb_hit = (
        (jnp.abs(shooter_local_f) <= 0.5 * lengths[shooters])
        & (jnp.abs(shooter_local_s) <= 0.5 * beams[shooters])
    )
    cleared = pool.cleared_shooter | (~on[shooters]) | (~shooter_obb_hit)
    credit = credit_damage(
        jnp.where(torp_hit, pool.shooter, -1), safe_tgt, damage_each,
        state.side, state.health, health, state.point_value,
    )
    new_pool = pool._replace(
        pos=jnp.where(survive[:, None], p1, pool.pos),
        remaining_range_m=jnp.where(survive, new_remaining, pool.remaining_range_m),
        cleared_shooter=jnp.where(survive, cleared, pool.cleared_shooter),
        alive=survive,
    )
    return state._replace(torpedoes=new_pool, health=health, alive=alive_ships,
                          damage_credit=state.damage_credit + credit), hits_count


def launch_torpedo_salvos(state, arrays, resolved_torp_targets, now_s):
    """Launch eligible torpedo mounts as lead-angle spreads into the side partition."""
    from navalsim.state import active

    on = active(state)
    n_ships, n_mounts = state.mount_group.shape
    now = jnp.asarray(now_s, jnp.float32)
    rows = jnp.arange(n_ships)
    delta = state.pos[None, :, :] - state.pos[:, None, :]
    dist_m = jnp.linalg.norm(delta, axis=-1)
    bearing_deg = jnp.degrees(jnp.arctan2(delta[..., 0], delta[..., 1])) % 360.0
    tgt = jnp.asarray(resolved_torp_targets, jnp.int32)
    tgt_ok = tgt >= 0
    tgt_idx = jnp.clip(tgt, 0, n_ships - 1)
    d = dist_m[rows, tgt_idx][:, None]
    b = bearing_deg[rows, tgt_idx][:, None]
    rel = jnp.broadcast_to(
        (b - state.heading_deg[:, None] + 180.0) % 360.0 - 180.0,
        (n_ships, n_mounts),
    )

    cids = state.class_id
    arcs = arrays.mount_arcs[cids]
    arc_on = arrays.mount_arc_present[cids]
    in_arc = in_firing_arc(rel, arcs, arc_on)
    max_range = arrays.mount_max_range_m[cids]
    rpm = arrays.mount_rpm[cids]
    barrels = arrays.mount_barrels[cids]
    rate_mult = damage_multiplier(state.health)[:, None]
    reload_s = 60.0 / jnp.maximum(rpm * jnp.maximum(rate_mult, 1e-6), 1e-6)
    is_torp = on[:, None] & state.mount_present & (state.mount_group == GROUP_TORPEDO)
    eligible = (is_torp & tgt_ok[:, None] & (d <= max_range) & in_arc
                & (now >= state.mount_ready_at_s)
                & (state.mount_ammo > 0))
    counts = jnp.where(eligible, jnp.minimum(barrels, state.mount_ammo), 0)

    torp_speed = arrays.mount_torp_speed_mps[cids]
    warhead = arrays.mount_torp_warhead_hp[cids]
    spot = arrays.mount_torp_spot_range_m[cids]
    spread = arrays.mount_torp_spread_deg[cids]
    target_pos = state.pos[tgt_idx]
    h_tgt = jnp.radians(state.heading_deg[tgt_idx])
    target_vel = state.speed[tgt_idx][:, None] * jnp.stack(
        [jnp.sin(h_tgt), jnp.cos(h_tgt)], axis=-1)

    def launch_one_mount(i, m, pool_in):
        lead, _ = solve_lead_angle(
            state.pos[i], target_pos[i], target_vel[i], torp_speed[i, m])
        count = counts[i, m]
        spread_i = spread[i, m]
        max_range_i = max_range[i, m]
        warhead_i = warhead[i, m]
        spot_i = spot[i, m]
        side_i = state.side[i]
        pos_i = state.pos[i]

        def body(k, carry):
            pool_k, inserted_k = carry
            heading = (lead + _spread_offset(k, count, spread_i)) % 360.0
            h = jnp.radians(heading)
            vel = torp_speed[i, m] * jnp.array([jnp.sin(h), jnp.cos(h)], jnp.float32)
            pool_new, inserted = insert_torpedo_in_side(
                pool_k, side_i, pos_i, vel, max_range_i, warhead_i, spot_i, i)
            return pool_new, inserted_k + inserted.astype(jnp.int32)

        return jax.lax.fori_loop(0, count, body, (pool_in, jnp.int32(0)))

    def ship_step(carry, i):
        def launch_ship(c):
            def mount_step(carry_m, m):
                pool_m, ammo_m, ready_m, total_m = carry_m

                def do_launch(cc):
                    pool_n, inserted = launch_one_mount(i, m, cc[0])
                    n = inserted.astype(jnp.int32)
                    ammo_n = ammo_m.at[i, m].set(ammo_m[i, m] - n)
                    ready_n = jnp.where(
                        n > 0,
                        ready_m.at[i, m].set(now + reload_s[i, m]),
                        ready_m,
                    )
                    return pool_n, ammo_n, ready_n, total_m + n

                return jax.lax.cond(eligible[i, m], do_launch,
                                    lambda cc: cc, carry_m), None

            out, _ = jax.lax.scan(mount_step, c, jnp.arange(n_mounts))
            return out

        out = jax.lax.cond(eligible[i].any(), launch_ship, lambda c: c, carry)
        return out, None

    (pool_out, ammo_out, ready_out, launched), _ = jax.lax.scan(
        ship_step,
        (state.torpedoes, state.mount_ammo, state.mount_ready_at_s, jnp.int32(0)),
        jnp.arange(n_ships),
    )
    attempted = jnp.sum(counts).astype(jnp.int32)
    new_state = state._replace(
        mount_ammo=ammo_out, mount_ready_at_s=ready_out, torpedoes=pool_out,
        dropped_torpedoes=state.dropped_torpedoes + (attempted - launched))
    return new_state, launched
