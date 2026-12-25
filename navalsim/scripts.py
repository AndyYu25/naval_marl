"""Four scripted opponents that act only on the shared per-ship inputs."""

import jax.numpy as jnp

from navalsim.policy_io import ENTITY, OWN, TARGET, TURN_DEG, PolicyAction
from navalsim.schema import MAP_M

_UNITS_M = 20_000.0
_WEAPON_RANGE_M = 40_000.0
_TURN = jnp.asarray(TURN_DEG, jnp.float32)
_FULL = 4
_TWO_THIRDS = 3


def _wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _snap(want):
    """Turn index of the TURN_DEG bin closest to wanted relative turn."""
    diff = _wrap180(want[:, None] - _TURN[None, :])
    return jnp.argmin(jnp.abs(diff), axis=-1).astype(jnp.int32)


def _bearing(fwd, stbd):
    return jnp.degrees(jnp.arctan2(stbd, fwd))


def _centre_vector(inputs):
    own = jnp.asarray(inputs.own, jnp.float32)
    dx = (0.5 - own[:, OWN["to_west"]]) * MAP_M
    dy = (0.5 - own[:, OWN["to_south"]]) * MAP_M
    sin = own[:, OWN["heading_sin"]]
    cos = own[:, OWN["heading_cos"]]
    return dx * sin + dy * cos, dx * cos - dy * sin


def _contact(inputs, focus=False):
    """Return (forward_m, starboard_m, has_enemy) to each ship's chosen contact."""
    n = inputs.entities.shape[1] // 2
    ent = jnp.asarray(inputs.entities[:, n:, :], jnp.float32)
    present = jnp.asarray(inputs.present[:, n:], bool)
    seen = present & (ent[..., ENTITY["seen_now"]] > 0.5)
    fwd = ent[..., ENTITY["forward_m"]] * _UNITS_M
    stbd = ent[..., ENTITY["starboard_m"]] * _UNITS_M
    dist = jnp.hypot(fwd, stbd)

    has_seen = seen.any(axis=-1)
    has_present = present.any(axis=-1)

    if focus:
        own = jnp.asarray(inputs.own, jnp.float32)
        self_x = own[:, OWN["to_west"]] * MAP_M
        self_y = own[:, OWN["to_south"]] * MAP_M
        sin = own[:, OWN["heading_sin"]]
        cos = own[:, OWN["heading_cos"]]
        all_ent = jnp.asarray(inputs.entities, jnp.float32)
        all_fwd = all_ent[..., ENTITY["forward_m"]] * _UNITS_M
        all_stbd = all_ent[..., ENTITY["starboard_m"]] * _UNITS_M
        abs_x = self_x[:, None] + all_fwd * sin[:, None] + all_stbd * cos[:, None]
        abs_y = self_y[:, None] + all_fwd * cos[:, None] - all_stbd * sin[:, None]
        own_present = jnp.asarray(inputs.present[:, :n], bool)
        count = jnp.maximum(own_present.sum(axis=-1, keepdims=True), 1)
        cx = jnp.where(own_present, abs_x[:, :n], 0.0).sum(axis=-1, keepdims=True) / count
        cy = jnp.where(own_present, abs_y[:, :n], 0.0).sum(axis=-1, keepdims=True) / count
        ex = abs_x[:, n:]
        ey = abs_y[:, n:]
        score_seen = jnp.where(seen, jnp.hypot(ex - cx, ey - cy), jnp.inf)
    else:
        score_seen = jnp.where(seen, dist, jnp.inf)

    age = ent[..., ENTITY["age"]]
    score_age = jnp.where(present, age, jnp.inf)
    score = jnp.where(
        has_seen[:, None], score_seen,
        jnp.where(has_present[:, None], score_age, jnp.inf),
    )
    idx = jnp.argmin(score, axis=-1)
    pick = idx[:, None]
    sel_fwd = jnp.take_along_axis(fwd, pick, axis=1)[:, 0]
    sel_stbd = jnp.take_along_axis(stbd, pick, axis=1)[:, 0]
    centre_fwd, centre_stbd = _centre_vector(inputs)
    has_enemy = has_seen | has_present
    return (jnp.where(has_enemy, sel_fwd, centre_fwd),
            jnp.where(has_enemy, sel_stbd, centre_stbd),
            has_enemy)


def _self_range(inputs, name):
    n = inputs.entities.shape[1] // 2
    n_rows = inputs.own.shape[0]
    ship_idx = jnp.arange(n_rows, dtype=jnp.int32)
    self_ent = jnp.asarray(inputs.entities[ship_idx, ship_idx % n], jnp.float32)
    return self_ent[:, ENTITY[name]] * _WEAPON_RANGE_M


def _targets(inputs, choice, groups=None):
    mask = inputs.target_mask[:, :, choice]
    if groups is not None:
        allowed = jnp.asarray(groups, bool)[None, :]
        mask = mask & allowed
    return jnp.where(mask, choice, TARGET["hold"]).astype(jnp.int32)


def _gun_line(inputs, fwd, stbd):
    r = _self_range(inputs, "main_range")
    dist = jnp.hypot(fwd, stbd)
    bearing = _bearing(fwd, stbd)
    away = _wrap180(bearing + 180.0)
    delta_star = _wrap180(90.0 - bearing)
    delta_port = _wrap180(-90.0 - bearing)
    broadside = jnp.where(jnp.abs(delta_star) < jnp.abs(delta_port),
                          delta_star, delta_port)
    want = jnp.where(dist > 0.75 * r, bearing,
                     jnp.where(dist < 0.65 * r, away, broadside))
    turn = _snap(want)
    speed = jnp.where((dist > 0.75 * r) | (dist < 0.65 * r),
                      _FULL, _TWO_THIRDS).astype(jnp.int32)
    return PolicyAction(
        turn=turn,
        speed=speed,
        target=_targets(inputs, TARGET["nearest"], (True, True, False)),
    )


def charge(params, carry, inputs, key):
    fwd, stbd, _ = _contact(inputs)
    turn = _snap(_bearing(fwd, stbd))
    speed = jnp.full((inputs.own.shape[0],), _FULL, jnp.int32)
    return PolicyAction(turn=turn, speed=speed,
                        target=_targets(inputs, TARGET["nearest"])), carry


def gun_line(params, carry, inputs, key):
    fwd, stbd, _ = _contact(inputs)
    return _gun_line(inputs, fwd, stbd), carry


def torpedo_run(params, carry, inputs, key):
    fwd, stbd, _ = _contact(inputs)
    r = _self_range(inputs, "torpedo_range")
    dist = jnp.hypot(fwd, stbd)
    bearing = _bearing(fwd, stbd)
    route_own = jnp.asarray(inputs.own, jnp.float32)
    ammo = route_own[:, OWN["torpedo_ammo"]]
    ready = route_own[:, OWN["torpedo_ready"]]
    reloading = ready > 0.0
    away = _wrap180(bearing + 180.0)
    want = jnp.where(dist > 0.8 * r, bearing,
                     jnp.where(reloading, away, bearing))
    turn = _snap(want)
    speed = jnp.full((inputs.own.shape[0],), _FULL, jnp.int32)
    run = PolicyAction(turn=turn, speed=speed,
                       target=_targets(inputs, TARGET["nearest"]))
    fallback = _gun_line(inputs, fwd, stbd)
    no_ammo = ammo <= 0.0
    action = PolicyAction(
        turn=jnp.where(no_ammo, fallback.turn, run.turn),
        speed=jnp.where(no_ammo, fallback.speed, run.speed),
        target=jnp.where(no_ammo[:, None], fallback.target, run.target),
    )
    return action, carry


def focus_fire(params, carry, inputs, key):
    fwd, stbd, _ = _contact(inputs, focus=True)
    turn = _snap(_bearing(fwd, stbd))
    speed = jnp.full((inputs.own.shape[0],), _FULL, jnp.int32)
    return PolicyAction(turn=turn, speed=speed,
                        target=_targets(inputs, TARGET["weakest"])), carry


SCRIPTS = {
    "charge": charge,
    "gun_line": gun_line,
    "torpedo_run": torpedo_run,
    "focus_fire": focus_fire,
}
