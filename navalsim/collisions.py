"""Hull collisions: SAT OBB overlap matrix and rising-edge symmetric damage."""

import jax.numpy as jnp

from navalsim.damage import apply_damage
from navalsim.settings import COLLISION_DAMAGE_SCALE
from navalsim.state import STAT, active


def _extent_against(axis, fwd, stbd, length, beam):
    """Projected half-extent of each ship's OBB onto axis [ships, ships, 2].

    `fwd`/`stbd`/`length`/`beam` are indexed along the second axis of `axis`.
    """
    dot_f = jnp.sum(axis * fwd[None, :, :], axis=-1)
    dot_s = jnp.sum(axis * stbd[None, :, :], axis=-1)
    return 0.5 * (jnp.abs(dot_f) * length[None, :] + jnp.abs(dot_s) * beam[None, :])


def obb_overlap_matrix(pos, heading_deg, length_m, beam_m, on):
    """Symmetric [ships, ships] bool OBB overlap matrix (2D SAT + circle prefilter)."""
    pos = jnp.asarray(pos, jnp.float32)
    heading_deg = jnp.asarray(heading_deg, jnp.float32)
    length = jnp.asarray(length_m, jnp.float32)
    beam = jnp.asarray(beam_m, jnp.float32)
    on = jnp.asarray(on, bool)
    n = pos.shape[0]

    h = jnp.radians(heading_deg)
    fwd = jnp.stack([jnp.sin(h), jnp.cos(h)], axis=-1)       # [n, 2]
    stbd = jnp.stack([jnp.cos(h), -jnp.sin(h)], axis=-1)     # [n, 2]
    delta = pos[None, :, :] - pos[:, None, :]                # [i, j] = pos_j - pos_i
    dist = jnp.linalg.norm(delta, axis=-1)

    def separates(axis):
        center_proj = jnp.abs(jnp.sum(delta * axis, axis=-1))
        ext_i = 0.5 * (jnp.abs(jnp.sum(axis * fwd[:, None, :], axis=-1)) * length[:, None]
                       + jnp.abs(jnp.sum(axis * stbd[:, None, :], axis=-1)) * beam[:, None])
        ext_j = _extent_against(axis, fwd, stbd, length, beam)
        return center_proj > ext_i + ext_j

    fwd_i = jnp.broadcast_to(fwd[:, None, :], (n, n, 2))
    stbd_i = jnp.broadcast_to(stbd[:, None, :], (n, n, 2))
    fwd_j = jnp.broadcast_to(fwd[None, :, :], (n, n, 2))
    stbd_j = jnp.broadcast_to(stbd[None, :, :], (n, n, 2))
    separated = (separates(fwd_i) | separates(stbd_i)
                 | separates(fwd_j) | separates(stbd_j))

    eye = jnp.eye(n, dtype=bool)
    within_circle = dist <= 0.5 * (length[:, None] + length[None, :])
    return (~separated & within_circle & ~eye
            & on[:, None] & on[None, :])


def resolve_collisions(state):
    """Apply symmetric rising-edge collision damage; return (state, pair_count)."""
    on = active(state)
    overlap = obb_overlap_matrix(
        state.pos, state.heading_deg,
        state.class_stats[:, STAT["length_m"]],
        state.class_stats[:, STAT["beam_m"]],
        on,
    )
    rising = overlap & jnp.triu(jnp.ones_like(overlap), k=1) & ~state.collision_active
    collision_count = jnp.sum(rising).astype(jnp.int32)

    delta = state.pos[None, :, :] - state.pos[:, None, :]
    dist = jnp.linalg.norm(delta, axis=-1)
    safe_dist = jnp.maximum(dist, 1e-6)
    normal = jnp.where(dist[:, :, None] < 1e-6, 0.0, delta / safe_dist[:, :, None])

    h = jnp.radians(state.heading_deg)
    vel = state.speed[:, None] * jnp.stack([jnp.sin(h), jnp.cos(h)], axis=-1)
    rel_vel = vel[:, None, :] - vel[None, :, :]
    closing = jnp.maximum(jnp.sum(rel_vel * normal, axis=-1), 0.0)

    disp = state.class_stats[:, STAT["displacement_t"]]
    scale = COLLISION_DAMAGE_SCALE * closing
    dmg_i = jnp.where(rising, scale * disp[None, :], 0.0).sum(axis=1)
    dmg_j = jnp.where(rising, scale * disp[:, None], 0.0).sum(axis=0)
    damage = dmg_i + dmg_j

    health = apply_damage(state.health, damage, jnp.maximum(state.max_hitpoints, 1.0))
    alive = state.alive & (health > 0.0)
    return state._replace(
        health=health, alive=alive, collision_active=overlap), collision_count
