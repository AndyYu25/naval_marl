"""The environment: reset and step, shaped like JaxMARL but with arrays over 100 ship
slots instead of per-agent dictionaries."""

import jax
import jax.numpy as jnp

from navalsim.collisions import resolve_collisions
from navalsim.combat import fire_substep, resolve_due_impacts
from navalsim.draw import draw_battle
from navalsim.movement import substep_move
from navalsim.observe import observe
from navalsim.reward import ship_reward, team_reward
from navalsim.settings import (
    DEFAULT_TRAINING_MULTIPLIER, GROUP_TORPEDO, N_GUN_GROUPS, N_WEAPON_GROUPS, TARGET_HOLD,
)
from navalsim.sighting import update_contacts, visible
from navalsim.sizes import Sizes, validate_sizes
from navalsim.state import DECISION_S, SUBSTEP_S, active
from navalsim.torpedoes import advance_torpedoes, launch_torpedo_salvos

N_HEADINGS = 360
N_SPEEDS = 75           # speed index -> (index - ASTERN_STEPS) * 10 metres per decision step
ASTERN_STEPS = 25


def _normalize_weapon_target(weapon_target, n_ships):
    """Accept None, [ships, 2] (pad torpedo with hold), or [ships, 3] targets."""
    if weapon_target is None:
        return jnp.full((n_ships, N_WEAPON_GROUPS), TARGET_HOLD, jnp.int32)
    weapon_target = jnp.asarray(weapon_target, jnp.int32)
    if weapon_target.shape[-1] == N_GUN_GROUPS:
        pad = jnp.full((*weapon_target.shape[:-1], N_WEAPON_GROUPS - N_GUN_GROUPS),
                       TARGET_HOLD, jnp.int32)
        return jnp.concatenate([weapon_target, pad], axis=-1)
    if weapon_target.shape[-1] == N_WEAPON_GROUPS:
        return weapon_target
    raise ValueError(
        f"weapon_target trailing dimension must be {N_GUN_GROUPS} or {N_WEAPON_GROUPS}, "
        f"got shape {weapon_target.shape}"
    )


class NavalEnv:
    def __init__(self, arrays, training_multiplier=DEFAULT_TRAINING_MULTIPLIER,
                 sizes=Sizes()):
        validate_sizes(arrays, sizes)
        self.arrays = arrays
        self.training_multiplier = float(training_multiplier)
        self.sizes = sizes

    @property
    def num_agents(self):
        return self.sizes.ships

    def reset(self, key):
        state = update_contacts(draw_battle(key, self.arrays, self.sizes))
        return observe(state, self.sizes.obs_torpedoes), state

    def step_env(self, key, state, actions):
        """actions: {"heading": int[ships] 0..359, "speed": int[ships] 0..74,
        optional "weapon_target": int[ships, 2 or 3] (-1 hold, 0..99 slot,
        100..103 shortcut)}. A 2-column table holds torpedoes."""
        n_ships = state.pos.shape[0]
        begin = state
        heading = (actions["heading"] % N_HEADINGS).astype(jnp.float32)
        index = jnp.clip(actions["speed"], 0, N_SPEEDS - 1)
        speed = (index - ASTERN_STEPS) * 10.0 / DECISION_S
        weapon_target = _normalize_weapon_target(actions.get("weapon_target"), n_ships)
        n_substeps = DECISION_S // SUBSTEP_S
        sub_keys = jax.random.split(key, n_substeps)
        start_t = state.t.astype(jnp.float32)
        start_dropped_impacts = state.dropped_impacts
        start_dropped_torpedoes = state.dropped_torpedoes
        start_shells_fired = state.shells_fired
        start_shell_hits = state.shell_hits
        state = state._replace(fired_this_step=jnp.zeros(n_ships, bool))

        def substep(carry, inputs):
            s, launched_acc, hits_acc, collisions_acc = carry
            idx, sub_key = inputs
            now_s = start_t + idx * SUBSTEP_S
            s = resolve_due_impacts(s, now_s)
            prev_heading = s.heading_deg
            s = substep_move(s, heading, speed, SUBSTEP_S)
            turning = jnp.abs((s.heading_deg - prev_heading + 180.0) % 360.0 - 180.0) > 1e-3
            s, col_n = resolve_collisions(s)
            s, hit_n = advance_torpedoes(s, float(SUBSTEP_S))
            sees = visible(s)
            s = fire_substep(
                sub_key, s, self.arrays, weapon_target, turning, sees,
                now_s, float(SUBSTEP_S), self.training_multiplier,
            )
            s, launch_n = launch_torpedo_salvos(
                s, self.arrays, s.held_target[:, GROUP_TORPEDO], now_s)
            return (s, launched_acc + launch_n, hits_acc + hit_n,
                    collisions_acc + col_n), None

        zeros = jnp.int32(0)
        (state, launched, hits, collisions), _ = jax.lax.scan(
            substep, (state, zeros, zeros, zeros),
            (jnp.arange(n_substeps), sub_keys),
        )
        state = update_contacts(state._replace(t=state.t + DECISION_S))

        on = active(state)
        side_alive = jnp.stack([(on & (state.side == s)).any() for s in (0, 1)])
        ended = (state.t >= self.arrays.time_limit_s) | ~side_alive.all()
        done = state.done | ended
        state = state._replace(done=done)
        dones = {"ships": ~on | done, "__all__": done}
        team = team_reward(begin, state)
        rewards = ship_reward(begin, state, team)
        info = {
            "fired": state.fired_this_step,
            "torpedoes_launched": launched,
            "torpedo_hits": hits,
            "collisions": collisions,
            "dropped_impacts": state.dropped_impacts - start_dropped_impacts,
            "dropped_torpedoes": state.dropped_torpedoes - start_dropped_torpedoes,
            "shells_fired": state.shells_fired - start_shells_fired,
            "shell_hits": state.shell_hits - start_shell_hits,
            "team_reward": team,
        }
        return (observe(state, self.sizes.obs_torpedoes), state,
                rewards, dones, info)
