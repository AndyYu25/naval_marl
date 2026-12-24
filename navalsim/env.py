"""The environment: reset and step, shaped like JaxMARL but with arrays over 100 ship
slots instead of per-agent dictionaries."""

import jax
import jax.numpy as jnp

from navalsim.combat import fire_substep, resolve_due_impacts
from navalsim.draw import draw_battle
from navalsim.movement import substep_move
from navalsim.observe import observe
from navalsim.settings import DEFAULT_TRAINING_MULTIPLIER, N_GUN_GROUPS, TARGET_HOLD
from navalsim.sighting import update_contacts, visible
from navalsim.state import DECISION_S, MAX_SHIPS, SUBSTEP_S, active

N_HEADINGS = 360
N_SPEEDS = 75           # speed index -> (index - ASTERN_STEPS) * 10 metres per decision step
ASTERN_STEPS = 25


class NavalEnv:
    num_agents = MAX_SHIPS

    def __init__(self, arrays, training_multiplier=DEFAULT_TRAINING_MULTIPLIER):
        self.arrays = arrays
        self.training_multiplier = float(training_multiplier)

    def reset(self, key):
        state = update_contacts(draw_battle(key, self.arrays))
        return observe(state), state

    def step_env(self, key, state, actions):
        """actions: {"heading": int[ships] 0..359, "speed": int[ships] 0..74,
        optional "weapon_target": int[ships, 2] (-1 hold, 0..99 slot, 100..103 shortcut)}."""
        heading = (actions["heading"] % N_HEADINGS).astype(jnp.float32)
        index = jnp.clip(actions["speed"], 0, N_SPEEDS - 1)
        speed = (index - ASTERN_STEPS) * 10.0 / DECISION_S
        weapon_target = actions.get(
            "weapon_target", jnp.full((MAX_SHIPS, N_GUN_GROUPS), TARGET_HOLD, jnp.int32)
        )
        weapon_target = jnp.asarray(weapon_target, jnp.int32)
        n_substeps = DECISION_S // SUBSTEP_S
        sub_keys = jax.random.split(key, n_substeps)
        start_t = state.t.astype(jnp.float32)
        state = state._replace(fired_this_step=jnp.zeros(MAX_SHIPS, bool))

        def substep(s, inputs):
            idx, sub_key = inputs
            now_s = start_t + idx * SUBSTEP_S
            s = resolve_due_impacts(s, now_s)
            prev_heading = s.heading_deg
            s = substep_move(s, heading, speed, SUBSTEP_S)
            turning = jnp.abs((s.heading_deg - prev_heading + 180.0) % 360.0 - 180.0) > 1e-3
            sees = visible(s)
            s = fire_substep(
                sub_key, s, self.arrays, weapon_target, turning, sees,
                now_s, float(SUBSTEP_S), self.training_multiplier,
            )
            return s, None

        state, _ = jax.lax.scan(substep, state, (jnp.arange(n_substeps), sub_keys))
        state = update_contacts(state._replace(t=state.t + DECISION_S))

        on = active(state)
        side_alive = jnp.stack([(on & (state.side == s)).any() for s in (0, 1)])
        done = (state.t >= self.arrays.time_limit_s) | ~side_alive.all()
        dones = {"ships": ~on | done, "__all__": done}
        info = {"fired": state.fired_this_step}
        return observe(state), state, jnp.zeros(MAX_SHIPS), dones, info
