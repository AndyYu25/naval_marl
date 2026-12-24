"""The environment: reset and step, shaped like JaxMARL but with arrays over 100 ship
slots instead of per-agent dictionaries."""

import jax
import jax.numpy as jnp

from navalsim.draw import draw_battle
from navalsim.movement import substep_move
from navalsim.observe import observe
from navalsim.sighting import update_contacts
from navalsim.state import DECISION_S, MAX_SHIPS, SUBSTEP_S, active

N_HEADINGS = 360
N_SPEEDS = 75           # speed index -> (index - ASTERN_STEPS) * 10 metres per decision step
ASTERN_STEPS = 25


class NavalEnv:
    num_agents = MAX_SHIPS

    def __init__(self, arrays):
        self.arrays = arrays

    def reset(self, key):
        state = update_contacts(draw_battle(key, self.arrays))
        return observe(state), state

    def step_env(self, key, state, actions):
        """actions: {"heading": int[ships] 0..359, "speed": int[ships] 0..74}."""
        heading = (actions["heading"] % N_HEADINGS).astype(jnp.float32)
        index = jnp.clip(actions["speed"], 0, N_SPEEDS - 1)
        speed = (index - ASTERN_STEPS) * 10.0 / DECISION_S

        def substep(s, _):
            return substep_move(s, heading, speed, SUBSTEP_S), None

        state, _ = jax.lax.scan(substep, state, None, length=DECISION_S // SUBSTEP_S)
        state = update_contacts(state._replace(t=state.t + DECISION_S))

        on = active(state)
        side_alive = jnp.stack([(on & (state.side == s)).any() for s in (0, 1)])
        done = (state.t >= self.arrays.time_limit_s) | ~side_alive.all()
        dones = {"ships": ~on | done, "__all__": done}
        return observe(state), state, jnp.zeros(MAX_SHIPS), dones, {}
