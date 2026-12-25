"""Hand-built states for tests: one class, ships placed exactly where a test wants them."""

from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp

from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.movement import substep_move
from navalsim.schema import load_classes, load_scenario
from navalsim.sighting import update_contacts
from navalsim.sizes import Sizes
from navalsim.state import MAX_SHIPS, SIDE, STATS, State, empty_combat_fields, empty_history

X0 = Y0 = 75_000.0
DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(DATA / "classes")


def env_for(name="destroyer_duel", sizes=Sizes(), training_multiplier=3.0,
            classes=None, **scenario_changes):
    cls_map = CLASSES if classes is None else classes
    changes = {"start_kinds": ("opposed",), "night_share": 0.0, **scenario_changes}
    scenario = replace(load_scenario(DATA / "scenarios" / f"{name}.yaml", cls_map), **changes)
    return NavalEnv(compile_scenario(scenario, cls_map), training_multiplier=training_multiplier,
                    sizes=sizes)


def duel_env(sizes=Sizes(), training_multiplier=3.0, **scenario_changes):
    return env_for("destroyer_duel", sizes=sizes, training_multiplier=training_multiplier,
                   **scenario_changes)

TEST_STATS = {
    "length_m": 100, "beam_m": 12, "displacement_t": 2000,
    "speed_ahead_mps": 15, "speed_astern_mps": 6, "turn_radius_m": 400,
    "accel_ahead_mps2": 0.1, "accel_astern_mps2": 0.1,
    "spot_day_m": 20_000, "spot_night_m": 5_000,
    "deck_in": 0, "deck_quality": 1, "belt_in": 0, "belt_quality": 1,
}


def blank(night=False):
    zeros = jnp.zeros(MAX_SHIPS)
    none = jnp.zeros(MAX_SHIPS, bool)
    return State(
        pos=jnp.zeros((MAX_SHIPS, 2)), heading_deg=zeros, speed=zeros, side=SIDE,
        alive=none, withdrawn=none, health=zeros,
        class_id=jnp.zeros(MAX_SHIPS, jnp.int32), type_id=jnp.zeros(MAX_SHIPS, jnp.int32),
        class_stats=jnp.zeros((MAX_SHIPS, len(STATS))), contacts=empty_history(),
        night=jnp.bool_(night), t=jnp.int32(0),
        **empty_combat_fields(),
    )


def place(state, slot, x=X0, y=Y0, heading=0.0, speed=0.0, alive=True, **stats):
    values = {**TEST_STATS, **stats}
    return state._replace(
        pos=state.pos.at[slot].set(jnp.array([x, y])),
        heading_deg=state.heading_deg.at[slot].set(heading),
        speed=state.speed.at[slot].set(speed),
        alive=state.alive.at[slot].set(alive),
        health=state.health.at[slot].set(1.0 if alive else 0.0),
        class_stats=state.class_stats.at[slot].set(jnp.array([values[f] for f in STATS])),
    )


def one_ship(**kwargs):
    return place(blank(), 0, **kwargs)


class Ship(NamedTuple):
    heading: float
    speed: float
    pos: tuple
    withdrawn: bool


def run(state, heading, speed, seconds=20, dt=2):
    """Hold one order for every ship; return how ship 0 ends up."""
    headings = jnp.full(MAX_SHIPS, float(heading))
    speeds = jnp.full(MAX_SHIPS, float(speed))
    for _ in range(seconds // dt):
        state = substep_move(state, headings, speeds, dt)
    return Ship(float(state.heading_deg[0]), float(state.speed[0]),
                (float(state.pos[0, 0]), float(state.pos[0, 1])), bool(state.withdrawn[0]))


def two_ships(distance_m, night=False, enemy_alive=True):
    """Ship 0 (side 0) with ship 50 (side 1) due north of it."""
    state = place(blank(night), 0)
    return place(state, 50, y=Y0 + distance_m, alive=enemy_alive)


def scout_sees_enemy():
    """An enemy sighted and recorded at t = 0."""
    return update_contacts(two_ships(10_000))


def advance(state, steps):
    for _ in range(steps):
        state = update_contacts(state._replace(t=state.t + 20))
    return state
