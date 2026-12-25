"""Static array sizes for a scenario.

The sizes are ordinary Python integers so the same value can be hashed into
caches and passed through JAX transformations as static configuration.
"""

from typing import NamedTuple

import numpy as np

from navalsim.schema import MAX_PER_SIDE
from navalsim.settings import IMPACT_CAPACITY, MAX_OBS_TORPEDOES, TORPEDO_CAPACITY_PER_SIDE

_MAX_TORPEDOES_PER_SIDE = TORPEDO_CAPACITY_PER_SIDE


class Sizes(NamedTuple):
    ships_per_side: int = MAX_PER_SIDE
    torpedoes_per_side: int = _MAX_TORPEDOES_PER_SIDE
    obs_torpedoes: int = MAX_OBS_TORPEDOES
    impacts: int = IMPACT_CAPACITY

    @property
    def ships(self):
        return 2 * self.ships_per_side


def sizes_for(scenario, classes):
    """Derive fixed array sizes from a scenario's fleets and pooled classes."""
    n = max(scenario.ships_per_side)
    obs_torpedoes = 16 if n <= 10 else MAX_OBS_TORPEDOES
    max_torpedo_ammo = 0
    for pool in scenario.pools:
        for name in pool:
            cls = classes[name]
            ammo = sum(int(mount.ammunition) for mount in cls.weapons
                       if mount.group == "torpedo")
            max_torpedo_ammo = max(max_torpedo_ammo, ammo)
    torpedoes_per_side = min(
        _MAX_TORPEDOES_PER_SIDE, max(obs_torpedoes, n * max_torpedo_ammo)
    )
    return Sizes(int(n), int(torpedoes_per_side), int(obs_torpedoes), IMPACT_CAPACITY)


def validate_sizes(arrays, sizes):
    """Reject sizes that cannot hold the compiled scenario's fleets."""
    needed = int(np.asarray(arrays.counts).max())
    if sizes.ships_per_side < needed:
        raise ValueError(
            f"sizes.ships_per_side={sizes.ships_per_side} is smaller than the "
            f"scenario's {needed} ships per side"
        )
    if sizes.ships_per_side <= 0:
        raise ValueError("sizes.ships_per_side must be positive")
    if sizes.torpedoes_per_side <= 0:
        raise ValueError("sizes.torpedoes_per_side must be positive")
    if sizes.obs_torpedoes > 2 * sizes.torpedoes_per_side:
        raise ValueError(
            f"sizes.obs_torpedoes={sizes.obs_torpedoes} exceeds torpedo capacity "
            f"{2 * sizes.torpedoes_per_side}"
        )
    if sizes.impacts <= 0:
        raise ValueError("sizes.impacts must be positive")
