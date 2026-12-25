"""Starting Stage 2 combat settings and fallback formulas.

These constants are explicit starting defaults pending historical calibration.
YAML class values override hitpoints, point_value, and fire_control_quality
whenever supplied.
"""

import numpy as np
import jax.numpy as jnp

DEFAULT_TRAINING_MULTIPLIER = 3.0
SHELL_SPEED_MPS = 800.0
DAMAGE_PER_CUBIC_IN = 1.0
NONPEN_DAMAGE_FRACTION = 0.1

# Stage 4 zero-sum reward weights (see docs/superpowers/specs/2026-12-24-stage-4-*.md).
REWARD_DAMAGE = 1.0
REWARD_SINK = 0.25
REWARD_INFO = 0.001
REWARD_WIN = 1.0
REWARD_INDIVIDUAL = 0.1
DRAW_MARGIN = 0.01

# Base hit chance per shell against a large broadside target, indexed by
# range / maximum range. Calibrated to recorded battleship fire: ~4% per shell
# around 18 km (https://dionysus.biz/NavalGunnery.html, a secondary source).
# The 9 km, 27 km, and point-blank rows are estimates for the same curve.
HIT_CURVE_RANGE_FRACTION = (0.0, 0.2308, 0.4615, 0.6923, 1.0)
HIT_CURVE_BASE = (0.15, 0.0444, 0.0178, 0.0044, 0.0)

MAX_MOUNTS = 8          # max weapon mounts packed per ship class
MAX_ARC_SECTORS = 4     # max firing-arc sector pairs packed per mount
IMPACT_CAPACITY = 256   # max pending delayed shells in State.impacts

GROUP_MAIN = 0
GROUP_SECONDARY = 1
GROUP_TORPEDO = 2
GUN_GROUPS = ("main", "secondary")
N_GUN_GROUPS = len(GUN_GROUPS)
WEAPON_GROUPS = ("main", "secondary", "torpedo")
N_WEAPON_GROUPS = len(WEAPON_GROUPS)

# Stage 3 starting torpedo and collision defaults pending historical calibration.
TORPEDO_CAPACITY_PER_SIDE = 512
TORPEDO_CAPACITY = 2 * TORPEDO_CAPACITY_PER_SIDE
MAX_OBS_TORPEDOES = 64
COLLISION_DAMAGE_SCALE = 0.05
TORPEDO_SPEED_MPS_BY_CALIBRE = {18.0: 20.0, 21.0: 21.5, 24.0: 25.0}
TORPEDO_WARHEAD_HP_BY_CALIBRE = {18.0: 900.0, 21.0: 1400.0, 24.0: 2200.0}
TORPEDO_SPOT_RANGE_M_BY_CALIBRE = {18.0: 1200.0, 21.0: 1500.0, 24.0: 1800.0}
TORPEDO_SPREAD_DEG_BY_CALIBRE = {18.0: 6.0, 21.0: 6.0, 24.0: 6.0}

# Action codes for weapon_target[ship, group]:
#   -1      hold fire
#   0..99   specific target ship slot
#   100..103 target shortcut modes
TARGET_HOLD = -1
TARGET_NEAREST = 100
TARGET_WEAKEST = 101
TARGET_MOST_DAMAGED = 102
TARGET_MOST_EXPENSIVE = 103


def default_hitpoints(displacement_t):
    """Monotonic starting hitpoints derived solely from displacement."""
    return float(displacement_t) * 0.5


def default_point_value(displacement_t):
    """Monotonic starting point value derived from displacement."""
    return float(displacement_t) / 100.0


def penetration_curve_in(calibre_in, range_m, max_range_m=None):
    """Parametric range-decaying armor penetration estimate in inches.

    At point-blank range, penetration is ~1.6 * calibre_in; it falls linearly
    with range toward ~0.3 * calibre_in at 35 km (or max_range_m when larger).
    """
    ref_range = 35_000.0 if max_range_m is None else jnp.maximum(max_range_m, 35_000.0)
    fraction = jnp.clip(jnp.asarray(range_m) / ref_range, 0.0, 1.0)
    return jnp.asarray(calibre_in) * (1.6 - 1.3 * fraction)


def _interp_table(calibre_in, table):
    keys = sorted(table)
    return float(np.interp(float(calibre_in), keys, [table[k] for k in keys]))


def default_torpedo_speed_mps(calibre_in):
    """Torpedo speed in m/s for a calibre, linearly interpolated and clamped."""
    return _interp_table(calibre_in, TORPEDO_SPEED_MPS_BY_CALIBRE)


def default_torpedo_warhead_hp(calibre_in):
    """Torpedo warhead damage in HP for a calibre, interpolated and clamped."""
    return _interp_table(calibre_in, TORPEDO_WARHEAD_HP_BY_CALIBRE)


def default_torpedo_spot_range_m(calibre_in):
    """Close-range torpedo spotting distance for a calibre."""
    return _interp_table(calibre_in, TORPEDO_SPOT_RANGE_M_BY_CALIBRE)


def default_torpedo_spread_deg(calibre_in):
    """Full fan width in degrees for a calibre's torpedo spread."""
    return _interp_table(calibre_in, TORPEDO_SPREAD_DEG_BY_CALIBRE)
