"""Starting Stage 2 combat settings and fallback formulas.

These constants are explicit starting defaults pending historical calibration.
YAML class values override hitpoints, point_value, and fire_control_quality
whenever supplied.
"""

import jax.numpy as jnp

DEFAULT_TRAINING_MULTIPLIER = 3.0
SHELL_SPEED_MPS = 800.0
DAMAGE_PER_CUBIC_IN = 1.0
NONPEN_DAMAGE_FRACTION = 0.1

MAX_MOUNTS = 8          # max main/secondary gun mounts packed per ship class
MAX_ARC_SECTORS = 4     # max firing-arc sector pairs packed per mount
IMPACT_CAPACITY = 256   # max pending delayed shells in State.impacts

GROUP_MAIN = 0
GROUP_SECONDARY = 1
GUN_GROUPS = ("main", "secondary")
N_GUN_GROUPS = len(GUN_GROUPS)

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
