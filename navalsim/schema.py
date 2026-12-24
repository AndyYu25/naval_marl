"""Load and validate ship classes and scenarios from YAML."""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

KNOT = 1852 / 3600  # m/s

MAP_M = 150_000.0
MAX_PER_SIDE = 50
FORMATIONS = ("line_ahead", "line_abreast", "wedge")
FORMATION_SPACING_M = 500.0
START_KINDS = ("opposed", "meeting")
MAX_TIME_LIMIT_STEPS = 720
TYPES = ("destroyer", "light_cruiser", "heavy_cruiser", "battlecruiser", "battleship")

# Ship class YAML fields: name -> (low, high, low_is_allowed). Speeds are knots.
# The speed ceilings are what the speed action can command (+490 / -250 m per 20 s).
_CLASS_FIELDS = {
    "length_m": (0, 500, False),
    "beam_m": (0, 100, False),
    "displacement_t": (0, 200_000, False),
    "speed_ahead_kn": (0, 24.5 / KNOT, False),
    "speed_astern_kn": (0, 12.5 / KNOT, False),
    "turn_radius_m": (0, 10_000, False),
    "accel_ahead_mps2": (0, 5, False),
    "accel_astern_mps2": (0, 5, False),
    "spot_day_m": (0, MAP_M, False),
    "spot_night_m": (0, MAP_M, False),
    "deck_in": (0, 30, True),
    "deck_quality": (0.5, 1.15, True),
    "belt_in": (0, 30, True),
    "belt_quality": (0.5, 1.15, True),
}

_SCENARIO_FIELDS = (
    "name", "mirrored", "ships_per_side", "pools", "type_limits", "formations",
    "start_kinds", "distance_m", "night_share", "time_limit_steps",
)


class SchemaError(ValueError):
    def __init__(self, field, message):
        super().__init__(f"{field}: {message}")
        self.field = field


@dataclass(frozen=True)
class ShipClass:
    name: str
    type: str
    length_m: float
    beam_m: float
    displacement_t: float
    speed_ahead_mps: float
    speed_astern_mps: float
    turn_radius_m: float
    accel_ahead_mps2: float
    accel_astern_mps2: float
    spot_day_m: float
    spot_night_m: float
    deck_in: float
    deck_quality: float
    belt_in: float
    belt_quality: float
    fire_control_quality: float = 1.0
    torpedo_protection: float = 0.0
    hitpoints: float | None = None
    point_value: float | None = None
    weapons: tuple = ()


@dataclass(frozen=True)
class WeaponMountData:
    group: str
    calibre_in: float
    barrels: int
    rounds_per_minute: float
    max_range_m: float
    firing_arc_deg: tuple[tuple[float, float], ...]
    ammunition: int
    speed_mps: float | None = None
    warhead_damage: float | None = None
    spot_range_m: float | None = None
    spread_deg: float | None = None


@dataclass(frozen=True)
class TypeLimit:
    types: tuple
    min: int
    max: int


@dataclass(frozen=True)
class Scenario:
    name: str
    mirrored: bool
    ships_per_side: tuple
    pools: tuple          # per side: {class name: weight}
    type_limits: tuple    # per side: tuple of TypeLimit
    formations: tuple
    start_kinds: tuple
    distance_m: tuple
    night_share: float
    time_limit_steps: int


def _read(path):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise SchemaError(Path(path).name, "expected a mapping")
    return data


def _is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_keys(path, data, required, optional=()):
    for field in required:
        if field not in data:
            raise SchemaError(field, f"missing in {Path(path).name}")
    for field in data:
        if field not in required and field not in optional:
            raise SchemaError(field, f"unknown field in {Path(path).name}")


def _load_class(path):
    data = _read(path)
    combat_fields = ("fire_control_quality", "torpedo_protection", "hitpoints", "point_value", "weapons")
    _check_keys(path, data, ("type", *_CLASS_FIELDS), optional=("sources", *combat_fields))
    if data["type"] not in TYPES:
        raise SchemaError("type", f"{data['type']!r} in {path.name}; expected one of {TYPES}")
    values = {}
    for field, (low, high, low_ok) in _CLASS_FIELDS.items():
        value = data[field]
        ok = _is_number(value) and (value >= low if low_ok else value > low) and value <= high
        if not ok:
            bracket = "[" if low_ok else "("
            raise SchemaError(field, f"{value!r} in {path.name} is outside {bracket}{low}, {high:.6g}]")
        values[field] = float(value)
    ahead = values.pop("speed_ahead_kn") * KNOT
    astern = values.pop("speed_astern_kn") * KNOT
    fire_control = data.get("fire_control_quality", 1.0)
    if not _is_number(fire_control) or not 0.5 <= fire_control <= 1.5:
        raise SchemaError("fire_control_quality", f"{fire_control!r} in {path.name} is outside [0.5, 1.5]")
    protection = data.get("torpedo_protection", 0.0)
    if not _is_number(protection) or not 0 <= protection <= 1:
        raise SchemaError("torpedo_protection", f"{protection!r} in {path.name} is outside [0, 1]")
    hitpoints = data.get("hitpoints")
    point_value = data.get("point_value")
    for field, value in (("hitpoints", hitpoints), ("point_value", point_value)):
        if value is not None and (not _is_number(value) or value <= 0):
            raise SchemaError(field, f"{value!r} in {path.name} must be above 0")
    weapons = data.get("weapons", [])
    if not isinstance(weapons, list):
        raise SchemaError("weapons", f"expected a list in {path.name}")
    parsed_weapons = tuple(_load_weapon(path, item) for item in weapons)
    return ShipClass(name=path.stem, type=data["type"], speed_ahead_mps=ahead,
                     speed_astern_mps=astern, fire_control_quality=float(fire_control),
                     torpedo_protection=float(protection),
                     hitpoints=None if hitpoints is None else float(hitpoints),
                     point_value=None if point_value is None else float(point_value),
                     weapons=parsed_weapons, **values)


def _load_weapon(path, data):
    fields = ("group", "calibre_in", "barrels", "rounds_per_minute", "max_range_m",
              "firing_arc_deg", "ammunition")
    torpedo_optional = ("speed_kn", "warhead_damage", "spot_range_m", "spread_deg")
    if not isinstance(data, dict):
        raise SchemaError("weapons", f"each mount in {path.name} must be a mapping")
    _check_keys(path, data, fields, optional=torpedo_optional)
    if data["group"] not in ("main", "secondary", "torpedo"):
        raise SchemaError("group", f"{data['group']!r} in {path.name} is invalid")
    if data["group"] != "torpedo":
        for field in torpedo_optional:
            if field in data:
                raise SchemaError(field, f"{field!r} in {path.name} is only valid on torpedo mounts")
    for field in ("calibre_in", "rounds_per_minute", "max_range_m"):
        if not _is_number(data[field]) or data[field] <= 0:
            raise SchemaError(field, f"{data[field]!r} in {path.name} must be above 0")
    for field in ("barrels", "ammunition"):
        if not _is_int(data[field]) or (data[field] < 0 if field == "ammunition" else data[field] <= 0):
            raise SchemaError(field, f"{data[field]!r} in {path.name} is invalid")
    arc = data["firing_arc_deg"]
    # Accept the former single-pair YAML shape while normalizing all mounts to
    # a tuple of sectors. New files can provide [[start, end], ...].
    if (isinstance(arc, list) and len(arc) == 2
            and all(_is_number(v) for v in arc)):
        arc = [arc]
    valid_arc = (isinstance(arc, list) and bool(arc)
                 and all(isinstance(sector, list) and len(sector) == 2
                         and all(_is_number(v) and -180 <= v <= 180 for v in sector)
                         and (sector[0] != sector[1] or sector == [-180, 180])
                         for sector in arc))
    if not valid_arc:
        raise SchemaError("firing_arc_deg", f"{data['firing_arc_deg']!r} in {path.name} must be a non-empty list of degree pairs in [-180, 180]")

    speed_mps = warhead_damage = spot_range_m = spread_deg = None
    if data["group"] == "torpedo":
        if "speed_kn" in data:
            value = data["speed_kn"]
            if not _is_number(value) or not 0 < value <= 100:
                raise SchemaError("speed_kn", f"{value!r} in {path.name} is outside (0, 100]")
            speed_mps = float(value) * KNOT
        if "warhead_damage" in data:
            value = data["warhead_damage"]
            if not _is_number(value) or value <= 0:
                raise SchemaError("warhead_damage", f"{value!r} in {path.name} must be above 0")
            warhead_damage = float(value)
        if "spot_range_m" in data:
            value = data["spot_range_m"]
            if not _is_number(value) or not 0 < value <= MAP_M:
                raise SchemaError("spot_range_m", f"{value!r} in {path.name} is outside (0, {MAP_M:.0f}]")
            spot_range_m = float(value)
        if "spread_deg" in data:
            value = data["spread_deg"]
            if not _is_number(value) or not 0 <= value <= 60:
                raise SchemaError("spread_deg", f"{value!r} in {path.name} is outside [0, 60]")
            spread_deg = float(value)
    return WeaponMountData(data["group"], float(data["calibre_in"]), data["barrels"],
                           float(data["rounds_per_minute"]), float(data["max_range_m"]),
                           tuple(tuple(float(v) for v in sector) for sector in arc),
                           data["ammunition"], speed_mps=speed_mps,
                           warhead_damage=warhead_damage, spot_range_m=spot_range_m,
                           spread_deg=spread_deg)


def load_classes(directory):
    """Return {class name: ShipClass}; the class name is the file name."""
    paths = sorted(Path(directory).glob("*.yaml"))
    if not paths:
        raise SchemaError("classes", f"no class files in {directory}")
    return {path.stem: _load_class(path) for path in paths}


def _pair(data, field):
    value = data[field]
    if not isinstance(value, list) or len(value) != 2:
        raise SchemaError(field, "expected two entries")
    return value


def _names(data, field, allowed):
    value = data[field]
    if not isinstance(value, list) or not value or any(v not in allowed for v in value):
        raise SchemaError(field, f"expected a non-empty list drawn from {allowed}")
    return tuple(value)


def _limits(entries):
    limits, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"types", "min", "max"}:
            raise SchemaError("type_limits", "each limit needs types, min and max")
        types, low, high = entry["types"], entry["min"], entry["max"]
        if not types or any(t not in TYPES for t in types):
            raise SchemaError("type_limits", f"types must come from {TYPES}")
        if seen & set(types) or len(set(types)) != len(types):
            raise SchemaError("type_limits", "a ship type may appear in only one limit")
        if not (_is_int(low) and _is_int(high) and 0 <= low <= high):
            raise SchemaError("type_limits", "need whole numbers with 0 <= min <= max")
        seen |= set(types)
        limits.append(TypeLimit(tuple(types), low, high))
    return tuple(limits)


def _check_fillable(count, pool, limits, classes):
    """With disjoint limits these three checks are enough for the draw never to stick."""
    pool_types = [classes[name].type for name in pool]
    if sum(limit.min for limit in limits) > count:
        raise SchemaError("type_limits", f"minimums exceed {count} ships")
    capacity, limited = 0, set()
    for limit in limits:
        available = any(t in limit.types for t in pool_types)
        if limit.min and not available:
            raise SchemaError("type_limits", f"nothing in the pool can supply {limit.types}")
        capacity += limit.max if available else 0
        limited |= set(limit.types)
    if any(t not in limited for t in pool_types):
        return
    if capacity < count:
        raise SchemaError("type_limits", f"at most {capacity} of {count} ships can be filled")


def load_scenario(path, classes):
    data = _read(path)
    _check_keys(path, data, _SCENARIO_FIELDS)

    if not isinstance(data["mirrored"], bool):
        raise SchemaError("mirrored", "expected true or false")

    counts = _pair(data, "ships_per_side")
    if any(not _is_int(n) or not 1 <= n <= MAX_PER_SIDE for n in counts):
        raise SchemaError("ships_per_side", f"each side needs 1 to {MAX_PER_SIDE} ships")

    pools = _pair(data, "pools")
    for pool in pools:
        if not isinstance(pool, dict) or not pool:
            raise SchemaError("pools", "each side needs a {class: weight} mapping")
        for name, weight in pool.items():
            if name not in classes:
                raise SchemaError("pools", f"unknown class {name!r}")
            if not _is_number(weight) or weight <= 0:
                raise SchemaError("pools", f"weight of {name!r} must be above 0")

    raw_limits = _pair(data, "type_limits")
    limits = tuple(_limits(side) for side in raw_limits)
    for count, pool, side_limits in zip(counts, pools, limits):
        _check_fillable(count, pool, side_limits, classes)

    if data["mirrored"] and (counts[0] != counts[1] or pools[0] != pools[1]
                             or limits[0] != limits[1]):
        raise SchemaError("mirrored", "both sides need the same ships_per_side, pools and type_limits")

    formations = _names(data, "formations", FORMATIONS)
    start_kinds = _names(data, "start_kinds", START_KINDS)

    low, high = _pair(data, "distance_m")
    # Farthest legal fleet separation: the largest formation must still fit on the map.
    ceiling = MAP_M - FORMATION_SPACING_M * (max(counts) - 1) - 1000
    if not (_is_number(low) and _is_number(high) and 0 < low <= high <= ceiling):
        raise SchemaError("distance_m", f"need 0 < min <= max <= {ceiling:.0f}")

    night = data["night_share"]
    if not _is_number(night) or not 0 <= night <= 1:
        raise SchemaError("night_share", "expected 0 to 1")

    steps = data["time_limit_steps"]
    if not _is_int(steps) or not 1 <= steps <= MAX_TIME_LIMIT_STEPS:
        raise SchemaError("time_limit_steps", f"expected 1 to {MAX_TIME_LIMIT_STEPS}")

    return Scenario(
        name=str(data["name"]), mirrored=data["mirrored"], ships_per_side=tuple(counts),
        pools=tuple(dict(p) for p in pools), type_limits=limits, formations=formations,
        start_kinds=start_kinds, distance_m=(float(low), float(high)),
        night_share=float(night), time_limit_steps=steps,
    )
