from pathlib import Path

import pytest
import yaml

from navalsim.schema import KNOT, SchemaError, load_classes, load_scenario
from navalsim.settings import (
    N_GUN_GROUPS, N_WEAPON_GROUPS, TORPEDO_CAPACITY, TORPEDO_CAPACITY_PER_SIDE,
    default_torpedo_speed_mps, default_torpedo_spot_range_m,
    default_torpedo_spread_deg, default_torpedo_warhead_hp,
)

FIXTURES = Path(__file__).parent / "fixtures"
DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(FIXTURES / "classes")


def test_loads_a_class_and_converts_knots():
    dd = CLASSES["dd"]
    assert dd.type == "destroyer"
    assert dd.speed_ahead_mps == pytest.approx(35 * KNOT)
    assert dd.speed_astern_mps == pytest.approx(15 * KNOT)


def test_rejects_zero_turn_radius():
    with pytest.raises(SchemaError, match="turn_radius_m"):
        load_classes(FIXTURES / "zero_radius")


def test_rejects_bad_armor_quality():
    with pytest.raises(SchemaError, match="belt_quality"):
        load_classes(FIXTURES / "quality_1_3")


def _combat_class(tmp_path, **overrides):
    data = yaml.safe_load((FIXTURES / "classes" / "dd.yaml").read_text())
    data.update({
        "fire_control_quality": 1.0,
        "torpedo_protection": 0.2,
        "hitpoints": 2500,
        "point_value": 40,
        "weapons": [{"group": "main", "calibre_in": 5.0, "barrels": 5,
                     "rounds_per_minute": 15, "max_range_m": 12000,
                     "firing_arc_deg": [[-10, 10], [80, 100]], "ammunition": 150}],
    })
    data.update(overrides)
    (tmp_path / "dd.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return load_classes(tmp_path)["dd"]


def test_load_class_combat_fields(tmp_path):
    ship = _combat_class(tmp_path)
    assert ship.fire_control_quality == 1.0
    assert ship.torpedo_protection == 0.2
    assert ship.hitpoints == 2500
    assert ship.point_value == 40
    assert ship.weapons[0].firing_arc_deg == ((-10.0, 10.0), (80.0, 100.0))


def test_load_class_normalizes_legacy_single_firing_arc(tmp_path):
    ship = _combat_class(tmp_path, weapons=[{
        "group": "main", "calibre_in": 5.0, "barrels": 5,
        "rounds_per_minute": 15, "max_range_m": 12000,
        "firing_arc_deg": [-10, 10], "ammunition": 150,
    }])
    assert ship.weapons[0].firing_arc_deg == ((-10.0, 10.0),)


@pytest.mark.parametrize("change,field", [
    ({"weapons": [{"group": "main", "calibre_in": 5, "barrels": 5,
                   "rounds_per_minute": 15, "max_range_m": 12000,
                   "firing_arc_deg": [0, 180]}]}, "ammunition"),
    ({"weapons": "not-a-list"}, "weapons"),
])
def test_rejects_missing_or_malformed_weapon_data(tmp_path, change, field):
    with pytest.raises(SchemaError, match=field):
        _combat_class(tmp_path, **change)


@pytest.mark.parametrize("weapons,field", [
    ([{"group": "main"}], "calibre_in"),
    ([{"group": "aux", "calibre_in": 5, "barrels": 5, "rounds_per_minute": 15,
       "max_range_m": 12000, "firing_arc_deg": [0, 180], "ammunition": 150}], "group"),
    ([{"group": "main", "calibre_in": 0, "barrels": 5, "rounds_per_minute": 15,
       "max_range_m": 12000, "firing_arc_deg": [0, 180], "ammunition": 150}], "calibre_in"),
    ([{"group": "main", "calibre_in": 5, "barrels": 5, "rounds_per_minute": 15,
       "max_range_m": 12000, "firing_arc_deg": [[-181, 10]], "ammunition": 150}], "firing_arc_deg"),
])
def test_rejects_invalid_weapon_mount(tmp_path, weapons, field):
    with pytest.raises(SchemaError, match=field):
        _combat_class(tmp_path, weapons=weapons)


@pytest.mark.parametrize("field,value", [
    ("fire_control_quality", 0), ("fire_control_quality", 1.6),
    ("torpedo_protection", -0.1), ("torpedo_protection", 1.1),
    ("hitpoints", 0), ("point_value", -1),
])
def test_rejects_invalid_combat_class_values(tmp_path, field, value):
    with pytest.raises(SchemaError, match=field):
        _combat_class(tmp_path, **{field: value})


@pytest.mark.parametrize("field,value", [
    ("length_m", -5), ("displacement_t", float("nan")), ("spot_day_m", "far"),
    ("deck_in", -1), ("speed_ahead_kn", 60), ("speed_astern_kn", 30),
    ("type", "submarine"), ("turn_radius", 400),
])
def test_rejects_impossible_or_unknown_field(tmp_path, field, value):
    data = yaml.safe_load((FIXTURES / "classes" / "dd.yaml").read_text())
    data[field] = value
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(SchemaError, match=field):
        load_classes(tmp_path)


def test_rejects_missing_field(tmp_path):
    data = yaml.safe_load((FIXTURES / "classes" / "dd.yaml").read_text())
    del data["beam_m"]
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(SchemaError, match="beam_m"):
        load_classes(tmp_path)


def test_rejects_empty_class_directory(tmp_path):
    with pytest.raises(SchemaError, match="no class files"):
        load_classes(tmp_path)


def test_rejects_unfillable_fleet():
    with pytest.raises(SchemaError, match="type_limits"):
        load_scenario(FIXTURES / "caps_too_low.yaml", CLASSES)


def scenario(tmp_path, **changes):
    data = yaml.safe_load((FIXTURES / "caps_too_low.yaml").read_text())
    data["type_limits"] = [[], []]
    data.update(changes)
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_scenario(path, CLASSES)


@pytest.mark.parametrize("field,value", [
    ("ships_per_side", [0, 1]),
    ("ships_per_side", [51, 51]),
    ("pools", [{"nope": 1}, {"nope": 1}]),
    ("pools", [{"bb": 0}, {"bb": 0}]),
    ("pools", [{"bb": 1}, {"dd": 1}]),          # mirrored sides must match
    ("formations", ["circle"]),
    ("start_kinds", []),
    ("distance_m", [60000, 40000]),
    ("distance_m", [40000, 160000]),            # would start ships off the map
    ("night_share", 1.5),
    ("time_limit_steps", 721),
])
def test_rejects_bad_scenario(tmp_path, field, value):
    with pytest.raises(SchemaError, match=field):
        scenario(tmp_path, **{field: value})


def test_rejects_minimum_no_pool_can_supply(tmp_path):
    limits = [{"types": ["destroyer"], "min": 1, "max": 1}]
    with pytest.raises(SchemaError, match="type_limits"):
        scenario(tmp_path, type_limits=[limits, limits])


def test_rejects_type_in_two_limits(tmp_path):
    limits = [{"types": ["battleship"], "min": 0, "max": 9},
              {"types": ["battleship"], "min": 0, "max": 9}]
    with pytest.raises(SchemaError, match="type_limits"):
        scenario(tmp_path, type_limits=[limits, limits])


def test_library_has_two_classes_of_each_type():
    types = [c.type for c in load_classes(DATA / "classes").values()]
    for t in ("destroyer", "light_cruiser", "heavy_cruiser", "battlecruiser", "battleship"):
        assert types.count(t) == 2


def test_every_library_figure_has_a_source_or_is_marked_estimate():
    for path in sorted((DATA / "classes").glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        sources = data.pop("sources")
        data.pop("type")
        for field in data:
            note = sources.get(field, "")
            assert note.startswith("http") or note.startswith("estimate:"), f"{path.name}: {field}"


def test_the_five_scenarios_load():
    classes = load_classes(DATA / "classes")
    loaded = {p.stem: load_scenario(p, classes) for p in (DATA / "scenarios").glob("*.yaml")}
    assert {k: v.ships_per_side for k, v in loaded.items()} == {
        "destroyer_duel": (1, 1), "flotilla_action": (5, 5), "scouting_screen": (10, 10),
        "battle_line": (5, 15), "fleet_action": (50, 50),
    }
    assert [k for k, v in loaded.items() if not v.mirrored] == ["battle_line"]


def test_torpedo_settings_defaults_lookup_and_interpolate():
    assert N_GUN_GROUPS == 2 and N_WEAPON_GROUPS == 3
    assert TORPEDO_CAPACITY == 2 * TORPEDO_CAPACITY_PER_SIDE == 1024
    assert default_torpedo_speed_mps(18.0) == pytest.approx(20.0)
    assert default_torpedo_speed_mps(21.0) == pytest.approx(21.5)
    assert default_torpedo_speed_mps(24.0) == pytest.approx(25.0)
    assert default_torpedo_speed_mps(19.5) == pytest.approx(20.75)
    assert default_torpedo_speed_mps(12.0) == pytest.approx(20.0)   # clamped low
    assert default_torpedo_speed_mps(30.0) == pytest.approx(25.0)   # clamped high
    assert default_torpedo_warhead_hp(18.0) < default_torpedo_warhead_hp(21.0) < default_torpedo_warhead_hp(24.0)
    assert default_torpedo_spot_range_m(21.0) == pytest.approx(1500.0)
    assert default_torpedo_spread_deg(21.0) == pytest.approx(6.0)


def test_load_torpedo_optional_overrides(tmp_path):
    ship = _combat_class(tmp_path, weapons=[{
        "group": "torpedo", "calibre_in": 21.0, "barrels": 5,
        "rounds_per_minute": 1, "max_range_m": 11000,
        "firing_arc_deg": [[-180, 180]], "ammunition": 10,
        "speed_kn": 45.0, "warhead_damage": 1800.0,
        "spot_range_m": 1000.0, "spread_deg": 8.0,
    }])
    w = ship.weapons[0]
    assert w.speed_mps == pytest.approx(45.0 * KNOT)
    assert w.warhead_damage == pytest.approx(1800.0)
    assert w.spot_range_m == pytest.approx(1000.0)
    assert w.spread_deg == pytest.approx(8.0)


def test_load_torpedo_without_overrides_defaults_none(tmp_path):
    ship = _combat_class(tmp_path, weapons=[{
        "group": "torpedo", "calibre_in": 21.0, "barrels": 5,
        "rounds_per_minute": 1, "max_range_m": 11000,
        "firing_arc_deg": [[-180, 180]], "ammunition": 10,
    }])
    w = ship.weapons[0]
    assert (w.speed_mps, w.warhead_damage, w.spot_range_m, w.spread_deg) == (None, None, None, None)


@pytest.mark.parametrize("group,extra,field", [
    ("main", {"speed_kn": 40}, "speed_kn"),
    ("secondary", {"warhead_damage": 500}, "warhead_damage"),
    ("torpedo", {"speed_kn": 0}, "speed_kn"),
    ("torpedo", {"speed_kn": 101}, "speed_kn"),
    ("torpedo", {"warhead_damage": 0}, "warhead_damage"),
    ("torpedo", {"spot_range_m": 0}, "spot_range_m"),
    ("torpedo", {"spot_range_m": 200_000}, "spot_range_m"),
    ("torpedo", {"spread_deg": -1}, "spread_deg"),
    ("torpedo", {"spread_deg": 61}, "spread_deg"),
])
def test_rejects_invalid_torpedo_override_fields(tmp_path, group, extra, field):
    mount = {"group": group, "calibre_in": 21.0, "barrels": 4,
             "rounds_per_minute": 1, "max_range_m": 10000,
             "firing_arc_deg": [[-180, 180]], "ammunition": 8, **extra}
    with pytest.raises(SchemaError, match=field):
        _combat_class(tmp_path, weapons=[mount])
