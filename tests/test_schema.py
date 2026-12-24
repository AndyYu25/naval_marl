from pathlib import Path

import pytest
import yaml

from navalsim.schema import KNOT, SchemaError, load_classes, load_scenario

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
