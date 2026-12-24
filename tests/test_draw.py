from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dataclasses import replace

from navalsim.draw import compile_scenario, draw_battle
from navalsim.schema import load_classes, load_scenario, TypeLimit, TYPES
from navalsim.state import STAT

DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(DATA / "classes")
K = jax.random.PRNGKey
CAPITAL = (TYPES.index("battlecruiser"), TYPES.index("battleship"))


def scenario(name, **changes):
    return replace(load_scenario(DATA / "scenarios" / f"{name}.yaml", CLASSES), **changes)


def compiled(name, **changes):
    return compile_scenario(scenario(name, **changes), CLASSES)


def draws(arrays, n):
    keys = jax.vmap(K)(jnp.arange(n))
    return jax.jit(jax.vmap(lambda k: draw_battle(k, arrays)))(keys)


def side(state, s, field):
    values = np.asarray(getattr(state, field))[50 * s:50 * s + 50]
    return values[np.asarray(state.alive)[50 * s:50 * s + 50]]


def min_spacing(pos):
    gap = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    return gap[~np.eye(len(pos), dtype=bool)].min()


def test_same_key_same_battle():
    arrays = compiled("fleet_action")
    a, b = draw_battle(K(1), arrays), draw_battle(K(1), arrays)
    jax.tree_util.tree_map(np.testing.assert_array_equal, a, b)


def test_vmap_matches_single_draw():
    arrays = compiled("scouting_screen")
    batch = draws(arrays, 3)
    one = draw_battle(K(2), arrays)
    np.testing.assert_allclose(batch.pos[2], one.pos, atol=1.0)
    np.testing.assert_array_equal(batch.class_id[2], one.class_id)


def test_mirrored_is_point_reflection():
    s = draws(compiled("flotilla_action"), 50)
    n = 5
    np.testing.assert_allclose(s.pos[:, 50:50 + n], 150_000 - s.pos[:, :n], atol=0.1)
    np.testing.assert_array_equal(s.class_stats[:, 50:50 + n], s.class_stats[:, :n])
    turned = (s.heading_deg[:, :n] + 180) % 360
    np.testing.assert_allclose(s.heading_deg[:, 50:50 + n], turned, atol=0.01)


def test_every_seed_is_legal():
    batch = jax.device_get(draws(compiled("fleet_action"), 1000))
    for i in range(1000):
        pos = batch.pos[i][batch.alive[i]]
        assert len(pos) == 100
        assert pos.min() >= 0 and pos.max() <= 150_000
        assert min_spacing(pos) >= 400
        for s in (0, 1):
            assert np.isin(batch.type_id[i][50 * s:50 * s + 50], CAPITAL).sum() <= 12


def test_counts_and_exact_type_limits():
    batch = jax.device_get(draws(compiled("battle_line"), 200))
    for i in range(200):
        assert batch.alive[i][:50].sum() == 5 and batch.alive[i][50:].sum() == 15
        assert np.isin(batch.type_id[i][:5], CAPITAL).all()
        screen = [TYPES[t] for t in batch.type_id[i][50:65]]
        assert screen.count("destroyer") == 12
        assert sum(t.endswith("cruiser") for t in screen) == 3


def test_fleets_vary_between_seeds():
    batch = draws(compiled("scouting_screen"), 20)
    assert len({tuple(np.asarray(row[:10])) for row in batch.class_id}) > 10


def test_unused_slots_are_zero():
    s = draw_battle(K(0), compiled("destroyer_duel"))
    empty = ~np.asarray(s.alive)
    assert empty.sum() == 98
    for field in (s.pos, s.speed, s.heading_deg, s.class_stats, s.health):
        assert not np.asarray(field)[empty].any()
    np.testing.assert_array_equal(s.side, [0] * 50 + [1] * 50)


def test_opposed_fleets_face_each_other_40_to_60_km():
    batch = jax.device_get(draws(compiled("flotilla_action", start_kinds=("opposed",)), 100))
    for i in range(100):
        a = batch.pos[i][:5].mean(axis=0)
        b = batch.pos[i][50:55].mean(axis=0)
        assert 39_999 <= np.linalg.norm(b - a) <= 60_001
        bearing = np.degrees(np.arctan2(*(b - a))) % 360
        off = (batch.heading_deg[i][0] - bearing + 180) % 360 - 180
        assert abs(off) < 0.1


def test_meeting_starts_range_down_to_half_the_minimum():
    batch = jax.device_get(draws(compiled("destroyer_duel", start_kinds=("meeting",)), 300))
    gaps = np.linalg.norm(batch.pos[:, 50] - batch.pos[:, 0], axis=-1)
    assert gaps.min() >= 19_999 and gaps.max() <= 60_001
    assert gaps.min() < 30_000


@pytest.mark.parametrize("formation", ["line_ahead", "line_abreast", "wedge"])
def test_formation_keeps_500_m_spacing(formation):
    s = draw_battle(K(3), compiled("flotilla_action", formations=(formation,)))
    assert min_spacing(side(s, 0, "pos")) == pytest.approx(500, abs=1)


def test_close_large_fleets_are_pushed_apart():
    arrays = compiled("fleet_action", distance_m=(2_000.0, 3_000.0), formations=("line_abreast",))
    batch = jax.device_get(draws(arrays, 100))
    for i in range(100):
        assert min_spacing(batch.pos[i]) >= 400


def test_start_speed_is_two_thirds_of_slowest():
    s = draw_battle(K(4), compiled("scouting_screen"))
    stats = side(s, 0, "class_stats")
    np.testing.assert_allclose(side(s, 0, "speed"), stats[:, STAT["speed_ahead_mps"]].min() * 2 / 3, rtol=1e-6)


@pytest.mark.parametrize("share,expected", [(0.0, False), (1.0, True)])
def test_night_share(share, expected):
    batch = draws(compiled("destroyer_duel", night_share=share), 20)
    assert (np.asarray(batch.night) == expected).all()
