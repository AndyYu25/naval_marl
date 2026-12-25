from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import X0, Y0, blank, place
from navalsim.draw import compile_scenario, draw_battle
from navalsim.schema import WeaponMountData, load_classes, load_scenario
from navalsim.settings import (
    GROUP_TORPEDO, TORPEDO_CAPACITY, TORPEDO_CAPACITY_PER_SIDE,
    default_torpedo_speed_mps, default_torpedo_spot_range_m,
    default_torpedo_spread_deg, default_torpedo_warhead_hp,
)
from navalsim.state import MAX_SHIPS
from navalsim.torpedoes import (
    advance_torpedoes, compute_torpedo_visibility, empty_torpedo_pool,
    insert_torpedo_in_side, launch_torpedo_salvos, segment_obb_hit_u,
    solve_lead_angle, spread_headings_deg,
)

DATA = Path(__file__).parent.parent / "data"
CLASSES = load_classes(DATA / "classes")
K = jax.random.PRNGKey


def test_solve_lead_angle_stationary_crossing_head_on_and_edge_cases():
    h, ok = solve_lead_angle(jnp.array([0., 0.]), jnp.array([0., 1000.]), jnp.array([0., 0.]), 20.0)
    assert bool(ok) and float(h) == pytest.approx(0.0, abs=1e-3)

    # Perpendicular crossing: r=(0,1000), v=(10,0), s=20 -> intercept at 30 deg
    h, ok = solve_lead_angle(jnp.array([0., 0.]), jnp.array([0., 1000.]), jnp.array([10., 0.]), 20.0)
    assert bool(ok) and float(h) == pytest.approx(30.0, abs=1e-2)

    # Head-on equal speed (a == 0 linear case): r=(0,1000), v=(0,-20), s=20
    h, ok = solve_lead_angle(jnp.array([0., 0.]), jnp.array([0., 1000.]), jnp.array([0., -20.]), 20.0)
    assert bool(ok) and float(h) == pytest.approx(0.0, abs=1e-3)

    # Receding faster than torpedo: no solution, finite fallback to direct bearing
    h, ok = solve_lead_angle(jnp.array([0., 0.]), jnp.array([0., 1000.]), jnp.array([0., 30.]), 20.0)
    assert not bool(ok) and np.isfinite(float(h)) and float(h) == pytest.approx(0.0, abs=1e-3)


def test_spread_headings_wrap_across_north():
    s3 = np.asarray(spread_headings_deg(359.0, 3, 6.0, max_count=4))[:3]
    np.testing.assert_allclose(s3, [356.0, 359.0, 2.0], atol=1e-4)
    s1 = np.asarray(spread_headings_deg(42.0, 1, 6.0, max_count=4))[:1]
    np.testing.assert_allclose(s1, [42.0], atol=1e-4)
    s4 = np.asarray(spread_headings_deg(90.0, 4, 6.0, max_count=4))
    np.testing.assert_allclose(s4, [87.0, 89.0, 91.0, 93.0], atol=1e-4)


def test_segment_obb_hit_and_miss():
    hit, u = segment_obb_hit_u(jnp.array([-25., 0.]), jnp.array([25., 0.]),
                               jnp.array([0., 0.]), 0.0, 100.0, 12.0)
    assert bool(hit) and float(u) == pytest.approx(0.38, abs=1e-4)
    miss, u_m = segment_obb_hit_u(jnp.array([-25., 51.]), jnp.array([25., 51.]),
                                  jnp.array([0., 0.]), 0.0, 100.0, 12.0)
    assert not bool(miss) and not np.isfinite(float(u_m))


def test_segment_obb_degenerate_and_axis_aligned():
    # Zero-length inside vs outside
    h_in, u_in = segment_obb_hit_u(jnp.array([0., 0.]), jnp.array([0., 0.]),
                                   jnp.array([0., 0.]), 0.0, 100.0, 12.0)
    assert bool(h_in) and float(u_in) == pytest.approx(0.0)
    h_out, _ = segment_obb_hit_u(jnp.array([10., 0.]), jnp.array([10., 0.]),
                                 jnp.array([0., 0.]), 0.0, 100.0, 12.0)
    assert not bool(h_out)
    # Parallel to local y-axis inside beam vs outside beam
    h_par, u_par = segment_obb_hit_u(jnp.array([5., -100.]), jnp.array([5., 100.]),
                                     jnp.array([0., 0.]), 0.0, 100.0, 12.0)
    assert bool(h_par) and float(u_par) == pytest.approx(0.25, abs=1e-4)
    h_par_miss, _ = segment_obb_hit_u(jnp.array([7., -100.]), jnp.array([7., 100.]),
                                      jnp.array([0., 0.]), 0.0, 100.0, 12.0)
    assert not bool(h_par_miss)


def test_insert_torpedo_partitioned_per_side_and_overflow_safe():
    pool = empty_torpedo_pool(capacity=4)  # 2 per side
    for i in range(2):
        pool, ok = insert_torpedo_in_side(pool, 0, jnp.array([float(i), 0.]), jnp.array([1., 0.]),
                                          1000.0, 500.0, 100.0, 0)
        assert bool(ok)
    pool, overflow = insert_torpedo_in_side(pool, 0, jnp.array([9., 0.]), jnp.array([1., 0.]),
                                            1000.0, 500.0, 100.0, 0)
    assert not bool(overflow)
    # Side 1's partition is completely unaffected
    pool, ok1 = insert_torpedo_in_side(pool, 1, jnp.array([5., 5.]), jnp.array([-1., 0.]),
                                       1000.0, 500.0, 100.0, 50)
    assert bool(ok1)
    assert bool(pool.alive[0]) and bool(pool.alive[1]) and bool(pool.alive[2]) and not bool(pool.alive[3])


def test_torpedo_visibility_own_always_enemy_close_only():
    pool = empty_torpedo_pool(capacity=4)
    pool, _ = insert_torpedo_in_side(pool, 0, jnp.array([0., 1000.]), jnp.array([0., 10.]),
                                     5000.0, 1000.0, 1500.0, 0)
    pos = jnp.array([[0., 0.], [0., 2600.]])  # side 1 ship at 1600 m from torpedo
    vis_far = compute_torpedo_visibility(pool, pos, jnp.array([True, True]),
                                         jnp.array([False, False]), jnp.array([0, 1]))
    assert bool(vis_far[0, 0]) and not bool(vis_far[1, 0])
    pos_near = jnp.array([[0., 0.], [0., 2400.]])  # 1400 m <= 1500 m
    vis_near = compute_torpedo_visibility(pool, pos_near, jnp.array([True, True]),
                                          jnp.array([False, False]), jnp.array([0, 1]))
    assert bool(vis_near[0, 0]) and bool(vis_near[1, 0])


def _state_with_friendly_target(protection):
    state = place(blank(), 0)
    state = place(state, 1, y=Y0 + 1000.0, alive=True, belt_in=30.0, deck_in=30.0)
    state = state._replace(
        max_hitpoints=state.max_hitpoints.at[1].set(1000.0),
        torpedo_protection=state.torpedo_protection.at[1].set(protection),
    )
    pool, inserted = insert_torpedo_in_side(
        state.torpedoes, 0, jnp.array([X0, Y0 + 920.0]), jnp.array([0.0, 20.0]),
        5000.0, 1000.0, 1500.0, 0,
    )
    assert bool(inserted)
    return state._replace(torpedoes=pool)


@pytest.mark.parametrize("protection", [0.0, 0.5, 1.0])
def test_advance_torpedoes_hits_friendly_and_respects_protection(protection):
    state = _state_with_friendly_target(protection)
    after, hits = advance_torpedoes(state, 2.0)
    assert int(hits) == 1
    assert float(after.health[1]) == pytest.approx(protection)
    assert float(after.health[0]) == pytest.approx(1.0)
    assert not bool(after.torpedoes.alive[0])


def test_moving_destroyer_firing_ahead_does_not_self_hit_and_clears_shooter():
    state = place(blank(), 0, x=X0, y=Y0, heading=0.0, speed=18.8,
                  length_m=114.8, beam_m=12.0)
    state = state._replace(max_hitpoints=state.max_hitpoints.at[0].set(1270.0))
    pool, inserted = insert_torpedo_in_side(
        state.torpedoes, 0, jnp.array([X0, Y0]), jnp.array([0.0, 21.5]),
        11000.0, 1400.0, 1500.0, 0,
    )
    assert bool(inserted)
    state = state._replace(torpedoes=pool)
    cleared_at = None
    for step in range(1, 16):
        ship_y = Y0 + 18.8 * 2.0 * step
        state = state._replace(pos=state.pos.at[0].set(jnp.array([X0, ship_y])))
        state, hits = advance_torpedoes(state, 2.0)
        assert int(hits) == 0
        assert float(state.health[0]) == pytest.approx(1.0)
        assert bool(state.torpedoes.alive[0])
        if bool(state.torpedoes.cleared_shooter[0]) and cleared_at is None:
            cleared_at = step
    assert cleared_at == 11


def test_torpedo_expires_by_range_and_map_edge():
    base = place(blank(), 0)
    pool, _ = insert_torpedo_in_side(
        base.torpedoes, 0, jnp.array([X0, Y0 + 500.0]), jnp.array([0.0, 20.0]),
        30.0, 500.0, 100.0, 0,
    )
    after, hits = advance_torpedoes(base._replace(torpedoes=pool), 2.0)
    assert not bool(after.torpedoes.alive[0])
    assert int(hits) == 0

    base2 = place(blank(), 0)
    pool2, _ = insert_torpedo_in_side(
        base2.torpedoes, 0, jnp.array([X0, 100.0]), jnp.array([0.0, -60.0]),
        5000.0, 500.0, 100.0, 0,
    )
    after2, _ = advance_torpedoes(base2._replace(torpedoes=pool2), 2.0)
    assert not bool(after2.torpedoes.alive[0])

    base3 = place(blank(), 0)
    pool3, _ = insert_torpedo_in_side(
        base3.torpedoes, 0, jnp.array([X0, Y0 + 500.0]), jnp.array([0.0, 20.0]),
        500.0, 500.0, 100.0, 0,
    )
    after3, _ = advance_torpedoes(base3._replace(torpedoes=pool3), 2.0)
    assert bool(after3.torpedoes.alive[0])
    assert float(after3.torpedoes.pos[0, 1]) == pytest.approx(Y0 + 540.0)
    assert float(after3.torpedoes.remaining_range_m[0]) == pytest.approx(460.0)


def test_sunk_ship_neither_blocks_nor_launches():
    state = place(blank(), 51, y=Y0 + 960.0, alive=False)
    state = place(state, 50, y=Y0 + 1100.0, alive=True)
    state = state._replace(max_hitpoints=state.max_hitpoints.at[50].set(1000.0))
    pool, inserted = insert_torpedo_in_side(
        state.torpedoes, 0, jnp.array([X0, Y0 + 900.0]), jnp.array([0.0, 20.0]),
        5000.0, 1500.0, 1500.0, 0,
    )
    assert bool(inserted)
    state = state._replace(torpedoes=pool)
    hit_step = None
    for step in range(1, 6):
        state, hits = advance_torpedoes(state, 2.0)
        assert float(state.health[51]) == 0.0 and not bool(state.alive[51])
        if int(hits) > 0:
            hit_step = step
            break
        assert bool(state.torpedoes.alive[0])
    assert hit_step == 4
    assert float(state.health[50]) == 0.0 and not bool(state.alive[50])

    duel_state, arrays = _torpedo_duel_setup(ammo=2)
    sunk = duel_state._replace(
        alive=duel_state.alive.at[0].set(False),
        health=duel_state.health.at[0].set(0.0),
    )
    ammo_before = np.asarray(sunk.mount_ammo)
    resolved = jnp.full(MAX_SHIPS, -1, jnp.int32).at[0].set(50)
    after, launched = launch_torpedo_salvos(sunk, arrays, resolved, 0.0)
    assert int(launched) == 0
    np.testing.assert_array_equal(np.asarray(after.mount_ammo), ammo_before)
    assert not bool(after.torpedoes.alive.any())


def _torpedo_duel_setup(ammo=2, speed_mps=None, warhead_damage=None,
                        spot_range_m=None, spread_deg=None, barrels=5,
                        max_range_m=11000.0, arc=((-180.0, 180.0),)):
    mount = WeaponMountData(
        "torpedo", 21.0, barrels, 1.0, max_range_m, arc, ammo,
        speed_mps=speed_mps, warhead_damage=warhead_damage,
        spot_range_m=spot_range_m, spread_deg=spread_deg,
    )
    custom = dict(CLASSES)
    for name in ("fletcher", "kagero"):
        custom[name] = replace(CLASSES[name], weapons=(mount,))
    scenario = replace(
        load_scenario(DATA / "scenarios" / "destroyer_duel.yaml", custom),
        start_kinds=("opposed",), night_share=0.0,
    )
    arrays = compile_scenario(scenario, custom)
    state = draw_battle(K(0), arrays)
    pos = state.pos.at[0].set(jnp.array([X0, Y0])).at[50].set(jnp.array([X0, Y0 + 1000.0]))
    heading = state.heading_deg.at[0].set(0.0).at[50].set(90.0)
    speed = jnp.zeros(MAX_SHIPS).at[50].set(10.0)
    return state._replace(pos=pos, heading_deg=heading, speed=speed), arrays


def test_torpedo_partial_ammo_clamps_to_zero():
    state, arrays = _torpedo_duel_setup(ammo=2, speed_mps=20.0)
    torp_idx = int(jnp.argmax(state.mount_group[0] == GROUP_TORPEDO))
    assert int(state.mount_ammo[0, torp_idx]) == 2
    resolved = jnp.full(MAX_SHIPS, -1, jnp.int32).at[0].set(50)
    after, launched = launch_torpedo_salvos(state, arrays, resolved, 0.0)
    assert int(launched) == 2
    assert int(after.mount_ammo[0, torp_idx]) == 0
    assert int(after.torpedoes.alive.sum()) == 2
    headings = jnp.degrees(jnp.arctan2(after.torpedoes.vel[:2, 0],
                                       after.torpedoes.vel[:2, 1])) % 360.0
    np.testing.assert_allclose(np.asarray(headings), [27.0, 33.0], atol=1e-3)
    assert float(after.mount_ready_at_s[0, torp_idx]) == pytest.approx(60.0)
    assert int(after.torpedoes.torp_id[0]) == 0 and int(after.torpedoes.torp_id[1]) == 1
    assert int(after.torpedoes.next_id) == 2

    state1, arrays1 = _torpedo_duel_setup(ammo=1, speed_mps=20.0)
    after1, launched1 = launch_torpedo_salvos(state1, arrays1, resolved, 0.0)
    assert int(launched1) == 1
    assert int(after1.mount_ammo[0, torp_idx]) == 0
    assert int(after1.torpedoes.alive.sum()) == 1
    heading = jnp.degrees(jnp.arctan2(after1.torpedoes.vel[0, 0],
                                      after1.torpedoes.vel[0, 1])) % 360.0
    assert float(heading) == pytest.approx(30.0, abs=1e-3)

    state2, arrays2 = _torpedo_duel_setup(ammo=2, speed_mps=20.0)
    state2 = state2._replace(health=state2.health.at[0].set(0.5))
    after2, launched2 = launch_torpedo_salvos(state2, arrays2, resolved, 10.0)
    assert int(launched2) == 2
    assert float(after2.mount_ready_at_s[0, torp_idx]) == pytest.approx(10.0 + 60.0 / 0.7)


def test_compile_scenario_packs_torpedo_mounts_and_defaults():
    scenario = load_scenario(DATA / "scenarios" / "destroyer_duel.yaml", CLASSES)
    arrays = compile_scenario(scenario, CLASSES)
    names = sorted(CLASSES)
    idx = names.index("fletcher")
    present = np.asarray(arrays.mount_present[idx])
    group = np.asarray(arrays.mount_group[idx])
    torp_mounts = present & (group == GROUP_TORPEDO)
    assert int(torp_mounts.sum()) == 1
    m = int(np.flatnonzero(torp_mounts)[0])
    assert float(arrays.mount_torp_speed_mps[idx, m]) == pytest.approx(default_torpedo_speed_mps(21.0))
    assert float(arrays.mount_torp_warhead_hp[idx, m]) == pytest.approx(default_torpedo_warhead_hp(21.0))
    assert float(arrays.mount_torp_spot_range_m[idx, m]) == pytest.approx(default_torpedo_spot_range_m(21.0))
    assert float(arrays.mount_torp_spread_deg[idx, m]) == pytest.approx(default_torpedo_spread_deg(21.0))
    gun_mount = int(np.flatnonzero(present & (group == 0))[0])
    assert float(arrays.mount_torp_speed_mps[idx, gun_mount]) == 0.0


def test_launch_partition_overflow_does_not_consume_unlaunched_ammo():
    state, arrays = _torpedo_duel_setup(ammo=2, speed_mps=20.0)
    torp_idx = int(jnp.argmax(state.mount_group[0] == GROUP_TORPEDO))
    resolved = jnp.full(MAX_SHIPS, -1, jnp.int32).at[0].set(50)

    full = state._replace(torpedoes=state.torpedoes._replace(
        alive=state.torpedoes.alive.at[:TORPEDO_CAPACITY_PER_SIDE].set(True)))
    after_full, launched_full = launch_torpedo_salvos(full, arrays, resolved, 7.0)
    assert int(launched_full) == 0
    assert int(after_full.mount_ammo[0, torp_idx]) == 2
    assert float(after_full.mount_ready_at_s[0, torp_idx]) == pytest.approx(0.0)

    one_free = state._replace(torpedoes=state.torpedoes._replace(
        alive=state.torpedoes.alive.at[:TORPEDO_CAPACITY_PER_SIDE - 1].set(True)))
    after_partial, launched_partial = launch_torpedo_salvos(one_free, arrays, resolved, 7.0)
    assert int(launched_partial) == 1
    assert int(after_partial.mount_ammo[0, torp_idx]) == 1
    assert float(after_partial.mount_ready_at_s[0, torp_idx]) == pytest.approx(7.0 + 60.0)


def test_launch_rejects_unresolved_out_of_range_and_out_of_arc_targets():
    resolved = jnp.full(MAX_SHIPS, -1, jnp.int32).at[0].set(50)
    state, arrays = _torpedo_duel_setup(ammo=2, speed_mps=20.0)
    torp_idx = int(jnp.argmax(state.mount_group[0] == GROUP_TORPEDO))

    after_hold, launched_hold = launch_torpedo_salvos(
        state, arrays, jnp.full(MAX_SHIPS, -1, jnp.int32), 0.0)
    assert int(launched_hold) == 0
    assert int(after_hold.mount_ammo[0, torp_idx]) == 2

    far, far_arrays = _torpedo_duel_setup(ammo=2, speed_mps=20.0, max_range_m=500.0)
    after_far, launched_far = launch_torpedo_salvos(far, far_arrays, resolved, 0.0)
    assert int(launched_far) == 0
    assert int(after_far.mount_ammo[0, torp_idx]) == 2

    out_of_arc, arc_arrays = _torpedo_duel_setup(
        ammo=2, speed_mps=20.0, arc=((10.0, 20.0),))
    after_arc, launched_arc = launch_torpedo_salvos(out_of_arc, arc_arrays, resolved, 0.0)
    assert int(launched_arc) == 0
    assert int(after_arc.mount_ammo[0, torp_idx]) == 2


def test_launch_overflow_counts_dropped_torpedoes():
    state, arrays = _torpedo_duel_setup(ammo=2, speed_mps=20.0)
    resolved = jnp.full(MAX_SHIPS, -1, jnp.int32).at[0].set(50)
    full = state._replace(torpedoes=state.torpedoes._replace(
        alive=state.torpedoes.alive.at[:TORPEDO_CAPACITY_PER_SIDE].set(True)))
    after_full, launched_full = launch_torpedo_salvos(full, arrays, resolved, 0.0)
    assert int(launched_full) == 0
    assert int(after_full.dropped_torpedoes) == 2

    one_free = state._replace(torpedoes=state.torpedoes._replace(
        alive=state.torpedoes.alive.at[:TORPEDO_CAPACITY_PER_SIDE - 1].set(True)))
    after_partial, launched_partial = launch_torpedo_salvos(one_free, arrays, resolved, 0.0)
    assert int(launched_partial) == 1
    assert int(after_partial.dropped_torpedoes) == 1


def test_advance_picks_earliest_hit_and_accumulates_multiple_torpedoes():
    state = place(blank(), 0)
    state = place(state, 1, y=Y0 + 1000.0, torpedo_protection=0.25)
    state = place(state, 2, y=Y0 + 1150.0)
    state = state._replace(
        max_hitpoints=state.max_hitpoints.at[1].set(1000.0).at[2].set(1000.0),
        torpedo_protection=state.torpedo_protection.at[1].set(0.25).at[2].set(0.0),
    )
    pool = state.torpedoes
    for start_y in (920.0, 930.0, 1040.0):
        pool, inserted = insert_torpedo_in_side(
            pool, 0, jnp.array([X0, Y0 + start_y]), jnp.array([0.0, 20.0]),
            5000.0, 400.0, 100.0, 0)
        assert bool(inserted)
    state = state._replace(torpedoes=pool)
    after, hits = advance_torpedoes(state, 4.0)
    assert int(hits) == 3
    # Three 400 HP warheads at 0.25 protection: 900 HP total into ship 1 only.
    assert float(after.health[1]) == pytest.approx(0.1)
    assert float(after.health[2]) == pytest.approx(1.0)
    assert not bool(after.torpedoes.alive.any())
