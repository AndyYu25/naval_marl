import jax
import jax.numpy as jnp
import numpy as np
import pytest

from helpers import X0, Y0, blank, place
from navalsim.combat import (
    MountState,
    WeaponMount,
    empty_impact_queue,
    enqueue_hits,
    fire_mount,
    hit_probability,
    penetration_at,
    resolve_due_impacts,
    resolve_impacts,
    select_target_shortcut,
    salvo_hits,
    schedule_impact,
    shell_flight_time_s,
    deck_hit_probability,
)


def mount(**changes):
    base = WeaponMount("main", 8.0, 8, 2.0, 20_000.0, ((-180.0, 180.0),), 100)
    return base._replace(**changes)


def test_mount_requires_own_sighting_and_legal_target():
    weapon, state = mount(), MountState(100, 0.0)
    denied = fire_mount(weapon, state, now_s=0, distance_m=10_000, target_bearing_deg=0,
                        ship_heading_deg=0, sees_target=False, shooter_side=0, target_side=1,
                        target_active=True)
    assert not denied.fired and denied.state == state
    friendly = fire_mount(weapon, state, 0, 10_000, 0, 0, True, 0, 0, True)
    assert not friendly.fired and friendly.state == state
    sunk = fire_mount(weapon, state, 0, 10_000, 0, 0, True, 0, 1, False)
    assert not sunk.fired and sunk.state == state


def test_mount_checks_range_arc_reload_and_ammunition():
    weapon, state = mount(firing_arc_deg=((-10.0, 10.0),)), MountState(1, 0.0)
    shot = fire_mount(weapon, state, 0, 20_000, 0, 0, True, 0, 1, True)
    assert shot.fired and shot.state.ammunition == 0
    assert not fire_mount(weapon, shot.state, 20, 10_000, 0, 0, True, 0, 1, True).fired
    assert not fire_mount(weapon, state, 0, 20_001, 0, 0, True, 0, 1, True).fired
    assert not fire_mount(weapon, state, 0, 10_000, 20, 0, True, 0, 1, True).fired


def test_mount_accepts_separate_firing_sectors_and_rejects_the_gap():
    weapon = mount(firing_arc_deg=((-10.0, 10.0), (80.0, 100.0)))
    state = MountState(3, 0.0)
    def fire_at(bearing):
        return fire_mount(weapon, state, 0, 10_000, bearing, 0, True, 0, 1, True)

    assert fire_at(0).fired
    assert fire_at(90).fired
    assert not fire_at(45).fired


def test_mount_arc_wraps_across_signed_180_degree_boundary():
    weapon = mount(firing_arc_deg=((170.0, -170.0),))
    state = MountState(8, 0.0)
    for bearing in (-180.0, 175.0, -175.0):
        assert fire_mount(weapon, state, 0, 10_000, bearing, 0, True, 0, 1, True).fired
    assert not fire_mount(weapon, state, 0, 10_000, 0.0, 0, True, 0, 1, True).fired


def test_mount_reloads_at_rounds_per_minute_interval():
    weapon = mount(rounds_per_minute=2.0, barrels=2)
    first = fire_mount(weapon, MountState(10, 0), 0, 1000, 0, 0, True, 0, 1, True)
    assert first.fired and first.state.ready_at_s == 30
    assert first.state.ammunition == 9
    assert not fire_mount(weapon, first.state, 29.9, 1000, 0, 0, True, 0, 1, True).fired
    second = fire_mount(weapon, first.state, 30, 1000, 0, 0, True, 0, 1, True)
    assert second.fired


def test_mount_ammunition_is_tracked_per_barrel():
    weapon = mount(barrels=3)
    shot = fire_mount(weapon, MountState(2, 0), 0, 1000, 0, 0, True, 0, 1, True)
    assert shot.fired
    assert shot.state.ammunition == 1


def test_independent_weapon_groups_can_fire_at_different_targets():
    main, secondary = mount(group="main"), mount(group="secondary")
    state_main, state_secondary = MountState(1, 0), MountState(1, 0)
    fired_main = fire_mount(main, state_main, 0, 1000, 0, 0, True, 0, 1, True)
    fired_secondary = fire_mount(secondary, state_secondary, 0, 1000, 90, 0, True, 0, 1, True)
    assert fired_main.fired and fired_secondary.fired
    assert fired_main.state.ammunition == fired_secondary.state.ammunition == 0


def test_hit_probability_falls_with_range_and_darkness():
    near = hit_probability(1000, 20_000, night=False)
    far = hit_probability(15_000, 20_000, night=False)
    dark = hit_probability(1000, 20_000, night=True)
    assert 0 <= far < near <= 1
    assert dark < near


def test_training_multiplier_is_three_by_default_and_capped():
    base = hit_probability(5000, 20_000, training_multiplier=1)
    training = hit_probability(5000, 20_000)
    assert training == pytest.approx(min(1, 3 * base))
    assert hit_probability(1, 20_000, training_multiplier=9) <= 1


def test_same_key_salvos_are_reproducible_and_rate_matches_probability():
    keys = jax.random.split(jax.random.PRNGKey(4), 20_000)
    outcomes = jax.vmap(salvo_hits, in_axes=(0, None))(keys, 0.25)
    again = jax.vmap(salvo_hits, in_axes=(0, None))(keys, 0.25)
    np.testing.assert_array_equal(outcomes, again)
    assert float(outcomes.mean()) == pytest.approx(0.25, abs=0.02)


def test_shell_flight_time_uses_configured_velocity():
    assert shell_flight_time_s(16_000, shell_speed_mps=800) == pytest.approx(20)


def test_hit_probability_responds_to_geometry_and_condition():
    baseline = hit_probability(5000, 20_000, fire_control_quality=1, target_length_m=100,
                               target_beam_m=12, target_aspect_deg=90, target_speed_mps=0,
                               shooter_health=1, held_target_s=0, training_multiplier=1)
    better_control = hit_probability(5000, 20_000, fire_control_quality=1.2, training_multiplier=1)
    faster_target = hit_probability(5000, 20_000, target_speed_mps=30, training_multiplier=1)
    damaged_shooter = hit_probability(5000, 20_000, shooter_health=0.4, training_multiplier=1)
    tracked = hit_probability(5000, 20_000, held_target_s=60, training_multiplier=1)
    assert better_control > baseline > faster_target
    assert damaged_shooter < baseline < tracked


def test_target_size_and_aspect_change_hit_probability():
    kwargs = {"training_multiplier": 1.0}
    small = hit_probability(5000, 20_000, target_length_m=50, target_beam_m=8,
                            target_aspect_deg=0, **kwargs)
    large = hit_probability(5000, 20_000, target_length_m=200, target_beam_m=25,
                            target_aspect_deg=0, **kwargs)
    broadside = hit_probability(5000, 20_000, target_length_m=50, target_beam_m=8,
                                target_aspect_deg=90, **kwargs)
    assert large > small and broadside > small


def test_deck_hit_share_rises_with_range():
    assert deck_hit_probability(1000, 20_000) < deck_hit_probability(15_000, 20_000)
    assert 0 <= deck_hit_probability(1000, 20_000) <= 1
    assert 0 <= deck_hit_probability(15_000, 20_000) <= 1


def test_penetration_table_interpolates_by_range():
    assert penetration_at(5000, [0, 10_000], [12, 8]) == pytest.approx(10)
    assert penetration_at(20_000, [0, 10_000], [12, 8]) == pytest.approx(8)


def test_shell_damage_is_applied_only_when_impact_arrives():
    queue = empty_impact_queue(4)
    queue = schedule_impact(queue, target=2, damage_hp=20, arrival_time_s=10)
    health = jnp.ones(4)
    queue, health = resolve_impacts(queue, 9.9, health, jnp.full(4, 100.0))
    assert float(health[2]) == 1.0
    queue, health = resolve_impacts(queue, 10.0, health, jnp.full(4, 100.0))
    assert float(health[2]) == pytest.approx(0.8)
    assert not bool(queue.pending.any())


def test_multiple_impacts_accumulate_once_across_step_boundary():
    queue = empty_impact_queue(4)
    queue = schedule_impact(queue, 1, 10, 20)
    queue = schedule_impact(queue, 1, 15, 20)
    health = jnp.ones(3)
    queue, health = resolve_impacts(queue, 19.9, health, jnp.full(3, 100.0))
    assert float(health[1]) == 1.0 and int(queue.pending.sum()) == 2
    queue, health = resolve_impacts(queue, 20.0, health, jnp.full(3, 100.0))
    assert float(health[1]) == pytest.approx(0.75)
    assert int(queue.pending.sum()) == 0


def test_combat_helpers_run_under_jit_and_vmap():
    compiled = jax.jit(lambda key, p: salvo_hits(key, p))
    keys = jax.random.split(jax.random.PRNGKey(9), 8)
    batch = jax.jit(jax.vmap(salvo_hits, in_axes=(0, None)))(keys, 0.5)
    scalar = jnp.stack([compiled(key, 0.5) for key in keys])
    np.testing.assert_array_equal(batch, scalar)


def _queued_state(target=50, damage_hp=500.0, arrival_time_s=10.0, shooter=0):
    state = place(blank(), 0)
    state = place(state, target, y=Y0 + 5000.0)
    state = state._replace(max_hitpoints=state.max_hitpoints.at[target].set(1000.0))
    queue = schedule_impact(empty_impact_queue(8), target, damage_hp,
                            arrival_time_s, shooter=shooter)
    return state._replace(impacts=queue)


def _schedule_one_by_one(queue, hit, target, damage_hp, arrival_s, shooter):
    arrays = [np.asarray(x).reshape(-1) for x in (hit, target, damage_hp, arrival_s, shooter)]
    for h, t, d, a, s in zip(*arrays):
        if h:
            queue = schedule_impact(queue, int(t), float(d), float(a), shooter=int(s))
    return queue


def test_enqueue_matches_sequential_scheduling():
    queue = empty_impact_queue(8)
    queue = schedule_impact(queue, target=0, damage_hp=5.0, arrival_time_s=0.5, shooter=7)
    queue = schedule_impact(queue, target=1, damage_hp=6.0, arrival_time_s=0.6)
    assert int(queue.shooter[1]) == -1
    hit = jnp.array([[False, True, False], [True, True, False]])
    target = jnp.array([[0, 2, 1], [3, 2, 1]])
    damage_hp = jnp.array([[0.0, 20.0, 0.0], [30.0, 40.0, 0.0]])
    arrival_s = jnp.array([[0.0, 1.5, 0.0], [2.5, 3.5, 0.0]])
    shooter = jnp.array([[0, 0, 0], [1, 1, 1]])
    args = (hit, target, damage_hp, arrival_s, shooter)
    got, dropped = enqueue_hits(queue, *args)
    want = _schedule_one_by_one(queue, *args)
    assert int(dropped) == 0
    jax.tree_util.tree_map(np.testing.assert_array_equal, got, want)


def test_full_queue_counts_drops():
    hit = jnp.array([[True, True, False], [True, True, True]])
    target = jnp.arange(6).reshape(2, 3)
    damage_hp = jnp.full((2, 3), 10.0)
    arrival_s = jnp.full((2, 3), 1.0)
    shooter = jnp.zeros((2, 3), jnp.int32)
    got, dropped = enqueue_hits(empty_impact_queue(2), hit, target, damage_hp,
                                arrival_s, shooter)
    assert int(dropped) == 3
    assert bool(got.pending.all())
    np.testing.assert_array_equal(np.asarray(got.target), [0, 1])
    np.testing.assert_array_equal(np.asarray(got.shooter), [0, 0])


def test_shells_in_flight_miss_a_withdrawn_ship():
    state = _queued_state(target=50, damage_hp=500.0, arrival_time_s=10.0)
    state = state._replace(withdrawn=state.withdrawn.at[50].set(True))
    after = resolve_due_impacts(state, 10.0)
    assert float(after.health[50]) == 1.0 and not bool(after.impacts.pending.any())


@pytest.mark.parametrize("range_m,low,high", [
    (9_000, .08, .14), (18_000, .03, .05), (27_000, .005, .02)])
def test_battleship_hit_rate_matches_calibration(range_m, low, high):
    p = hit_probability(range_m, 39_000, target_length_m=270, target_beam_m=33,
                        target_aspect_deg=90, target_speed_mps=0,
                        held_target_s=150, training_multiplier=1)
    assert low <= p <= high


def test_target_shortcuts_never_select_unseen_or_inactive_ships():
    seen = jnp.array([True, True, False, True])
    active = jnp.array([True, False, True, True])
    side = jnp.array([1, 1, 1, 0])
    target = select_target_shortcut("nearest", seen, active, side, jnp.array([1., 0., .1, .2]),
                                    jnp.array([10., 20., 30., 40.]), jnp.array([5., 1., 0., 2.]), 0)
    assert int(target) == 0
    assert int(select_target_shortcut("most_expensive", seen, active, side,
                                      jnp.array([1., 0., .1, .2]),
                                      jnp.array([10., 20., 30., 40.]),
                                      jnp.array([5., 1., 0., 2.]), 0)) == 0
