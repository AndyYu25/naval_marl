# Stage 3: Torpedoes and Hull Collisions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add moving, detectable, lead-angle torpedo spreads (friendly or foe hits, `torpedo_protection` scaling) and symmetric hull collisions (SAT OBB overlap, rising-edge latch) into `NavalEnv`, `observe`, and `replay`.

**Architecture:** Extend `NavalEnv` and `State` in place using two focused, JAX-native modules (`navalsim/torpedoes.py` and `navalsim/collisions.py`). Unify weapon groups across `settings.py`, `draw.py`, `state.py`, `combat.py`, `env.py`, and `observe.py` from 2 (`main`, `secondary`) to 3 (`main`, `secondary`, `torpedo`), while keeping `step_env` backward-compatible with 2-column `weapon_target` inputs (defaulting torpedoes to `TARGET_HOLD`). Partition `TorpedoPool` equally per side (`512` each, `1024` total) for strict side-swap symmetry.

**Tech Stack:** Python 3.11+, JAX, NumPy, PyYAML, pytest (interpreter per `docs/progress.md`: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe`).

**Spec:** [2026-12-24-stage-3-torpedoes-and-collisions-design.md](file:///c:/Users/hydra/Documents/naval_marl/docs/superpowers/specs/2026-12-24-stage-3-torpedoes-and-collisions-design.md)

## Global Constraints

- Sea: `150_000 x 150_000 m`. Decision step: `DECISION_S = 20`. Physics substep: `SUBSTEP_S = 2`.
- Fixed 100 ship slots (`MAX_PER_SIDE = 50`, `MAX_SHIPS = 100`); `MAX_MOUNTS = 8`.
- Do NOT edit the 10 existing `data/classes/*.yaml` files or create `data/torpedoes/`.
- Armor tables do NOT apply to torpedo or collision damage.
- Torpedoes hit any ship in their path (friend or foe), excluding only the shooter until `cleared_shooter` latches `True` on exiting the shooter's OBB.
- `TORPEDO_CAPACITY_PER_SIDE = 512`, `TORPEDO_CAPACITY = 1024`, `MAX_OBS_TORPEDOES = 64`.
- `Obs.torpedoes` ranks spotted enemy torpedoes ahead of friendly torpedoes (`min_dist + (1e9 if friendly else 0.0)`).
- Night gun-flash sighting (`fired_this_step` into `visible()`), rewards, scripted policies, MAPPO, and viewer UI polish are out of scope.
- `git` is not available in the shell environment; skip `git commit` steps and verify each task via `pytest`.

## Review Focus

1. **Zero-length segment or axis-aligned segment in slab intersection (`p0 == p1`, parallel to OBB axes):** must not produce NaN or division-by-zero false hits — pinned in Task 2 (`test_segment_obb_degenerate_and_axis_aligned`).
2. **Ammo smaller than tube count (`0 < mount_ammo < barrels`):** launches only `min(barrels, mount_ammo)` torpedoes, never pushes `mount_ammo` below zero, and single-torpedo salvo fires at exact lead angle — pinned in Task 3 (`test_torpedo_partial_ammo_clamps_to_zero`).
3. **Sunk or withdrawn ship during same substep:** cannot launch torpedoes, cannot block another ship's torpedo, and cannot trigger collisions; health stays clamped to `[0, 1]` — pinned in Task 3 (`test_sunk_ship_neither_blocks_nor_launches`) and Task 4 (`test_sunk_ship_does_not_collide`).
4. **Exact zero-distance overlapping ship centers (`dist == 0`) in `resolve_collisions`:** must not produce NaN closing speed or damage — pinned in Task 4 (`test_zero_distance_centers_stay_finite`).
5. **Empty torpedo pool in replays & legacy replay compatibility:** `frame_of` emits `"torpedoes": []` when none are active, and `read_replay` still loads Stage 1/2 replays lacking `"torpedoes"`; north wraparound (`0° / 360°`) in spread headings stays in `[0, 360)` — pinned in Task 2 (`test_spread_headings_wrap_across_north`) and Task 5 (`test_replay_frame_includes_torpedo_tracks_and_empty_list`).

## File Structure

| File | Action | Responsibility |
| --- | --- | --- |
| `navalsim/settings.py` | Modify | Weapon-group constants (3 groups), Stage 3 capacities, collision scale, calibre-keyed torpedo defaults |
| `navalsim/schema.py` | Modify | Optional torpedo-only YAML overrides on `WeaponMountData` (`speed_kn`, `warhead_damage`, `spot_range_m`, `spread_deg`) |
| `navalsim/torpedoes.py` | Create | `TorpedoPool`, lead-angle solver, spread headings, swept segment-vs-OBB hit test, partitioned insertion, visibility, `advance_torpedoes`, `launch_torpedo_salvos` |
| `navalsim/state.py` | Modify | Add `torpedo_protection`, `torpedoes`, `collision_active`; widen `held_target`/`held_target_s` to `N_WEAPON_GROUPS` |
| `navalsim/draw.py` | Modify | Pack all `WEAPON_GROUPS` into `mount_*`; add `mount_torp_*` arrays; initialize new `State` fields |
| `navalsim/combat.py` | Modify | Restrict `fire_substep` gun eligibility to `mount_group < N_GUN_GROUPS` while preserving target resolution for all 3 groups |
| `navalsim/collisions.py` | Create | SAT OBB overlap matrix and rising-edge symmetric `resolve_collisions(state)` |
| `navalsim/env.py` | Modify | Backward-compatible 2- or 3-col `weapon_target`; wire collisions, torpedo advance, and torpedo launches into substep scan |
| `navalsim/observe.py` | Modify | Widen `Obs.weapons` to `N_WEAPON_GROUPS`; add `Obs.torpedoes` ranked enemy-first |
| `navalsim/replay.py` | Modify | Add active `"torpedoes"` tracks list to `frame_of` (keeping `VERSION = 1`) |
| `tests/test_schema.py` | Modify | Tests for torpedo schema overrides, bounds, gun-mount rejection, and `settings.py` defaults |
| `tests/test_torpedoes.py` | Create | Unit & state-level tests for lead angle, spreads, OBB slab, friendly fire, `cleared_shooter`, protection, expiry, partition overflow, visibility |
| `tests/test_collisions.py` | Create | Unit tests for SAT OBB overlap, damage symmetry, zero closing speed, rising-edge latch, re-arming, sinking |
| `tests/test_stage2_integration.py` | Modify | Update 2 `Obs.weapons` shape assertions from `(..., 2, 2)` to `(..., 3, 2)` |
| `tests/test_stage3_integration.py` | Create | End-to-end `NavalEnv`, backward compat, `Obs.torpedoes` privacy/ranking, replays, `jit`/`vmap`, side-swap symmetry |

---

### Task 1: Settings defaults and optional torpedo schema overrides

**Files:**
- Modify: `navalsim/settings.py`
- Modify: `navalsim/schema.py:67-189`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces in `navalsim/settings.py`:
  - `GROUP_TORPEDO = 2`, `WEAPON_GROUPS = ("main", "secondary", "torpedo")`, `N_WEAPON_GROUPS = 3` (keeping `GROUP_MAIN = 0`, `GROUP_SECONDARY = 1`, `GUN_GROUPS`, `N_GUN_GROUPS` intact)
  - `TORPEDO_CAPACITY_PER_SIDE = 512`, `TORPEDO_CAPACITY = 2 * TORPEDO_CAPACITY_PER_SIDE`, `MAX_OBS_TORPEDOES = 64`, `COLLISION_DAMAGE_SCALE = 0.05`
  - `TORPEDO_SPEED_MPS_BY_CALIBRE = {18.0: 20.0, 21.0: 21.5, 24.0: 25.0}`
  - `TORPEDO_WARHEAD_HP_BY_CALIBRE = {18.0: 900.0, 21.0: 1400.0, 24.0: 2200.0}`
  - `TORPEDO_SPOT_RANGE_M_BY_CALIBRE = {18.0: 1200.0, 21.0: 1500.0, 24.0: 1800.0}`
  - `TORPEDO_SPREAD_DEG_BY_CALIBRE = {18.0: 6.0, 21.0: 6.0, 24.0: 6.0}`
  - `default_torpedo_speed_mps(calibre_in: float) -> float`
  - `default_torpedo_warhead_hp(calibre_in: float) -> float`
  - `default_torpedo_spot_range_m(calibre_in: float) -> float`
  - `default_torpedo_spread_deg(calibre_in: float) -> float`
- Produces in `navalsim/schema.py`:
  - `WeaponMountData` gains optional fields defaulting to `None`: `speed_mps: float | None = None`, `warhead_damage: float | None = None`, `spot_range_m: float | None = None`, `spread_deg: float | None = None`.

- [ ] **Step 1: Write failing tests in `tests/test_schema.py`**

```python
from navalsim.settings import (
    N_GUN_GROUPS, N_WEAPON_GROUPS, TORPEDO_CAPACITY, TORPEDO_CAPACITY_PER_SIDE,
    default_torpedo_speed_mps, default_torpedo_spot_range_m,
    default_torpedo_spread_deg, default_torpedo_warhead_hp,
)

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_schema.py -q`
Expected: FAIL (missing `GROUP_TORPEDO` / `default_torpedo_*` imports and unknown weapon keys).

- [ ] **Step 3: Implement settings constants/helpers in `navalsim/settings.py` and optional fields in `navalsim/schema.py`**

In `navalsim/settings.py`, add the constants and use a small helper `_interp_table(calibre_in, table)` built on `numpy.interp` (clamps ends automatically, exact on keys). In `navalsim/schema.py`, add the 4 optional fields with default `None` on `WeaponMountData`, allow `("speed_kn", "warhead_damage", "spot_range_m", "spread_deg")` as optional keys in `_load_weapon`, raise `SchemaError(field, ...)` if any is present on a non-torpedo mount, and validate bounds `(0, 100]`, `(0, inf)`, `(0, MAP_M]`, `[0, 60]`.

- [ ] **Step 4: Run `tests/test_schema.py` to verify it passes**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_schema.py -q`
Expected: PASS (all existing + new schema tests green).

---

### Task 2: Torpedo pool and pure geometry/physics primitives (`navalsim/torpedoes.py`)

**Files:**
- Create: `navalsim/torpedoes.py`
- Test: `tests/test_torpedoes.py`

**Interfaces:**
- Produces in `navalsim/torpedoes.py`:
  - `class TorpedoPool(NamedTuple)` with fields: `pos[cap, 2]`, `vel[cap, 2]`, `remaining_range_m[cap]`, `warhead_hp[cap]`, `spot_range_m[cap]`, `shooter[cap]` (int32), `side[cap]` (int32), `cleared_shooter[cap]` (bool), `torp_id[cap]` (int32), `alive[cap]` (bool), `next_id` (scalar int32).
  - `empty_torpedo_pool(capacity: int = TORPEDO_CAPACITY) -> TorpedoPool`
  - `solve_lead_angle(shooter_pos, target_pos, target_vel, torp_speed) -> (heading_deg, has_solution)`
  - `spread_headings_deg(center_deg, count, spread_deg, max_count) -> jax.Array` (shape `[max_count]`, normalized to `[0, 360)`, `0` offset when `count == 1`, evenly spaced across `[-spread_deg / 2, +spread_deg / 2]` for `count > 1`)
  - `segment_obb_hit_u(p0, p1, box_center, box_heading_deg, length_m, beam_m) -> (hit: bool, u: float32)` (exact slab test in local `(forward, starboard)` frame; handles `p0 == p1` and axis-aligned segments without NaN; `u = inf` on miss)
  - `insert_torpedo_in_side(pool, side, pos, vel, remaining_range_m, warhead_hp, spot_range_m, shooter) -> (TorpedoPool, inserted: bool)` (allocates only within `[side * per_side, (side + 1) * per_side)`, skips silently if full)
  - `compute_torpedo_visibility(pool, pos, alive, withdrawn, side) -> bool[2, cap]` (visible to side `s` if `pool.alive` and `(pool.side == s or min_dist_to_active_side_s <= pool.spot_range_m)`)

- [ ] **Step 1: Write failing unit tests in `tests/test_torpedoes.py`**

```python
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from navalsim.settings import TORPEDO_CAPACITY, TORPEDO_CAPACITY_PER_SIDE
from navalsim.torpedoes import (
    compute_torpedo_visibility, empty_torpedo_pool, insert_torpedo_in_side,
    segment_obb_hit_u, solve_lead_angle, spread_headings_deg,
)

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_torpedoes.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'navalsim.torpedoes'`.

- [ ] **Step 3: Implement `navalsim/torpedoes.py`**

Implement `TorpedoPool`, `empty_torpedo_pool`, `solve_lead_angle`, `spread_headings_deg`, `segment_obb_hit_u`, `insert_torpedo_in_side` (derive `per_side = pool.alive.shape[0] // 2` so unit tests with `capacity=4` work identically to `capacity=1024`), and `compute_torpedo_visibility`. Use branchless `jnp.where` throughout:
- In `segment_obb_hit_u`, handle `|d_axis| < 1e-9` by checking `|o_axis| <= half_extent` (setting slab interval `[0.0, 1.0]` if inside, `[1.0, 0.0]` if outside) so zero-length and axis-parallel segments never divide by zero.
- In `solve_lead_angle`, guard `|a| < 1e-6` with the linear root `-c / b` when `|b| > 1e-6`, else fallback bearing `degrees(atan2(r[0], r[1])) % 360`.

- [ ] **Step 4: Run `tests/test_torpedoes.py` to verify it passes**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_torpedoes.py -q`
Expected: PASS.

---

### Task 3: State, draw, combat gun-guard, and state-level torpedo advance/launch

**Files:**
- Modify: `navalsim/state.py`
- Modify: `navalsim/draw.py`
- Modify: `navalsim/combat.py:217-304`
- Modify: `navalsim/torpedoes.py` (append `advance_torpedoes` and `launch_torpedo_salvos`)
- Test: `tests/test_torpedoes.py`

**Interfaces:**
- Consumes: `TorpedoPool`, `empty_torpedo_pool`, `solve_lead_angle`, `spread_headings_deg`, `segment_obb_hit_u`, `insert_torpedo_in_side` from Task 2; `GROUP_TORPEDO`, `GUN_GROUPS`, `N_GUN_GROUPS`, `N_WEAPON_GROUPS`, `TORPEDO_CAPACITY`, `WEAPON_GROUPS`, `default_torpedo_*` from Task 1.
- Produces:
  - `State` gains `torpedo_protection: [ships]`, `torpedoes: TorpedoPool`, `collision_active: [ships, ships]` (bool). `State.held_target` and `State.held_target_s` have shape `[ships, N_WEAPON_GROUPS]`. `State.mount_group` stores `0=main, 1=secondary, 2=torpedo, -1=none`.
  - `ScenarioArrays` gains `mount_torp_speed_mps`, `mount_torp_warhead_hp`, `mount_torp_spot_range_m`, `mount_torp_spread_deg` (all `[classes, MAX_MOUNTS]` float32).
  - `advance_torpedoes(state: State, dt: float) -> (State, hits_count: int32)` in `navalsim/torpedoes.py`.
  - `launch_torpedo_salvos(state: State, arrays: ScenarioArrays, resolved_torp_targets: int32[ships], now_s: float) -> (State, launched_count: int32)` in `navalsim/torpedoes.py`.
  - `fire_substep(...)` in `navalsim/combat.py` updates `held_target` / `held_target_s` across all `N_WEAPON_GROUPS`, fires ONLY mounts with `0 <= mount_group < N_GUN_GROUPS`, and leaves `fired_this_step` strictly for gun fire.

- [ ] **Step 1: Write failing state-level tests in `tests/test_torpedoes.py`**

Add tests using `helpers.two_ships` / `helpers.place` (plus `compile_scenario` on a torpedo class fixture):
- `test_advance_torpedoes_hits_friendly_and_respects_protection`: place friendly ship in front of torpedo with `torpedo_protection = 0.0`, `0.5`, `1.0` and heavy `belt_in = 30.0`, `deck_in = 30.0`; verify damage is `warhead_hp * (1.0 - torpedo_protection)` exactly regardless of armor.
- `test_moving_destroyer_firing_ahead_does_not_self_hit_and_clears_shooter`: spawn a `fletcher`-length (`114.8 m`) ship moving north at `18.8 m/s` launching a `21.5 m/s` torpedo straight north at `t = 0`; advance 30 s in 2 s substeps; assert shooter health stays `1.0` throughout and `cleared_shooter` flips to `True` once the torpedo exits the bow.
- `test_torpedo_expires_by_range_and_map_edge`: assert torpedo deactivates when `remaining_range_m <= 0` and when leaving `[0, MAP_M]`.
- `test_sunk_ship_neither_blocks_nor_launches`: place a sunk ship (`alive=False`) between torpedo and live target; assert torpedo passes through and hits live target; assert sunk ship with ready torpedo mount does not launch or consume ammo.
- `test_torpedo_partial_ammo_clamps_to_zero`: mount with `barrels=5`, `mount_ammo=2` launches exactly 2 torpedoes and leaves `mount_ammo == 0`; mount with `barrels=5`, `mount_ammo=1` launches 1 torpedo at exact lead angle.
- `test_compile_scenario_packs_torpedo_mounts_and_defaults`: compile `destroyer_duel` with `data/classes/fletcher.yaml`; verify `mount_group` contains `GROUP_TORPEDO` (`2`) and `mount_torp_speed_mps` equals `default_torpedo_speed_mps(21.0)`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_torpedoes.py -q`
Expected: FAIL (missing `torpedo_protection`, `torpedoes`, `advance_torpedoes`, `launch_torpedo_salvos`).

- [ ] **Step 3: Update `navalsim/state.py`, `navalsim/draw.py`, `navalsim/combat.py`, and append `advance_torpedoes` + `launch_torpedo_salvos` to `navalsim/torpedoes.py`**

Key details:
- In `navalsim/state.py`: import `TorpedoPool, empty_torpedo_pool` from `navalsim.torpedoes`, `N_WEAPON_GROUPS, TORPEDO_CAPACITY` from `navalsim.settings`; update `State`, `empty_combat_fields()` (`held_target`/`held_target_s` shape `(MAX_SHIPS, N_WEAPON_GROUPS)`, `torpedo_protection=zeros`, `torpedoes=empty_torpedo_pool(TORPEDO_CAPACITY)`, `collision_active=jnp.zeros((MAX_SHIPS, MAX_SHIPS), bool)`).
- In `navalsim/draw.py`: pack `all_mounts = [m for m in cls.weapons if m.group in WEAPON_GROUPS]`, store `mount_group = WEAPON_GROUPS.index(mount.group)`, fill `mount_torp_*` for torpedo mounts using YAML override or `default_torpedo_*(mount.calibre_in)`, and populate `torpedo_protection`, `torpedoes`, `collision_active` in `draw_battle`.
- In `navalsim/combat.py`: in `fire_substep`, change `is_gun = state.mount_present & (state.mount_group >= 0) & (state.mount_group < N_GUN_GROUPS)` and use `is_gun` inside `eligible` so torpedo mounts are never fired as guns; `resolve_group_targets` broadcasts naturally over `N_WEAPON_GROUPS`.
- In `navalsim/torpedoes.py`:
  - `advance_torpedoes`: vectorize `segment_obb_hit_u` over `(torpedo, ship)`. Mask candidate ships to `active(state) & ~((j == shooter) & ~cleared_shooter)`. Pick earliest `u` (`argmin`). Accumulate `warhead_hp * (1.0 - state.torpedo_protection[tgt])` into per-ship damage array via `.at[tgt].add(...)`, apply via `apply_damage`, update `alive = alive & (health > 0)`. For surviving torpedoes (no hit, `remaining_range_m > 0`, `0 <= p1 <= MAP_M`), advance `pos = p1`, decrement `remaining_range_m`, and update `cleared_shooter = cleared_shooter | (~shooter_active) | (~shooter_obb_hit)`.
  - `launch_torpedo_salvos`: check `is_torp = on[:, None] & state.mount_present & (state.mount_group == GROUP_TORPEDO)` plus valid enemy target `resolved_torp_targets`, range `<= max_range`, arc check, `now_s >= mount_ready_at_s`, `mount_ammo > 0`. Compute `count = min(barrels, mount_ammo)` and `reload_s = 60.0 / (rpm * damage_multiplier(health))`. Loop over mounts with `lax.scan` (skipping ships with no eligible torpedo mount via `lax.cond` like `_enqueue_hits` in `combat.py`), compute `solve_lead_angle` + `spread_headings_deg`, and call `insert_torpedo_in_side` for each torpedo `k < count`.

- [ ] **Step 4: Run `tests/test_torpedoes.py`, `tests/test_draw.py`, `tests/test_combat.py` to verify they pass**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_torpedoes.py tests/test_draw.py tests/test_combat.py -q`
Expected: PASS.

---

### Task 4: Hull collisions module (`navalsim/collisions.py`)

**Files:**
- Create: `navalsim/collisions.py`
- Test: `tests/test_collisions.py`

**Interfaces:**
- Consumes: `State`, `STAT`, `active` from `navalsim/state.py`; `apply_damage` from `navalsim/damage.py`; `COLLISION_DAMAGE_SCALE` from `navalsim/settings.py`.
- Produces in `navalsim/collisions.py`:
  - `obb_overlap_matrix(pos, heading_deg, length_m, beam_m, on) -> bool[ships, ships]` (symmetric 2D SAT over the 4 hull axes with bounding-circle pre-filter `(L_i + L_j) / 2`)
  - `resolve_collisions(state: State) -> (State, collision_count: int32)` (rising-edge latch via `state.collision_active`, symmetric closing-speed × other-ship `displacement_t` × `COLLISION_DAMAGE_SCALE` damage, zero-distance finite guard, updates `health`, `alive`, `collision_active`)

- [ ] **Step 1: Write failing tests in `tests/test_collisions.py`**

Tests covering:
- `test_obb_overlap_head_on_broadside_and_parallel_near_miss`: head-on at 90 m (`length=100`) overlaps; parallel side-by-side at 13 m (`beam=12`) does NOT overlap; broadside crossing at 40 m overlaps; diagonal corner contact overlaps.
- `test_symmetric_damage_and_displacement_scaling`: equal ships colliding head-on (`speed=6` and `speed=4`, `closing=10 m/s`, `disp=2000`/`5000`) deal exact `0.05 * 10 * 5000 = 2500` HP to ship 0 and `0.05 * 10 * 2000 = 1000` HP to ship 1 (armor and `torpedo_protection` ignored).
- `test_zero_closing_speed_brush_deals_zero_damage`: overlapping ships with `speed=0` (or identical parallel velocity) trigger contact latch with `0.0` damage.
- `test_rising_edge_latch_prevents_repeat_damage_and_rearms`: second substep while still overlapping deals `0` additional damage; separating for one substep clears latch; re-colliding deals damage again.
- `test_zero_distance_centers_stay_finite`: two ships at identical `(x, y)` with nonzero speed produce finite damage and health (no NaN).
- `test_sunk_ship_does_not_collide` & `test_collision_can_sink_ship`: ship with `alive=False` produces no overlap/damage; lethal collision sets `health == 0.0` and `alive == False`.

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_collisions.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'navalsim.collisions'`.

- [ ] **Step 3: Implement `navalsim/collisions.py`**

Vectorize SAT over `[MAX_SHIPS, MAX_SHIPS]` with the 4 axes (`fwd_i`, `stbd_i`, `fwd_j`, `stbd_j`). Guard `n_ij = delta / jnp.maximum(dist, 1e-6)` and zero out `n_ij` when `dist < 1e-6` so `closing_mps` is `0.0` (finite, no NaN) for exact center-on-center overlaps. Compute `new_contact = overlap & ~state.collision_active` on `upper = (i < j)` so each colliding pair is counted once, add symmetric damage to both `i` and `j`, apply via `apply_damage(state.health, dmg, jnp.maximum(state.max_hitpoints, 1.0))`, set `alive = state.alive & (health > 0.0)`, and update `collision_active = overlap`.

- [ ] **Step 4: Run `tests/test_collisions.py` to verify it passes**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_collisions.py -q`
Expected: PASS.

---

### Task 5: Wire Stage 3 into `NavalEnv`, `observe`, `replay`, and integration tests

**Files:**
- Modify: `navalsim/env.py`
- Modify: `navalsim/observe.py`
- Modify: `navalsim/replay.py`
- Modify: `tests/test_stage2_integration.py:124-180` (2 `Obs.weapons` shape assertions: `(2, MAX_SHIPS, 3, 2)` and `(3, 2, MAX_SHIPS, 3, 2)`)
- Create: `tests/test_stage3_integration.py`

**Interfaces:**
- Consumes: `resolve_collisions` (Task 4), `advance_torpedoes`, `launch_torpedo_salvos`, `compute_torpedo_visibility` (Tasks 2–3).
- Produces:
  - `NavalEnv.step_env(key, state, actions)`: accepts `weapon_target` omitted, shape `[MAX_SHIPS, 2]` (pads col 2 with `TARGET_HOLD`), or shape `[MAX_SHIPS, 3]`; raises `ValueError` for other trailing dims. Returns `info` with `"fired"`, `"torpedoes_launched"`, `"torpedo_hits"`, `"collisions"`.
  - `Obs.weapons`: `[2, MAX_SHIPS, 3, 2]`.
  - `Obs.torpedoes`: `[2, MAX_OBS_TORPEDOES, 6]` with `(present, x / MAP_M, y / MAP_M, vx / 30.0, vy / 30.0, friendly)` ranked enemy-first by min distance to any active friendly ship.
  - `frame_of(state, meta, events=None)` adds `"torpedoes": [[id, side, x, y, heading_deg, speed_mps], ...]` (rounded to 1 decimal place, ordered by `torp_id`).

- [ ] **Step 1: Write failing integration tests in `tests/test_stage3_integration.py`**

Tests covering:
- `test_end_to_end_torpedo_duel_launches_travels_and_damages`: `destroyer_duel` at 6 km with `weapon_target[:, GROUP_TORPEDO] = TARGET_NEAREST` (guns held); verify `torpedoes_launched > 0`, torpedoes remain live across decision steps, and eventually `torpedo_hits > 0` reduces target health (guns never fire: `not info["fired"].any()`).
- `test_two_column_weapon_target_holds_torpedoes_and_rejects_bad_shape`: passing `[MAX_SHIPS, 2]` fires guns only (`torpedoes_launched == 0`); passing `[MAX_SHIPS, 4]` raises `ValueError`.
- `test_observe_weapons_three_groups_and_torpedoes_enemy_first_privacy`: verify `obs.weapons.shape == (2, MAX_SHIPS, 3, 2)` and hides enemy reload/ammo; place 70 live friendly torpedoes at distance 0 and 1 spotted enemy torpedo at 1000 m plus 1 unspotted enemy torpedo at 3000 m; verify the spotted enemy torpedo occupies row `0`, the unspotted enemy torpedo is absent, and total rows equal `MAX_OBS_TORPEDOES` (64).
- `test_replay_frame_includes_torpedo_tracks_and_empty_list`: verify `frame_of` has `"torpedoes": []` with empty pool and valid `[id, side, x, y, heading, speed]` entries after launch, round-tripped via `write_replay`/`read_replay`, and verify a synthetic legacy Stage 1/2 replay dict without `"torpedoes"` still loads cleanly.
- `test_stage3_runs_under_jit_and_vmap`: `flotilla_action` batched (`3` envs) with 3-col `weapon_target` firing all groups; finite health in `[0, 1]`, expected `obs.torpedoes` shape `(3, 2, 64, 6)` and `obs.weapons` shape `(3, 2, MAX_SHIPS, 3, 2)`.
- `test_mirrored_torpedo_duel_is_side_swap_symmetric`: equal classes launching torpedoes head-on from mirrored positions produce identical `health[0]` and `health[50]`, `torpedoes_launched`, and `torpedo_hits`.

- [ ] **Step 2: Run `tests/test_stage3_integration.py` to verify it fails**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest tests/test_stage3_integration.py -q`
Expected: FAIL (missing `Obs.torpedoes`, 2-group `Obs.weapons`, missing `"torpedoes"` in replay frames).

- [ ] **Step 3: Implement wiring in `navalsim/env.py`, `navalsim/observe.py`, `navalsim/replay.py` and update `tests/test_stage2_integration.py`**

- `navalsim/env.py`: normalize `weapon_target` (`None` → `[MAX_SHIPS, 3]` hold; `shape[-1] == 2` → concatenate `TARGET_HOLD` column; `shape[-1] == 3` → keep; else raise `ValueError`). Inside `substep`:
  1. `resolve_due_impacts(s, now_s)`
  2. `substep_move(s, heading, speed, SUBSTEP_S)`
  3. `s, col_n = resolve_collisions(s)`
  4. `s, hit_n = advance_torpedoes(s, float(SUBSTEP_S))`
  5. `sees = visible(s)`
  6. `s = fire_substep(sub_key, s, self.arrays, weapon_target, turning, sees, now_s, float(SUBSTEP_S), self.training_multiplier)`
  7. `s, launch_n = launch_torpedo_salvos(s, self.arrays, s.held_target[:, GROUP_TORPEDO], now_s)`
  Accumulate `launch_n`, `hit_n`, `col_n` across the scan and return them in `info`.
- `navalsim/observe.py`: loop `range(N_WEAPON_GROUPS)` for `Obs.weapons`; add `Obs.torpedoes` computed via `compute_torpedo_visibility`, ranking `score = jnp.where(vis, min_dist + jnp.where(friendly, 1e9, 0.0), jnp.inf)` and taking `jnp.argsort(score)[:MAX_OBS_TORPEDOES]` per side, zeroing rows where `~vis`.
- `navalsim/replay.py`: in `frame_of`, extract alive indices of `state.torpedoes`, sort by `torp_id`, and emit `"torpedoes": [[int(tid), int(side), x, y, hdg, spd], ...]` with positions, headings, and speeds rounded to 1 decimal place.
- `tests/test_stage2_integration.py`: update the two `obs.weapons.shape` assertions from `(..., 2, 2)` to `(..., 3, 2)`.

- [ ] **Step 4: Run the full test suite and benchmark smoke check**

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest -q`
Expected: PASS (all Stage 1, Stage 2, and Stage 3 tests pass, 0 failures).

Run: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m navalsim.bench --device cpu --batch-size 2 --warmup 1 --steps 5`
Expected: exit 0 with JSON throughput summary printed.

## Self-Review Check

- **Spec coverage:** Every section 1–10 of `2026-12-24-stage-3-torpedoes-and-collisions-design.md` maps to a task (1: settings & schema; 2–3: `torpedoes.py`, `state.py`, `draw.py`, `combat.py`; 4: `collisions.py`; 5: `env.py`, `observe.py`, `replay.py`, Stage 2 assertion update, Stage 3 integration tests).
- **Builder-review calls included:** `cleared_shooter` OBB-exit latch (Tasks 2–3), partitioned `TORPEDO_CAPACITY_PER_SIDE = 512` (Tasks 1–3), enemy-first `Obs.torpedoes` ranking (Task 5).
- **Type consistency:** `TorpedoPool`, `empty_torpedo_pool`, `solve_lead_angle`, `spread_headings_deg`, `segment_obb_hit_u`, `insert_torpedo_in_side`, `compute_torpedo_visibility`, `advance_torpedoes`, `launch_torpedo_salvos`, `obb_overlap_matrix`, `resolve_collisions` match identically across Tasks 2–5.
- **Review Focus:** All 5 edge-case tests are assigned directly in Tasks 2, 3, 4, and 5.
