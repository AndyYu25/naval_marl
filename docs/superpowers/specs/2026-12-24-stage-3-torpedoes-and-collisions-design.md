# Stage 3 Design: Torpedoes and Hull Collisions in `NavalEnv`

## Intent and Why

Stage 2 integrated gunnery, armor, and damage into [env.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/env.py), [state.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/state.py), [draw.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/draw.py), [combat.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/combat.py), [observe.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/observe.py), and [replay.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/replay.py). Six of the ten ship classes in `data/classes/` (`fletcher`, `invincible`, `kagero`, `leander`, `renown`, `takao`) already define `group: torpedo` mounts, and `ShipClass.torpedo_protection` is already parsed and compiled into `ScenarioArrays.class_torpedo_protection`, but both are currently unused.

Stage 3 implements the two remaining core physics mechanics from [2026-12-22-naval-marl-design.md](file:///c:/Users/hydra/Documents/naval_marl/docs/superpowers/specs/2026-12-22-naval-marl-design.md):
1. **Torpedoes** as live moving objects launched in lead-angle spreads that can be detected at close range, dodged, and hit any ship in their path (friend or foe), reduced by `torpedo_protection` rather than armor.
2. **Hull collisions** between overlapping ships, dealing symmetric damage scaled by closing speed and the other ship's `displacement_t`.

## Goals

- Add calibre-keyed starting defaults for torpedo speed, warhead damage, spotting range, and spread angle in [settings.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/settings.py), with optional per-mount YAML overrides in [schema.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/schema.py) (keeping all 10 existing `data/classes/*.yaml` files untouched).
- Add focused, pure JAX modules `navalsim/torpedoes.py` and `navalsim/collisions.py` with exact geometry, fixed array shapes, and full `jit`/`vmap` compatibility.
- Unify weapon groups across `settings.py`, `draw.py`, `state.py`, `env.py`, and `observe.py` from 2 (`main`, `secondary`) to 3 (`main`, `secondary`, `torpedo`), while keeping `NavalEnv.step_env` backward-compatible with 2-column `weapon_target` inputs (defaulting torpedoes to `TARGET_HOLD`).
- Expose close-range detected torpedoes via `Obs.torpedoes` and torpedo tube readiness via `Obs.weapons` (`[2, ships, 3, 2]`), with zero hidden-information leaks.
- Record live torpedo tracks and optional torpedo/collision events in [replay.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/replay.py) without re-simulating.
- Preserve strict side-swap symmetry and determinism.

## Non-Goals

- Editing historical figures in the 10 existing `data/classes/*.yaml` files or creating a separate `data/torpedoes/` directory.
- Night gun-flash sighting integration (`fired_this_step` into `visible()`).
- Rewards, scripted policies, or MAPPO training (Stage 4+).
- Viewer UI rendering updates for torpedo tracks and explosions (Stage 6).

## Anti-Goals (Failure Conditions)

- Precomputing torpedo hits at launch in `ImpactQueue` instead of simulating moving objects.
- Guns hitting friendlies, or torpedoes passing harmlessly through friendlies (outside launch clearance).
- Armor tables affecting torpedo or collision damage.
- Leaking undetected enemy torpedoes or enemy torpedo-tube reload/ammo into observations.
- Runaway repeated collision damage every 2 s substep while two hulls remain overlapped, or asymmetric damage between equal colliding ships.
- Breaking `jit`/`vmap` or existing Stage 1/2 movement and gunnery behavior.

## Constraints

- Python 3.11+, JAX, NumPy, PyYAML, pytest.
- Sea: `150_000 x 150_000 m`. Decision step: `DECISION_S = 20`. Physics substep: `SUBSTEP_S = 2`.
- Fixed 100 ship slots (`MAX_PER_SIDE = 50`, `MAX_SHIPS = 100`).
- Existing ship classes have at most 3 total weapon mounts (`main`, `secondary`, `torpedo` combined), well within `MAX_MOUNTS = 8`.
- `git` is not available in the shell environment, so commits are not performed automatically.

## Approaches Considered

| Approach | Summary | Trade-off | Decision |
|---|---|---|---|
| **1. In-place extension + `torpedoes.py` & `collisions.py`, unified 3-group weapons** | Keep one `NavalEnv` / `State`; add dedicated JAX modules for torpedoes and collisions; expand weapon groups to 3 (`main`, `secondary`, `torpedo`); accept both `[ships, 2]` and `[ships, 3]` `weapon_target`. | Updates `Obs.weapons` shape assertion in Stage 2 tests from `(..., 2, 2)` to `(..., 3, 2)` and adds fixed caps (`TORPEDO_CAPACITY_PER_SIDE`, `MAX_OBS_TORPEDOES`); delivers one clean simulator path matching the spec. | **Chosen** |
| **2. Parallel torpedo arrays** | Leave gun `mount_*` and `Obs.weapons` 2-group; add parallel `torpedo_target`, `torpedo_mount_*`, `Obs.torpedo_weapons`. | Avoids changing Stage 2 shape assertions, but duplicates targeting/arc/reload/ammo logic and complicates Stage 4's policy interface. | Rejected |
| **3. Precomputed `ImpactQueue` hits** | Solve torpedo intercept at launch and enqueue delayed damage like shells. | Minimal state, but violates spec requirements for moving, detectable, dodgeable torpedoes that hit anything in their path. | Rejected |

## Detailed Design

### 1. Settings & Starting Defaults (`navalsim/settings.py`)

Add weapon-group constants and keep Stage 2 gun constants intact:
- `GROUP_MAIN = 0`, `GROUP_SECONDARY = 1`, `GROUP_TORPEDO = 2`
- `WEAPON_GROUPS = ("main", "secondary", "torpedo")`
- `N_WEAPON_GROUPS = 3`
- Keep `GUN_GROUPS = ("main", "secondary")`, `N_GUN_GROUPS = 2` for callers that reference gun groups.

Add Stage 3 capacities and starting constants (clearly documented as starting defaults pending historical calibration):
- `TORPEDO_CAPACITY_PER_SIDE = 512` (fixed pool partition per side; side 0 uses `[0, 512)`, side 1 uses `[512, 1024)` so neither side can crowd out the other — *builder-review call*).
- `TORPEDO_CAPACITY = 2 * TORPEDO_CAPACITY_PER_SIDE` (`1024` total concurrent live torpedoes in `TorpedoPool`).
- `MAX_OBS_TORPEDOES = 64` (max visible torpedoes listed per viewing side in `Obs.torpedoes`).
- `COLLISION_DAMAGE_SCALE = 0.05` (HP damage per `(m/s) * metric_ton`; e.g., two 2,540 t destroyers colliding at 10 m/s take `0.05 * 10 * 2540 = 1270` HP — roughly fatal against default `1270` HP).
- `TORPEDO_SPEED_MPS_BY_CALIBRE = {18.0: 20.0, 21.0: 21.5, 24.0: 25.0}` (~39 / 42 / 49 kn).
- `TORPEDO_WARHEAD_HP_BY_CALIBRE = {18.0: 900.0, 21.0: 1400.0, 24.0: 2200.0}`.
- `TORPEDO_SPOT_RANGE_M_BY_CALIBRE = {18.0: 1200.0, 21.0: 1500.0, 24.0: 1800.0}`.
- `TORPEDO_SPREAD_DEG_BY_CALIBRE = {18.0: 6.0, 21.0: 6.0, 24.0: 6.0}` (full fan width centered on lead angle).
- `default_torpedo_speed_mps(calibre_in)`: exact lookup when present in table, else linear interpolation/clamping against table keys.
- `default_torpedo_warhead_hp(calibre_in)`: same lookup/interpolation pattern (monotonic in calibre).
- `default_torpedo_spot_range_m(calibre_in)`: same lookup/interpolation pattern.
- `default_torpedo_spread_deg(calibre_in)`: returns `6.0` (or table value).

### 2. Optional Schema Overrides (`navalsim/schema.py`)

Extend `WeaponMountData` with optional torpedo-only fields defaulting to `None`:
- `speed_mps: float | None = None` (YAML key `speed_kn`, converted with `KNOT`, validated `0 < speed_kn <= 100`).
- `warhead_damage: float | None = None` (validated `> 0`).
- `spot_range_m: float | None = None` (validated `0 < spot_range_m <= MAP_M`).
- `spread_deg: float | None = None` (validated `0 <= spread_deg <= 60`).

In `_load_weapon`:
- Keep all existing 7 fields required.
- Accept `speed_kn`, `warhead_damage`, `spot_range_m`, `spread_deg` as optional keys.
- Reject those 4 keys with `SchemaError` if supplied on a `main` or `secondary` mount.

Existing `data/classes/*.yaml` files require zero edits and remain fully valid.

### 3. Compiled Scenario Arrays (`navalsim/draw.py`)

Pack **all** mounts (`group in WEAPON_GROUPS`) into `ScenarioArrays.mount_*` (instead of filtering to `GUN_GROUPS`). Verify total mount count `<= MAX_MOUNTS`.

Add per-mount torpedo specification arrays to `ScenarioArrays` (zeroed for gun mounts):
- `mount_torp_speed_mps: [classes, MAX_MOUNTS]` (float32)
- `mount_torp_warhead_hp: [classes, MAX_MOUNTS]` (float32)
- `mount_torp_spot_range_m: [classes, MAX_MOUNTS]` (float32)
- `mount_torp_spread_deg: [classes, MAX_MOUNTS]` (float32)

Each uses the mount's YAML override when not `None`, otherwise the `settings.py` default for `mount.calibre_in`.

### 4. Persistent State (`navalsim/state.py`)

Add / widen fields in `State` (and `empty_combat_fields()`):
- `torpedo_protection: jax.Array` (`[ships]`, float32, copied from `arrays.class_torpedo_protection` in `draw_battle`, `0.0` for empty slots).
- `mount_group`: comment/values updated to `0=main, 1=secondary, 2=torpedo, -1=none`.
- `held_target`: widened to `[ships, N_WEAPON_GROUPS]` (int32, filled with `TARGET_HOLD`).
- `held_target_s`: widened to `[ships, N_WEAPON_GROUPS]` (float32).
- `torpedoes: TorpedoPool` (capacity `TORPEDO_CAPACITY`, initialized empty).
- `collision_active: jax.Array` (`[ships, ships]`, bool, initialized `False`; tracks active hull overlaps across substeps for rising-edge damage latching).

### 5. Torpedo Physics & Spread Module (`navalsim/torpedoes.py`)

#### Data Structure
```python
class TorpedoPool(NamedTuple):
    pos: jax.Array               # [cap, 2] float32, metres
    vel: jax.Array               # [cap, 2] float32, m/s
    remaining_range_m: jax.Array # [cap] float32
    warhead_hp: jax.Array        # [cap] float32
    spot_range_m: jax.Array      # [cap] float32
    shooter: jax.Array           # [cap] int32 (slot index)
    side: jax.Array              # [cap] int32 (0 or 1)
    cleared_shooter: jax.Array   # [cap] bool (False until exited shooter's OBB)
    torp_id: jax.Array           # [cap] int32 (monotonic id for replay tracking)
    alive: jax.Array             # [cap] bool
    next_id: jax.Array           # scalar int32
```

#### Lead-Angle Solver
`solve_lead_angle(shooter_pos, target_pos, target_vel, torp_speed) -> (heading_deg, has_solution)`:
- Let $\mathbf{r} = \text{target\_pos} - \text{shooter\_pos}$, $\mathbf{v} = \text{target\_vel}$, $s = \text{torp\_speed}$.
- Solve $(\mathbf{v}\cdot\mathbf{v} - s^2)t^2 + 2(\mathbf{r}\cdot\mathbf{v})t + (\mathbf{r}\cdot\mathbf{r}) = 0$.
- Handle the linear edge case $|\mathbf{v}\cdot\mathbf{v} - s^2| < 10^{-6}$ cleanly (avoid division by zero when target speed equals torpedo speed).
- Pick the smallest positive root $t > 0$. If none exists, `has_solution = False` and fall back to the direct bearing toward `target_pos`.
- Intercept point is $\mathbf{r} + \mathbf{v}t$; `heading_deg = degrees(atan2(ix, iy)) % 360`.

#### Spread Launcher
`launch_torpedo_salvos(state, arrays, resolved_targets, sees, now_s, dt)`:
- Considers mounts with `state.mount_present & (state.mount_group == GROUP_TORPEDO)`.
- Eligibility matches gun mounts: active shooter, valid visible enemy target from `resolved_targets[:, GROUP_TORPEDO]`, `distance_m <= max_range_m`, target bearing within `firing_arc_deg`, `now_s >= mount_ready_at_s`, `mount_ammo > 0`.
- Salvo size: `count = min(barrels, mount_ammo)`. Wait: reload interval scales by `1 / damage_multiplier(shooter_health)`, matching gun mounts.
- Spread angles: evenly spaced across `[-spread_deg / 2, +spread_deg / 2]` centered on the lead angle (`0` offset when `count == 1`).
- Spawns each torpedo at `state.pos[shooter]` with velocity along its spread heading at `torp_speed`, `remaining_range_m = max_range_m`, and `cleared_shooter = False`.
- Decrements `mount_ammo` by `count`, sets `mount_ready_at_s = now_s + reload_s`.
- Pool insertion allocates strictly from the launching side's own half of `TorpedoPool` (`[0, TORPEDO_CAPACITY_PER_SIDE)` for side 0, `[TORPEDO_CAPACITY_PER_SIDE, TORPEDO_CAPACITY)` for side 1) using the first free slot (`~alive`); if that side's partition is full, extra torpedoes are skipped without corrupting existing entries or affecting the other side (preserving strict side-swap symmetry even in `fleet_action`).

*Note:* Eligibility checks current `distance_m <= max_range_m`, matching the master spec ("mounts fire whenever the target is in range and arc"). Launch happens on the lead-angle bearing; torpedoes expire once `remaining_range_m <= 0`.

#### Movement & Swept Hit Detection
`advance_torpedoes(state, dt) -> (state, hits_count)`:
- For each live torpedo moving from `p0 = pos` to `p1 = pos + vel * dt` (step distance `step_dist = ||vel|| * dt`):
  - Test the segment `[p0, p1]` against **every** active ship's oriented bounding box (half-length `length_m / 2`, half-beam `beam_m / 2`, oriented by `heading_deg`), transforming `p0` and `p1` into the ship's local `(forward, starboard)` frame and applying the exact slab intersection test for `u in [0, 1]`.
  - Include **both friendlies and enemies**. Exclude only the torpedo's own `shooter` while `~cleared_shooter` (which prevents self-hits even when a fast ship launches straight ahead at near-torpedo speed, such as a `fletcher` at 18.8 m/s firing a 21.5 m/s torpedo — *builder-review call*).
  - If multiple ships intersect the segment, select the ship with the smallest intersection parameter `u` (earliest contact along the path).
- Accumulate damage across all torpedoes hitting each ship `j` in this substep:
  - `damage_hp = warhead_hp * (1.0 - state.torpedo_protection[j])`.
  - Armor tables do NOT apply.
  - Apply via `apply_damage` against `max_hitpoints` (clamped to `[0, 1]`); set `alive = alive & (health > 0)`.
- Update surviving torpedoes: `pos = p1`, `remaining_range_m -= step_dist`, and latch `cleared_shooter = cleared_shooter | (~shooter_active) | (~intersects_shooter_obb)`.
- Deactivate torpedoes that hit a ship, ran out of range (`remaining_range_m <= 0`), or left `[0, MAP_M]`.

#### Close-Range Detection
`torpedo_visibility(pool, state) -> bool[2, TORPEDO_CAPACITY]`:
- Side `s` sees torpedo `k` if `pool.alive[k]` AND (`pool.side[k] == s` OR any active ship of side `s` has distance `<= pool.spot_range_m[k]` to `pool.pos[k]`).

### 6. Hull Collisions Module (`navalsim/collisions.py`)

`resolve_collisions(state) -> (state, collision_count)`:
- Oriented rectangle hull for each active ship from `pos`, `heading_deg`, `length_m`, `beam_m`.
- Fast broad-phase mask: `active[i] & active[j] & (i < j)` and `dist(pos_i, pos_j) <= (L_i + L_j) / 2`.
- Exact narrow-phase overlap: 2D Separating Axis Theorem (SAT) testing the 4 hull axes (forward and starboard of ship `i` and ship `j`). All vector math is branchless JAX over `[MAX_SHIPS, MAX_SHIPS]`.
- Rising-edge latch: `new_contact = overlap & ~state.collision_active`. Damage fires **only** on `new_contact`, then `collision_active` is set to `overlap` (symmetric) so pairs clear automatically once they separate and never take runaway repeated damage each 2 s substep while overlapping.
- Closing speed along center-to-center unit normal `n_ij = (pos_j - pos_i) / max(dist, 1e-6)`:
  - `v_i = speed_i * forward_i`, `v_j = speed_j * forward_j`.
  - `closing_mps = max(0.0, dot(v_i - v_j, n_ij))`.
- Symmetric damage (armor and torpedo protection do NOT apply):
  - `dmg_i = COLLISION_DAMAGE_SCALE * closing_mps * displacement_t[j]`
  - `dmg_j = COLLISION_DAMAGE_SCALE * closing_mps * displacement_t[i]`
- Accumulate damage across all new collisions for each ship in the substep, apply via `apply_damage`, update `alive = alive & (health > 0)`.

### 7. Substep Order & Action Compatibility (`navalsim/env.py`)

- Accept `weapon_target` in `actions`:
  - Omitted → all `TARGET_HOLD`, shape `[MAX_SHIPS, 3]`.
  - Shape `[MAX_SHIPS, 2]` → pad column 2 (`torpedo`) with `TARGET_HOLD`.
  - Shape `[MAX_SHIPS, 3]` → use all 3 columns (`main`, `secondary`, `torpedo`).
  - Any other trailing dimension raises `ValueError`.
- Substep sequence (10 × `SUBSTEP_S = 2` s):
  1. `resolve_due_impacts(state, now_s)`
  2. `substep_move(state, heading, speed, SUBSTEP_S)`
  3. `state, col_n = resolve_collisions(state)`
  4. `state, hit_n = advance_torpedoes(state, float(SUBSTEP_S))`
  5. `sees = visible(state)`
  6. Gun fire (`main`/`secondary`) via `fire_substep(...)` — `fired_this_step` tracks **gun** fire only.
  7. Torpedo launches (`torpedo`) via `launch_torpedo_salvos(...)` using the same `resolve_group_targets(...)` output.
- Return `info` with `"fired"` (existing), `"torpedoes_launched"` (int32 scalar), `"torpedo_hits"` (int32 scalar), and `"collisions"` (int32 scalar).

### 8. Observations (`navalsim/observe.py`)

- `Obs.weapons`: shape `[2, MAX_SHIPS, N_WEAPON_GROUPS, 2]` (`ammo_frac`, `ready_in_s` for `main`, `secondary`, `torpedo`; own/friendly only, zeroed for enemy rows and inactive slots).
- Add `Obs.torpedoes`: shape `[2, MAX_OBS_TORPEDOES, 6]` with columns:
  - `(present, x / MAP_M, y / MAP_M, vx / 30.0, vy / 30.0, friendly)`
  - For each side `s`, take torpedoes where `torpedo_visibility(pool, state)[s]` is `True`.
  - Score each visible torpedo by its minimum distance to any active ship of side `s`, ranking **spotted enemy torpedoes ahead of friendly torpedoes** (`score = min_dist + (1e9 if friendly else 0.0)`, `+inf` if invisible) so own-side salvos never crowd out incoming enemy threats that policies need to dodge (*builder-review call*).
  - Select the `MAX_OBS_TORPEDOES` lowest-scoring entries via static gather, zeroing rows where not visible.
- `Obs.ships`, `Obs.contacts`, `Obs.sees`, `Obs.mask`, and `ship_view(obs, i)` keep their existing contracts.

### 9. Replays (`navalsim/replay.py`)

Keep `VERSION = 1` (additive fields, matching Stage 2):
- In `frame_of(state, meta, events=None)`, add `"torpedoes"`: list of active torpedoes `[id, side, x, y, heading_deg, speed_mps]` (rounded to 1 decimal place like ship positions/headings/speeds).
- Optional `events` list continues to carry structured combat events (`torpedo_launch`, `torpedo_hit`, `collision`) when supplied by the live runner.

### 10. Verification & Acceptance Tests

- `tests/test_torpedoes.py`:
  - Lead-angle solver: stationary target, perpendicular crossing (exact intercept geometry check), head-on, receding faster than torpedo (fallback without NaN), target speed equal to torpedo speed (linear edge case).
  - Spread launcher: exact fan angles, ammo decrement, reload timer scaled by `damage_multiplier`, single-tube salvo has 0 spread offset.
  - Swept segment-vs-OBB hit: fast torpedo crossing a narrow hull in one 2 s substep still hits; near-miss outside beam misses.
  - Friendly fire: torpedo hits an allied ship placed in its path; launcher cannot self-hit while still inside its own hull, including a moving destroyer firing straight ahead at near-torpedo speed, and `cleared_shooter` flips to `True` once it exits the shooter's OBB.
  - Torpedo protection: `0.0`, `0.5`, `1.0` reduce warhead damage accurately; armor thickness/quality have no effect.
  - Expiry & overflow: range expiry, map-edge expiry, full side partition skips safely without corrupting existing torpedoes or dropping the opposing side's salvos.
  - Detection privacy: enemy torpedo outside `spot_range_m` is hidden; inside `spot_range_m` is visible; own-side torpedoes are visible.
- `tests/test_collisions.py`:
  - SAT OBB overlap: head-on, broadside, parallel side-by-side non-overlap (narrow hulls close in beam distance without touching), corner overlap.
  - Damage symmetry: equal ships colliding produce equal damage; unequal displacements scale proportionally to the *other* ship's displacement.
  - Zero-closing-speed brush deals 0 damage.
  - Rising-edge latch: overlapping ships do not take repeat damage on subsequent substeps; after separating and re-colliding, damage triggers again.
  - Collision can sink a ship and mark it `alive = False`.
- `tests/test_stage3_integration.py`:
  - End-to-end `NavalEnv` duel: ship launches torpedo spread → torpedo travels across multiple substeps/decision steps → hits target → damages/sinks it.
  - Backward-compatible 2-column `weapon_target` holds torpedo fire; 3-column `weapon_target` fires torpedoes independently of guns.
  - `Obs.weapons` shape `(2, MAX_SHIPS, 3, 2)` hides enemy reload/ammo; `Obs.torpedoes` hides undetected enemy torpedoes, prioritizes spotted enemy torpedoes ahead of friendly ones, and respects `MAX_OBS_TORPEDOES`.
  - Replay frame includes active `"torpedoes"` list from live state.
  - `jax.jit` and `jax.vmap` over batched battles with torpedoes and collisions produce finite health in `[0, 1]`.
  - Equal mirrored torpedo duel is side-swap symmetric in distribution.
  - Schema optional overrides (`speed_kn`, `warhead_damage`, `spot_range_m`, `spread_deg`) accepted on torpedo mounts, rejected on gun mounts, and calibre defaults apply when omitted.
- Update the 2 `Obs.weapons` shape assertions in [test_stage2_integration.py](file:///c:/Users/hydra/Documents/naval_marl/tests/test_stage2_integration.py) from `(..., 2, 2)` to `(..., 3, 2)`.

## What's Left to the Builder

- Exact factoring between `navalsim/combat.py` (`fire_substep`) and `navalsim/torpedoes.py` (`launch_torpedo_salvos`) so target resolution (`resolve_group_targets`) and arc/reload helpers are reused cleanly without duplicating logic.
- Handling `torpedo` ammo fraction and `ready_in_s` in `observe.py` (same formula already used for `main`/`secondary`, looping over `N_WEAPON_GROUPS`).
- Handling the `hit_torpedo` / `launch` slot allocation inside `lax.scan` so it stays fast on both CPU and GPU under `jit`/`vmap`.
