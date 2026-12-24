# Stage 2 Integration Design: Gunnery, Armor, and Damage in `NavalEnv`

## Intent and Why

Stage 2 primitives already exist in [combat.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/combat.py) and [damage.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/damage.py), and [schema.py](file:///c:/Users/hydra/Documents/naval_marl/navalsim/schema.py) already validates Stage 2 class/weapon fields, while all 10 YAML files in `data/classes/` already define `weapons:`. However, `NavalEnv.step_env`, `State`, `ScenarioArrays`, `observe`, and `replay` remain Stage 1 only (movement, sighting, basic replay).

Integrating Stage 2 into the live environment makes battles actually exchange gunfire, land delayed shells, apply armor/penetration and health-tier penalties, sink ships, expose own/friendly weapon state in observations, and record combat outcomes in replays.

## Goals

- Wire `main` and `secondary` gun mounts from `data/classes/*.yaml` into `ScenarioArrays`, `State`, and `NavalEnv.step_env`.
- Provide documented starting defaults in a settings module (`navalsim/settings.py`) for missing `hitpoints`, `point_value`, shell speed, damage scaling, and parametric penetration curves so all existing scenarios run immediately and YAML overrides take precedence when supplied.
- Preserve full JAX `jit` / `vmap` compatibility and fixed array shapes across 100 ship slots.
- Maintain strict side-swap symmetry and zero hidden-information leaks (own side sees exact health & weapon state; enemy sees only damage tier; shared contacts keep the tier at time of sighting).
- Keep movement-only callers and existing Stage 1 tests/benchmarks working cleanly via optional weapon actions defaulting to hold fire.
- Record combat state/events in replay frames emitted by the live simulation (never re-simulated).

## Non-Goals

- Torpedo launch/travel/damage and hull collisions (Stage 3).
- Rewards, scripted policies, and MAPPO training (Stage 4+).
- Editing historical figures in the 10 existing `data/classes/*.yaml` files.
- Viewer UI polish beyond keeping replay files valid and backwards-compatible or cleanly versioned (Stage 6).

## Anti-Goals (Failure Conditions)

- Splitting the simulator into separate Stage 1 and Stage 2 environment classes.
- Leaking exact enemy health, ammo, reload, or unshared sightings into observations.
- Allowing negative health, negative ammo, duplicate/lost impacts across 20 s step boundaries, or firing at friendly/unseen/inactive targets.
- Breaking `jit`/`vmap` or side-swap fairness.

## Constraints

- Python 3.11+, JAX, NumPy, pytest.
- 20 s decision step, 2 s physics substeps (`DECISION_S = 20`, `SUBSTEP_S = 2`).
- Fixed 100 ship slots (`MAX_PER_SIDE = 50`).
- `git` is not available in the shell environment, so commits are not performed automatically.

## Approaches Considered

| Approach | Summary | Trade-off | Decision |
|---|---|---|---|
| **A. Extend in place** | Add `navalsim/settings.py`; extend `ScenarioArrays`, `State`, `NavalEnv`, `movement`, `observe`, and `replay` with fixed-shape combat arrays. | Fixed `MAX_MOUNTS` / `IMPACT_CAPACITY` caps, but keeps one JAX-native simulator path and full per-mount fidelity. | **Chosen** |
| **B. Separate `CombatEnv` wrapper** | Leave Stage 1 untouched and wrap `(State, CombatState)` in a new subclass. | Avoids editing Stage 1, but splits the simulator in two and complicates `observe`, `replay`, and `bench`. | Rejected |
| **C. Aggregate mounts per group** | Collapse mounts into 1 `main` and 1 `secondary` entry per class. | Smaller state arrays, but loses per-mount firing arcs, reload timers, and ammo. | Rejected |

## Design Details

### 1. Default Settings (`navalsim/settings.py`)

Centralize tunable Stage 2 starting constants (all clearly documented as starting defaults pending historical calibration):
- `DEFAULT_TRAINING_MULTIPLIER = 3.0` (on `NavalEnv.__init__(..., training_multiplier=3.0)`; eval/replay passes `1.0`).
- `SHELL_SPEED_MPS = 800.0`.
- `DAMAGE_PER_CUBIC_IN = 1.0`.
- `NONPEN_DAMAGE_FRACTION = 0.1`.
- `MAX_MOUNTS = 8` (max `main`/`secondary` mounts per class packed into arrays; validated in `compile_scenario`).
- `MAX_ARC_SECTORS = 4` (max firing arc pairs per mount packed into arrays).
- `IMPACT_CAPACITY = 256` (pending shells in `ImpactQueue`).
- `default_hitpoints(displacement_t)`: monotonic displacement-based formula independent of armor (e.g., `float(displacement_t) * 0.5`). Used when `ShipClass.hitpoints is None`.
- `default_point_value(displacement_t)`: monotonic displacement-based formula (e.g., `float(displacement_t) / 100.0`). Used when `ShipClass.point_value is None`.
- `penetration_curve(calibre_in, range_m)`: simple parametric range-decaying penetration estimate (in inches) proportional to calibre and falling linearly with range.
- `deck_hit_probability(range_m, max_range_m)`: reuse existing linear `0.1 -> 0.7` model from `navalsim/combat.py`.

### 2. Compiled Scenario Arrays (`navalsim/draw.py`)

Extend `ScenarioArrays` with fixed-shape class combat tables:
- `class_hitpoints: [classes]` (`cls.hitpoints` or `default_hitpoints(cls.displacement_t)`).
- `class_point_value: [classes]` (`cls.point_value` or `default_point_value(cls.displacement_t)`).
- `class_fire_control: [classes]` (`cls.fire_control_quality`).
- `class_torpedo_protection: [classes]` (`cls.torpedo_protection`).
- Per-class gun mounts (only `group` in `("main", "secondary")`; `torpedo` mounts skipped until Stage 3):
  - `mount_present: [classes, MAX_MOUNTS]` (bool)
  - `mount_group: [classes, MAX_MOUNTS]` (int32: `0 = main`, `1 = secondary`)
  - `mount_calibre_in: [classes, MAX_MOUNTS]`
  - `mount_barrels: [classes, MAX_MOUNTS]`
  - `mount_rpm: [classes, MAX_MOUNTS]`
  - `mount_max_range_m: [classes, MAX_MOUNTS]`
  - `mount_ammo: [classes, MAX_MOUNTS]` (int32)
  - `mount_arcs: [classes, MAX_MOUNTS, MAX_ARC_SECTORS, 2]` (float32)
  - `mount_arc_present: [classes, MAX_MOUNTS, MAX_ARC_SECTORS]` (bool)

### 3. Persistent Combat State (`navalsim/state.py`)

Keep `State.health` as fraction `[0, 1]` and existing `damage_tier(health)` semantics (`>0.75` → 0, `<=0.75` → 1, `<=0.5` → 2, `<=0.25` → 3, `<=0` → 4). Add combat fields to `State`:
- `max_hitpoints: [ships]` (float32, `0` for empty slots).
- `point_value: [ships]` (float32).
- `fire_control_quality: [ships]` (float32).
- `mount_ammo: [ships, MAX_MOUNTS]` (int32).
- `mount_ready_at_s: [ships, MAX_MOUNTS]` (float32).
- `held_target: [ships, 2]` (int32, `-1` if none, per weapon group `main`/`secondary`).
- `held_target_s: [ships, 2]` (float32, time continuously held on current target).
- `impacts: ImpactQueue` (capacity `IMPACT_CAPACITY`, storing `target`, `damage_hp`, `arrival_time_s`, `pending`).
- `fired_this_step: [ships]` (bool, cleared at the start of each decision step and set when a gun fires; used for night gun-flash visibility if enabled).

### 4. Actions (`navalsim/env.py`)

- `heading`: `int[ships]` 0..359
- `speed`: `int[ships]` 0..74
- Optional weapon orders (if omitted, default to hold fire so Stage 1 callers/benchmarks stay compatible):
  - `weapon_target`: `int[ships, 2]` (one per group: `0=main`, `1=secondary`).
    - `-1` = hold fire
    - `0..99` = specific ship slot
    - `100` = nearest, `101` = weakest, `102` = most_damaged, `103` = most_expensive
  - Invalid targets (unseen by shooter itself, friendly, sunk, withdrawn, empty) resolve to no fire without error or reload/ammo loss.

### 5. Substep Execution Order (`navalsim/env.py` & `navalsim/movement.py`)

Inside `NavalEnv.step_env` (10 substeps of `SUBSTEP_S = 2` s each, starting from `now_s = state.t`):
1. **Resolve due impacts** at `now_s`: accumulate all due hits targeting each ship, apply via `apply_damage` against `max_hitpoints` (clamped to `[0, 1]`), and set `alive = alive & (health > 0)`.
2. **Move ships** (`substep_move`): multiply `speed_ahead_mps` and `speed_astern_mps` by `damage_multiplier(state.health)` so damaged ships slow down to 90% / 70% / 45%.
3. **Update held-target tracking** per `(ship, group)`: if the resolved target matches `held_target` and is still valid and visible, increment `held_target_s` by `SUBSTEP_S`; else reset to `0` and update `held_target`.
4. **Fire eligible mounts** (`main`/`secondary`): for each active ship and present mount, check own `visible(state)` sight, enemy side, active target, range `<= mount_max_range_m`, firing arc, `now_s >= mount_ready_at_s`, and `mount_ammo > 0`. Reload interval scales by `1 / damage_multiplier(shooter_health)` so firing rate follows the 100% / 90% / 70% / 45% tier rule.
5. **Resolve salvo hits & schedule impacts**: compute `hit_probability(..., training_multiplier=self.training_multiplier)` with range, night, fire control, target size/aspect/speed, shooter turning/health, and `held_target_s`. Draw Bernoulli hits per barrel (using split JAX keys derived from `key`). For each hit, sample deck vs belt via `deck_hit_probability`, compute `penetration_curve` vs effective armor (`thickness * quality`), compute `hit_damage`, and enqueue into `ImpactQueue` with `arrival_time_s = now_s + shell_flight_time_s(distance_m)`.
6. Advance substep clock (`now_s += SUBSTEP_S`).

After the 10 substeps:
- Advance `state.t` by `DECISION_S` and call `update_contacts(state)`.
- Update `done = (state.t >= self.arrays.time_limit_s) | ~side_alive.all()`.

### 6. Observations (`navalsim/observe.py`)

- Keep `obs.ships` (`[2, ships, F]`), `obs.contacts` (`[2, ships, F]`), `obs.sees`, and `obs.mask`.
- Add per-side/own-only weapon readiness summary features (or a separate `obs.weapons` field `[2, ships, 2, 2]` with `(ammo_fraction, ready_in_s)` per group, zeroed for enemy rows) so policies see their own and friendly reload/ammo without ever leaking enemy weapon state. Using a dedicated `Obs.weapons` array keeps existing `FEATURES` indices untouched and backwards-compatible.
- Existing invariants remain: own side sees exact `health`; enemy rows in `obs.ships` show `health = 0` and only `tier`; `obs.contacts` retains `tier` recorded at time of sighting.

### 7. Replays (`navalsim/replay.py`)

- Extend `frame_of(state, meta, events=None)` to include per-ship `health` (rounded) and `tier`, and optional `salvos` / `impacts` event records emitted during the step (or passed from the step runner).
- Existing `read_replay` / `write_replay` continue to serialize recorded simulation output only, never re-simulating combat.

## What's Left to the Builder

- Exact helper factoring between `navalsim/combat.py` (keeping existing pure helper signatures intact for current tests) and the vectorized environment step function.
- Ensuring `IMPACT_CAPACITY` handles simultaneous salvos in large battles cleanly (with a documented overflow behavior matching `schedule_impact`: full queue skips extra entries rather than corrupting state).
- Choosing concise unit tests covering the acceptance items in `2026-12-24-stage-1-task-7-and-stage-2-test-plan.md` sections B–E (stationary duel, out-of-range, arc turn, side-swap symmetry, `jit`/`vmap`, replay serialization, observation privacy).
