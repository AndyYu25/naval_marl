# Stage 1 Task 7 and Stage 2 Test Plan

**Goal:** Define reproducible performance checks for Stage 1 task 7 and behavioral tests for Stage 2 gunnery, armor, and damage.

**Architecture:** Keep deterministic rule checks in pytest and put throughput measurement in a standalone benchmark command. Stage 2 tests exercise small hand-built states and seeded salvos, with fixed combat settings as the expected-value oracle.

**Tech Stack:** Python 3.11+, JAX, NumPy, pytest; benchmark output in plain text or JSON.

**References:** [Build plan](2026-12-22-naval-marl-build-plan.md), [design spec](../specs/2026-12-22-naval-marl-design.md), [current progress ledger](../../progress.md).

## Current Code Context

- Stage 1 provides `State` with `health` as a fraction, `class_stats`, delayed contact tier history, a 20-second `NavalEnv.step_env`, and JAX-compatible draw and movement.
- Stage 1 plan task 7 is titled “Measure speed,” but does not state a target throughput or a benchmark protocol. The spec gives a training budget of at most one H100 for 24 hours, not a numeric pass threshold.
- Existing tests use compact hand-built states (`tests/helpers.py`), real scenario/class fixtures, JAX `jit` and `vmap`, and pytest. Stage 2 can follow those patterns.
- There are no combat modules yet. Combat resolution and weapon state need new ownership in Stage 2; do not overload movement or contact-history behavior.

## Stage 1 Task 7: Measure Speed

### Files

- Create: `bench/throughput.py`
- Create: `tests/test_bench.py` (only for benchmark smoke/config behavior; do not assert machine speed in pytest)
- Read-only dependencies: `navalsim/draw.py`, `navalsim/env.py`, `data/scenarios/fleet_action.yaml`

### Test cases

1. `test_benchmark_cli_accepts_device_batch_and_steps`: valid device selection, batch size, warm-up count, and timed step count are accepted; invalid/non-positive counts fail with a useful message.
2. `test_benchmark_warms_up_and_synchronizes`: benchmark excludes first-call JAX compilation from timed duration, blocks on a result before stopping the timer, and reports compilation/warm-up separately from steady-state time.
3. `test_benchmark_reports_reproducible_workload`: output records device/platform, JAX version, batch size, active ships per battle, timed decision steps, elapsed time, and decisions/sec (plus simulated ship-steps/sec); a fixed PRNG seed gives the same workload metadata on repeat runs.
4. `test_benchmark_run_is_finite_and_advances_state`: a tiny CPU smoke run completes with finite throughput and advances `State.t` by `steps * 20` seconds for every batch member.
5. `test_benchmark_compiled_batch_matches_scalar_semantics`: for a small fixed seed set, a batched JIT run and scalar JIT runs produce matching final state values within documented floating-point tolerance. Reuse the existing draw/step code; benchmark must not implement a second simulator.
6. Manual performance record: run fleet-action workload with 50 ships per side on each available device, report batch sizes and steady-state decisions/sec. Keep CPU and accelerator records separate; do not make GPU availability a test requirement.

### Benchmark protocol and pass criteria

- Compile and warm up before timing; use `block_until_ready()` on the timed result. Report compilation separately.
- Use fixed seeds and hold actions for the baseline; use `fleet_action` so the per-battle workload is representative and documented.
- Record batch size and number of decision steps. Report both battles/sec and ship-decisions/sec, with 100 allocated slots and actual active ships stated.
- Correctness smoke tests must pass. Performance is a recorded baseline until a product throughput target is chosen; no fabricated CI threshold.

## Stage 2: Gunnery, Armor, and Damage

### Proposed test ownership

- `tests/test_schema.py`: Stage 2 ship-class combat fields and weapon-mount validation.
- `tests/test_combat.py`: fire eligibility, salvo cadence, hit rolls, travel delay, and the training/evaluation accuracy scale.
- `tests/test_damage.py`: hit location, penetration, damage magnitude, health/tier transitions, and disabling/sinking effects.
- Runtime modules should follow single responsibilities, for example `navalsim/weapons.py` for mount state and salvo scheduling, `navalsim/combat.py` for target/hit resolution, and `navalsim/damage.py` for penetration and health updates. Final names can follow the codebase when implementation begins.
- Extend `navalsim/state.py` only for persistent combat state; keep current `State.health` semantics as health fraction unless an explicit migration is planned.

### Test fixtures and deterministic controls

- Use a one-ship-per-side duel with controlled positions, headings, speed, target size, armor, and one mount. Provide helper constructors for a mount with configurable calibre, barrels/tubes, rounds/minute, range, arc, and ammunition.
- Allow tests to inject or fix the random key and, for formula-level tests, supply a hit/location/penetration outcome directly. Do not infer exact random outcomes from an unspecified PRNG sequence.
- Put tunable constants and the expected formulas in one combat settings/reference fixture. The spec leaves hit-probability coefficients, range falloff, darkness modifier, flight-speed model, armor penetration tables, sinking bonus, and exact hitpoint-to-displacement scaling to the builder; tests for those quantities must be parameterized from the chosen documented settings, not invented in this plan.

### A. Schema and mount data

1. `test_load_class_combat_fields`: valid fire-control quality, torpedo protection, hitpoints, point value, and a list of weapon mounts load and preserve units/values.
2. `test_rejects_missing_or_unknown_mount_field`: missing required mount attribute and unknown attribute raise `SchemaError` naming that field.
3. `test_rejects_invalid_mount_group`: group outside `main`, `secondary`, `torpedo` is rejected and reports `group`.
4. `test_rejects_nonpositive_calibre_barrels_rate_range_or_ammunition`: each nonpositive physical/capacity value is rejected at its named field; include zero ammo only if zero is explicitly represented as a valid empty state rather than invalid class data.
5. `test_rejects_invalid_firing_arc`: reversed, out-of-bounds, or malformed arc endpoints are rejected; confirm wraparound arcs spanning north are accepted if supported by the representation.
6. `test_rejects_invalid_fire_control_and_torpedo_protection`: values outside their documented ranges fail with field-specific errors. Define those ranges in schema/settings before pinning numeric boundaries.
7. `test_hitpoints_and_point_value_are_positive`: zero/negative values fail with the expected field name.

### B. Fire eligibility and mount state

1. `test_ship_cannot_fire_at_unseen_target`: no salvo, ammunition decrement, or reload-state change when target is not in the shooter’s own `sees` row, even if a shared contact or another friendly ship sees it.
2. `test_ship_cannot_fire_at_friendly_or_inactive_target`: friendly, sunk, withdrawn, and empty-slot targets produce no gun salvo or damage.
3. `test_mount_requires_target_in_range`: at maximum range fire is allowed; just beyond maximum range it is not.
4. `test_mount_requires_target_inside_firing_arc`: target on each arc boundary is eligible; just outside is not. Exercise bow/sector wraparound if the chosen arc model supports it.
5. `test_mount_reloads_between_salvos`: an eligible mount fires once, cannot fire before reload completion, then fires at the first eligible time at/after completion.
6. `test_mount_stops_when_ammunition_is_empty`: final available salvo may fire; later steps cannot fire and ammo never becomes negative.
7. `test_mount_rounds_per_minute_controls_salvo_interval`: interval equals `60 / rounds_per_minute` using the specified substep scheduling/accumulator rule; cover rates that do not divide 60 evenly.
8. `test_multiple_weapon_groups_can_choose_targets_independently`: main and secondary mounts can address different visible enemies; a group held or assigned an invalid choice does not suppress another group’s valid fire.
9. `test_target_shortcuts_only_select_valid_sighted_enemies`: nearest/weakest/most-damaged/most-expensive shortcuts never select an unseen, friendly, or inactive target; ties resolve deterministically under a documented tie-break rule.

### C. Salvo accuracy and shell travel

1. `test_hit_probability_decreases_with_range`: with all other variables fixed, near-range configured probability exceeds far-range probability, and probability remains in `[0, 1]`.
2. `test_hit_probability_decreases_in_darkness`: day probability exceeds night probability for the same valid shot, using the chosen darkness setting.
3. `test_hit_probability_responds_to_required_geometry_and_condition`: parameterized controlled cases cover target length/beam, target aspect angle, target speed/turning, shooter turning/damage, fire-control quality, and time held on target; each direction must match the documented formula/monotonic expectation.
4. `test_training_hit_multiplier_defaults_to_three`: training scale is 3x by default, applied at the documented point in the probability calculation and capped at 1.0; evaluation and replay default to 1x.
5. `test_same_key_same_salvo_results`: identical state, actions, and PRNG key produce identical hit outcomes and updated state; different keys are permitted to differ.
6. `test_empirical_hit_rate_matches_configured_probability`: across a large deterministic seed set, observed hit fraction is within a preselected statistical tolerance of the configured probability. Use a binomial confidence interval rather than requiring an exact count.
7. `test_shell_damage_waits_for_flight_time`: hit is queued at launch; target health is unchanged before arrival and changes on/after the configured shell flight time.
8. `test_target_motion_during_flight_uses_documented_impact_rule`: move target after launch and assert hit location/impact behavior against the chosen rule (snapshot-at-launch vs predicted/intercepted target); this is a design decision to record before implementation.
9. `test_pending_shells_survive_decision_boundaries`: a shell launched near the end of a 20-second decision step resolves in a later step with no duplicate or lost impact.
10. `test_multiple_shooters_and_salvos_resolve_once`: simultaneous impacts each apply once; no result depends on slot iteration order for independent targets.

### D. Armor, hit location, and damage

1. `test_effective_armor_is_inches_times_quality`: deck and belt effective thickness match the stated multiplication exactly.
2. `test_deck_share_increases_with_range`: for configured short and long range, long-range hit-location probability assigns a higher deck share; both probabilities stay in `[0, 1]`.
3. `test_penetration_uses_gun_range_and_selected_armor`: controlled penetration-table boundaries verify the correct gun, range, and deck/belt entry is selected; table interpolation/extrapolation follows its documented rule.
4. `test_nonpenetrating_hit_applies_ten_percent_damage`: nonpenetrating hit does 10% of corresponding penetrating damage as stated by the design.
5. `test_penetrating_damage_scales_with_calibre_cubed`: holding other factors constant, calibre ratio `b/a` yields damage ratio `(b/a)^3` before health capping and any explicitly documented modifiers.
6. `test_hitpoints_scale_with_displacement_not_armor`: class hitpoints follow the documented displacement rule, and changing armor alone does not change base hitpoints.
7. `test_damage_cannot_make_health_negative`: cumulative damage clamps health at zero, and additional impacts on a sunk target have no effect.
8. `test_health_tier_boundaries`: health just above 0.75 is undamaged; exactly 0.75 and above 0.50 is light; exactly 0.50 and above 0.25 is moderate; exactly 0.25 and above 0 is heavy; zero is sunk. Align `damage_tier` behavior with the spec’s table (current implementation labels exactly 0.75 light, 0.50 moderate, and 0.25 heavy).
9. `test_damage_tier_scales_speed_fire_rate_and_accuracy`: apply tier modifiers 100%, 90%, 70%, and 45% at representative health values; assert the specified speed, firing rate, and accuracy channels all use the same tier modifier.
10. `test_sinking_removes_ship_from_actions_observations_and_contacts`: at zero health target is inactive, mask is false, it cannot fire or be targeted, observations zero it, and shared contact behavior matches the existing sunk-ship invariant.
11. `test_damage_updates_observed_tier_without_enemy_health_leak`: own side receives exact remaining health; an observing enemy receives only tier; stored shared contact retains the tier recorded at sighting, not a later hidden tier.
12. `test_damage_order_is_deterministic_for_same_key`: same state and key yield the same impacts, HP, tiers, reloads, and pending shells under `jit` and scalar execution.

### E. End-to-end duel behavior

1. `test_stationary_in_range_duel_eventually_causes_damage`: fixed sighted in-range duel with ammunition and legal arcs produces nonzero damage over a sufficiently long seeded run.
2. `test_out_of_range_duel_does_not_fire`: otherwise identical duel beyond maximum gun range leaves ammunition, reload, and health unchanged.
3. `test_broadside_alignment_enables_fire_and_turning_out_of_arc_disables_it`: controlled headings prove arc eligibility is based on current geometry.
4. `test_equal_duel_is_side_swap_symmetric_in_distribution`: swap sides and reflect the geometry across many paired seeds; hit/damage distributions agree within a predeclared statistical tolerance. This guards against side-slot bias without demanding identical random trajectories.
5. `test_combat_step_runs_under_jit_and_vmap`: run the same small duel batch through compiled scalar and batched environment paths; assert shapes, finite values, bounded health, and matching seeded outcomes where key handling is identical.
6. `test_replay_uses_recorded_combat_frames`: combat events/health/contacts emitted by the live step are what replay frames serialize; viewer/replay loading does not run combat again.

## Decisions Required Before Exact Numerical Assertions

The spec intentionally leaves formulas and starting weights to the builder. Before locking numerical tests for these areas, document the values and units in a versioned settings/data fixture:

- Hit-probability base curve and modifiers, damage/turning penalties, held-target improvement, and training multiplier cap/order.
- Shell speed or flight-time formula and what happens when a target moves during flight.
- Firing-arc encoding and endpoint semantics; cadence when rounds/minute does not align to 2-second substeps.
- Deck/belt location probability curve and historical penetration data/fallback behavior.
- Exact hitpoint-to-displacement formula, impact accumulation order, and whether simultaneous hits resolve against pre-impact or sequential health.
- Damage-tier effect boundary semantics: the prose table says “above 75%” for undamaged and “50 to 75%” for light; current `damage_tier` classifies exact boundaries into the lower-health tier. Keep tests faithful to the chosen interpretation and make it explicit.
- Combat observability and replay fields needed to prove the run was serialized rather than re-simulated.

## Verification Sequence

1. Stage 1 task 7: run benchmark smoke tests on CPU; run and save a baseline using the protocol above on available devices.
2. Stage 2 schema: run the new schema test subset.
3. Stage 2 combat primitives: run eligibility/cadence, accuracy, and flight-time tests as their implementation lands.
4. Stage 2 damage: run armor and tier tests, then the end-to-end duel subset.
5. Run the full pytest suite and a seeded `jit`/`vmap` duel check after Stage 2 is integrated.
