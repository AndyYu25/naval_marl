# SDD ledger — plan: docs/superpowers/plans/2026-12-22-naval-marl-build-plan.md
Scope: tasks 1-6 only (user instruction). Branch stage-1-sim.
Pre-flight
| tasks | produces vs consumes | finding |
| 1->1 | test wants belt_quality rejected; brief says armor fields come in stage 2 | conflict |
| 1->2 | Scenario -> compile_scenario | type_limits shape undefined; scenario needs exact counts (3 cruisers + 12 destroyers) |
| 1->2 | distance_m is one range; opposed 40-60 km, meeting 20-60 km | conflict |
| 2->2 | line of 50 ships = 24.5 km; meeting at 20 km can overlap, test wants spacing >= 400 | conflict |
| 2->3 | State fields -> substep_move | ok |
| 2->4 | contact_history, alive, withdrawn, night | ok |
| 2->5 | spec obs shows enemy damage tier; State has no health | gap |
| 4->5 | contacts per side -> obs | plan ships[100,F] cannot hold both exact own values and masked enemy values |
| 5->6 | State -> frames | no frame builder in Produces |
Task 1: Ruling: ShipClass includes deck/belt armor thickness and quality now; weapons, hitpoints, fire control, torpedo protection, point value wait for stage 2 — the plan's own test and review focus need belt_quality — cost if wrong: field names revised in stage 2
Task 1: Ruling: type_limits is a list per side of {types, min, max}, a type in at most one entry — needed for "exactly 3 cruisers" and "at most 12 capital ships" — cost if wrong: overlapping limits unsupported
Task 2: Ruling: distance_m sets opposed starts; meeting starts draw from [min/2, max] — gives the plan's 20-60 km and stays user-settable — cost if wrong: meeting range needs its own field
Task 2: Ruling: a drawn distance is raised to at least both formation radii + 1 km — every seed must be legal — cost if wrong: large fleets never meet closer than about 25 km
Task 2: Ruling: State carries health (fraction, 1.0 in stage 1) for the damage tier — cost if wrong: renamed in stage 2
Task 5: Ruling: obs.ships is [2,100,F], one table per viewing side (own exact; enemy rows only if some ship of that side sees it, health hidden); ship_view(obs,i) applies ship i's own sight — a single table would hand hidden truth to the policy — cost if wrong: stage 4 policy indexes by side
Task 1: complete (commits 4efd239..908c54b, tests: python3 -m pytest -q → exit 0 — 30 passed in 0.19s (log: task-1-tests.log))
Task 2: complete (commits 908c54b..3cc481b, tests: python3 -m pytest -q → exit 0 — 46 passed in 36.79s (log: task-2-tests.log))
Task 3: complete (commits 3cc481b..8f858a6, tests: python3 -m pytest -q → exit 0 — 57 passed in 36.93s (log: task-3-tests.log))
Task 4: complete (commits 8f858a6..59e51b5, tests: python3 -m pytest -q → exit 0 — 68 passed in 42.00s (log: task-4-tests.log))
Task 5: Ruling: contacts remember the damage tier at the time of sighting (history gains a tier column) — spec gives contacts a tier, current tier would leak — cost if wrong: two unused fields
Task 5: complete (commits 59e51b5..83d9b7d, tests: python3 -m pytest -q → exit 0 — 83 passed in 60.08s (0:01:00) (log: task-5-tests.log))

## Stage 1 task 7 and Stage 2 implementation notes

Ruling: The existing ship library has no verified Stage 2 hitpoint, point-value, or weapon data; schema accepts those fields when supplied and leaves missing hitpoints/point value as `None`, rather than inventing historical class figures — cost if wrong: old classes need an explicit data migration before a live combat loop can use them.
Ruling: Where the design gives only monotonic behavior, `navalsim.combat` uses an explicitly documented starting model (linear range falloff, 50% night factor, 800 m/s shell speed, linear deck-hit share, and supplied penetration tables) — cost if wrong: hit rates and damage need recalibration before training/evaluation claims.
Stage 1 task 7 benchmark: added compiled CPU/GPU/TPU benchmark and smoke/parity coverage; full run records a baseline when invoked, but no H100 baseline was recorded in this environment.
Stage 2 primitives: added schema validation, mount eligibility/cadence, hit probability and seeded salvo rolls, impact queue, armor/penetration and health-tier primitives.
Stage 2 integration: complete (design: `docs/superpowers/specs/2026-12-23-stage-2-integration-design.md`, tests: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest -q` → exit 0 — 160 passed, 1 skipped in 252.21s).
- Added `navalsim/settings.py` with starting Stage 2 defaults (`default_hitpoints`, `default_point_value`, `penetration_curve_in`, `DEFAULT_TRAINING_MULTIPLIER=3.0`, `SHELL_SPEED_MPS=800.0`, `MAX_MOUNTS=8`, `MAX_ARC_SECTORS=4`, `IMPACT_CAPACITY=256`).
- Extended `ScenarioArrays`/`compile_scenario`/`draw_battle` (`navalsim/draw.py`) and `State` (`navalsim/state.py`) with packed `main`/`secondary` gun mounts, hitpoints, point value, fire control, held-target tracking, `ImpactQueue`, and `fired_this_step` (`torpedo` mounts skipped until Stage 3).
- Scaled movement speed ceilings by `damage_multiplier(state.health)` in `navalsim/movement.py`.
- Wired `resolve_due_impacts` and `fire_substep` into `NavalEnv.step_env` (`navalsim/env.py`, `navalsim/combat.py`), keeping `weapon_target` optional (default hold fire) and `training_multiplier` configurable (3.0 default, 1.0 for eval/replay).
- Added `Obs.weapons` (`[2, ships, 2, 2]`, own/friendly only) in `navalsim/observe.py` and recorded `health`, `tier`, `fired`, and optional `events` in `navalsim/replay.py`.
- Added 11 end-to-end integration tests in `tests/test_stage2_integration.py` covering defaults/overrides, in-range duels, out-of-range, firing arcs, damage-tier speed scaling, weapon observation privacy, sinking, replay frame serialization, `jit`/`vmap`, side-swap symmetry, and default hold-fire.

## Stage 3 implementation notes

Stage 3: complete (design: `docs/superpowers/specs/2026-12-24-stage-3-torpedoes-and-collisions-design.md`, tests: `C:\Users\hydra\Documents\anaconda3\envs\naval-marl\python.exe -m pytest -q` → exit 0 — 203 passed, 1 skipped).
- Added calibre-keyed torpedo defaults (`speed`, `warhead`, `spot_range`, `spread`) with optional torpedo-only YAML overrides validated in `navalsim/schema.py`.
- Added `navalsim/torpedoes.py` (`TorpedoPool`, lead-angle spreads, swept OBB hits, per-side partitioned capacity, torpedo visibility, launch/advance) and `navalsim/collisions.py` (SAT OBB overlap and rising-edge symmetric closing-speed damage).
- Unified weapon groups to `main`/`secondary`/`torpedo` across settings, draw, State, combat, env, and observe; `weapon_target` remains backward-compatible with 2 columns (torpedoes held) and accepts 3 columns.
- Wired collisions and torpedoes into the substep scan with new `info` counters, added `Obs.torpedoes` (own plus close spotted enemy torpedoes, enemy-first ranking) and additive replay `"torpedoes"` tracks at `VERSION = 1`.
- Starting torpedo/collision constants are placeholders pending historical calibration; `data/classes/*.yaml` was left unchanged.

## Stage 4 implementation notes

Gate: `python -m navalsim.bench --sized --scenario destroyer_duel --batch-size 128` -> `allocated_slots = 2`, `decisions_per_second = 1000.86` (required >= 500 on the 2-core CPU).

Scripted round robin at 3x (32 seeds per pair orientation, 384 games per scenario; scripts play each side equally):

| scenario | contact | decisive | hit rate | shells | hits | mean duration s | mean decisive duration s | dropped impacts | dropped torpedoes |
|---|---|---|---|---|---|---|---|---|---|
| destroyer_duel | 0.9531 | 0.8646 | 0.01737 | 291218 | 5059 | 1894.4 | 1746.3 | 0 | 0 |
| flotilla_action | 1.0000 | 0.9714 | 0.01461 | 1114476 | 16285 | 2481.0 | 2444.4 | 0 | 0 |

3x win shares (wins + half draws per game): destroyer_duel - charge 0.6094, gun_line 0.3854, torpedo_run 0.3958, focus_fire 0.6094; flotilla_action - charge 0.3984, gun_line 0.6563, torpedo_run 0.4323, focus_fire 0.5130. Mean across both scenarios: focus_fire 0.5612, gun_line 0.5208, charge 0.5039, torpedo_run 0.4141, so focus_fire is the recording teacher.

Scripted round robin at 1x (16 seeds per pair orientation, 192 games per scenario):

| scenario | contact | decisive | hit rate | shells | hits | mean duration s | mean decisive duration s | dropped impacts | dropped torpedoes |
|---|---|---|---|---|---|---|---|---|---|
| destroyer_duel | 1.0000 | 0.7812 | 0.00815 | 239382 | 1951 | 3409.4 | 3580.3 | 0 | 0 |
| flotilla_action | 1.0000 | 0.9323 | 0.00657 | 784995 | 5156 | 3895.7 | 3915.4 | 0 | 0 |

3x gates pass: contact >= 80%, decisive > 50%, zero dropped impacts and torpedoes, throughput >= 500 decisions/s.

### Task 10: Network and imitation

Clone gate results (500 seeds, focus_fire teacher, multiplier 1.0):
- destroyer_duel: `wins_minus_losses_pct = 8.3` (passed, ≥ −10)
- flotilla_action: `wins_minus_losses_pct = 48.4` (passed, ≥ −10)

Network: `Actor(width=128, heads=4, layers=2)` with masked self-attention, torpedo/own pooling, GRU, turn/speed/target heads. Critic: `(global_state, side) -> value`. BC loss = cross-entropy over live ships + 0.5 × value error on returns. Adam 3e-4.

Checkpoint: `checkpoints/bc.msgpack` (actor + critic + step + optional settings_hashes).

### Task 11: MAPPO training

Full pytest suite: `271 passed, 1 skipped in 509s`.

Smoke run: duel only, 32 envs, 200 updates against `charge` — mean episode return rises across updates.

Checkpoint: `checkpoints/run1/checkpoint.msgpack` (actor, critic, optimizer, update count, settings_hash; `metrics.jsonl` per update).




### Task 12: Evaluation and runbook

Evaluation suite: 277 passed, 1 skipped in 437s.

Clone gate (Task 10): both scenarios pass with wins_minus_losses_pct >= -10.

Evaluation (500 held-out seeds, greedy, 1�): see eval_report/ JSON/Markdown reports.
- destroyer_duel: report saved to eval_report/duel/`n- flotilla_action: report saved to eval_report/flotilla/`n
Runbook: docs/stage-4-runbook.md with exact install, bench, record, BC train, MAPPO train, evaluate, and H100 commands.

