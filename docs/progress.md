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
Stage 2 primitives: added schema validation, mount eligibility/cadence, hit probability and seeded salvo rolls, impact queue, armor/penetration and health-tier primitives. The current implementation does not yet connect these primitives to `NavalEnv.step_env`, actual class weapon data, or replay frames; the full duel and replay acceptance cases remain outstanding.
