# Stage 4 Design: Scripted Recordings, Imitation and Small-Scenario Training

Status: draft for approval. Parent: `2026-12-22-naval-marl-design.md`.

## Intent

Produce the first learned policy: script opponents, record them, clone the best one, then improve it with MAPPO until it beats every script in the small scenarios. The same code must carry into Stage 5 (50 a side) without retraining from a different design.

The simulator is not yet fit to train on, so Stage 4 starts by fixing it.

## Goals

1. Simulator cost scales with scenario size.
2. Gunnery fires every barrel, with hit rates calibrated to recorded actions.
3. Rewards as described in the parent design.
4. Four scripted opponents, recordings, imitation, MAPPO, and a repeatable evaluation.
5. **Pass:** on `destroyer_duel` and `flotilla_action`, the policy beats every script (definition under Evaluation).

Stretch, not required to pass: `scouting_screen` (10 v 10).

## Non-goals

`battle_line` and `fleet_action` training; night gun-flash sighting and order delay (both in the parent design, still unbuilt); viewer changes; editing ship-class figures; torpedo and collision recalibration.

Night gun flashes change what ships can see at night (20% of battles), so adding them later means some retraining.

## Anti-goals

- A policy or script that sees anything `ship_view` would hide.
- Winning through a simulator quirk (check by watching replays).
- A side advantage in mirrored scenarios.
- Changing combat rules after recordings are made.

## Measured starting point

2 CPU cores, no GPU. All 204 tests pass, 1 skipped.

| Case | Decision steps per second |
|---|---|
| Destroyer duel as built (100 ship, 1,024 torpedo slots), batch 2 | about 25 |
| Scratch copy (10 ship, 128 torpedo slots), batch 2 | about 900 |
| Same, batch 128 | about 1,000 |

GPU throughput has never been measured.

## Approaches

| Approach | Gain | Cost | Decision |
|---|---|---|---|
| A. Record on CPU, imitate, then MAPPO | Matches the parent design; saves GPU hours | Recording format and storage | **Chosen** |
| B. Imitate scripts live on GPU, then MAPPO | No files | Spends training budget on imitation | Rejected |
| C. MAPPO from scratch against scripts | Least code | Fleets start 40–60 km apart, so early learning may stall; no recordings | Rejected |

## Design

### 1. Size the simulator to the scenario

- A static, hashable `Sizes` value: ship slots per side, torpedo slots per side, observed torpedoes, pending-impact slots. Array shapes follow it. Module constants `MAX_PER_SIDE` = 50 etc. remain the defaults.
- Side 0 is slots `0..n-1`, side 1 is `n..2n-1`. Target shortcuts keep codes 100–103.
- Sizes are derived from the scenario: `n` = larger fleet; torpedo slots = `n` x the most torpedo ammunition of any class in its pools, capped at 512; observed torpedoes = 16 for the small scenarios.
- Random draws are keyed by (side, index within side, mount) with `fold_in`, so the same seed gives the same battle at any slot count. This changes which battle a given seed produces today.
- Replace the nested-scan impact insertion with a vectorized one, giving the same queue contents.
- Count and report dropped impacts and torpedoes in `info`. Tests require zero.

Acceptance: at any two valid sizes, the same seed and actions give the same results (integers exactly, floats within 1e-5); destroyer duel reaches at least 500 decision steps per second on 2 CPU cores at batch 128, with the full environment including rewards.

### 2. Gunnery

**Barrels.** `docs/examples/ship-class.example.yaml` says gun ammunition is per barrel and each salvo takes one round from every barrel. The code fires one shell. Fix: each eligible mount spends one round per barrel and fires `barrels` shells. Hits are drawn per shell (deck or belt, penetration per hit). One impact entry per salvo carries the summed damage, so queue use stays one entry per salvo. Torpedo ammunition stays a total, as today.

**Hit rates.** The current formula gives a battleship-sized broadside target about 40% per shell at 18 km before the training multiplier, tracking bonus and target motion. Recorded actions are far lower: about 3–5% at 16,000–20,000 yards at Jutland and Denmark Strait ([table](https://dionysus.biz/NavalGunnery.html), a secondary source).

Targets at multiplier 1.0, day, large broadside target (270 x 33 m), steady course, fully tracked, 16-inch gun:

| Range | Hit chance per shell | Allowed band |
|---|---|---|
| 9 km | 10% | 8–14% |
| 18 km | 4% | 3–5% |
| 27 km | 1% | 0.5–2% |

The builder chooses the curve. The 9 km and 27 km rows are estimates, not sourced combat figures. Small guns use the same curve scaled by their own maximum range, with 16-inch behaviour fixed by the table. Size, aspect, motion, darkness and damage modifiers stay. The builder records sources in `settings.py`.

Stage 2 tests that assume one shell per salvo or the old curve are updated.

Training still uses 3x, evaluation and replays 1x. After calibration, record hit rate, time to sink and decisive share for scripted duels, and confirm most battles still end decisively within the time limit. If they do not, report it before making recordings.

### 3. Rewards

Team rewards, zero-sum, divided by the average fleet point value so scenarios are comparable. All weights live in settings.

Pending shell hits do not record who fired them today. Each impact gains a shooter slot so damage can be credited to a ship; torpedoes already carry one. Collision damage is credited to no one.

| Signal | Starting weight |
|---|---|
| Damage: target value x hitpoint fraction removed (own losses negative) | 1.0 |
| Sinking bonus: target value | 0.25 |
| Information: share of enemy value you track minus share of yours they track | 0.001 per step |
| Battle end: win +1, loss −1 | 1.0 |
| Individual damage dealt and taken (not zero-sum) | 0.1 |

- "Track" means some ship of your side sees the enemy now.
- "Points destroyed" = sum of value x hitpoint fraction removed, from any cause.
- A draw is a difference of at most 1% of the average fleet value.
- A withdrawn ship keeps its damage and counts as neither sunk nor tracked. It can therefore protect a lead by leaving; watch for this in replays.

### 4. Policy interface

The policy and the scripts share one action space, so cloning has no conversion error.

| Head | Choices |
|---|---|
| Turn, relative to current heading (degrees) | −180, −90, −45, −20, −10, −5, 0, 5, 10, 20, 45, 90 |
| Speed | full astern, stop, one third, two thirds, full (of the ship's own class) |
| Main, secondary, torpedo target | hold, nearest, weakest, most expensive, or any currently seen enemy |

"Most damaged" is omitted: it resolves the same as "weakest". Unseen, dead and absent targets are masked.

**Inputs per ship:** its `ship_view` entity rows, its own weapon state, visible torpedoes, night flag and time remaining. Entity rows gain weapon attributes (maximum range, barrels and calibre per group): today nothing tells a policy how far a ship can shoot, which the parent design's "class as attributes" requires. Enemy attributes appear once sighted. Positions and headings are converted to the ship's own frame, plus its distance to each map edge. `Obs` gains night and time. Visible torpedoes are already shared across a side without delay; unchanged.

### 5. Scripted opponents

Each uses only that ship's inputs. With no contact, all steam for the map centre, or the newest contact.

| Script | Behaviour |
|---|---|
| Charge | Full speed at the nearest contact; all weapons on nearest |
| Gun line | Hold about 70% of main gun range, broadside; guns on nearest |
| Torpedo run | Close to 80% of torpedo range, fire, turn away; guns on nearest |
| Focus fire | Close in company; every weapon on weakest |

Ships without torpedoes treat Torpedo run as Gun line.

### 6. Recordings and imitation

- Run a round robin of the scripts (CPU, 3x). Clone only the one with the best win share; mixing four styles teaches an average of them. The others serve as opponents.
- Record that script's ships against all four: policy inputs, action, action masks and return-to-go, in compressed NumPy shards with a manifest (scenario, seeds, code commit, settings hash). Loading fails if the settings hash differs.
- Start with 5 million ship-decisions per scenario.
- Train the actor by cross-entropy and the critic on returns. Gate: the clone against its teacher loses at most 10 points more than it wins (in percent of battles).

### 7. Network and MAPPO

- One policy for all scenarios, independent of slot count: a shared per-entity encoder, attention over entities, a GRU, then the heads. Targets are scored per entity.
- Central critic over the full state, used only in training.
- Start around 128 wide. Flax and Optax, as an optional `train` install.
- MAPPO with GAE, auto-reset and masked dead ships. Batches alternate between scenarios' compiled sizes.
- Opponents: half drawn from the four scripts, half from the current policy and saved earlier versions, with random side assignment.
- Checkpoints are resumable and hold optimizer state and seeds.

### 8. Evaluation and pass

- Held-out seeds: 1,000,000,000 and up, never used in training or recording.
- Per script and scenario: 500 seeds, each played twice with sides swapped (1,000 battles), at 1x, taking the policy's most likely action.
- **Beats** = wins exceed losses with 95% one-sided confidence, scoring each seed as wins minus losses over its two games and testing that the mean is above zero.
- Report wins, draws, losses and points margin. Save a few replays per matchup.
- Also report script-vs-script results and policy-vs-itself by side.

### 9. Budget and hardware

Development and tests run on CPU. The owner runs training on the H100. Before training: run the benchmark on the H100, project the run, and stop if Stage 4 would need more than **6 of the 24 hours**. Recordings are made on CPU.

## Order of work and gates

| Step | Gate |
|---|---|
| Sizing and gunnery | Acceptance in 1; calibration table in 2 |
| Rewards, policy interface, scripts | Scripted battles: at least 80% make contact, over half decisive at 3x |
| Recordings and imitation | Clone gate in 6 |
| MAPPO and evaluation | On CPU, a short duel run raises the return against Charge; then H100 run passes 8 |

## Calls made by the author

Please check: the 6-hour cap; the reward weights; the draw margin; the hit-rate table; the action choices; cloning only one script; leaving night gun flashes out.

## Left to the builder

Module layout, hit-curve form, network sizes, training settings, file layout within shards, and script tuning.
