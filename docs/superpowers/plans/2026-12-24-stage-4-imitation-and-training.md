# Stage 4 Implementation Plan: Recordings, Imitation and Small-Scenario Training

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A policy that beats four scripted opponents on `destroyer_duel` and `flotilla_action`.

**Architecture:** First fix the simulator (size it to the scenario, fire every barrel, recalibrate hit rates, add rewards). Then add one shared action/input interface used by scripts and network. A new `navaltrain` package records the best script, clones it, trains with MAPPO and evaluates.

**Tech Stack:** Python 3.11+, JAX, NumPy, PyYAML, pytest; Flax and Optax in a new `train` extra.

**Spec:** `docs/superpowers/specs/2026-12-24-stage-4-imitation-and-training-design.md`

## Global Constraints

- Work on branch `stage-4`. First commit: the spec and this plan.
- Decision step 20 s, sub-step 2 s. Side 0 is slots `0..n-1`, side 1 is `n..2n-1`.
- Target codes stay `-1` hold, `100..103` shortcuts.
- Training hit multiplier 3.0; evaluation and replays 1.0.
- A policy or script sees nothing `ship_view` would hide.
- `navalsim` must not import Flax or Optax.
- Do not edit `data/classes/*.yaml`.
- Held-out evaluation seeds start at 1,000,000,000.
- Stage 4 training uses at most 6 H100-hours.
- After each task, the whole suite passes: `python -m pytest -q`. Existing tests change only where a task says so.

## Review Focus

1. Shells in flight toward a ship that then leaves the map: they do no damage (Task 2).
2. `step_env` called after the battle has ended: zero reward, no second win bonus (Task 5).
3. No visible enemy, no torpedoes, or a ship alone: network outputs stay finite (Task 10).
4. `Sizes` smaller than the scenario's fleets: `ValueError` naming both numbers (Task 1).
5. A ship with no torpedo or secondary mount: only "hold" is allowed, and scripts still run (Tasks 6, 7).

## File Structure

| File | Responsibility |
|---|---|
| `navalsim/sizes.py` (new) | Static array sizes per scenario |
| `navalsim/reward.py` (new) | Team and individual rewards |
| `navalsim/policy_io.py` (new) | Action space, per-ship inputs, masks |
| `navalsim/scripts.py` (new) | Four scripted policies |
| `navalsim/match.py` (new) | Play batches of battles between two policies |
| `navaltrain/record.py` (new) | Round robin and recording shards |
| `navaltrain/network.py` (new) | Actor and critic |
| `navaltrain/bc.py` (new) | Imitation |
| `navaltrain/ppo.py` (new) | MAPPO, opponent pool, checkpoints |
| `navaltrain/evaluate.py` (new) | Pass test and report |

---

### Task 1: Size the simulator to the scenario

**Files:**
- Create: `navalsim/sizes.py`
- Modify: `navalsim/state.py`, `draw.py`, `env.py`, `observe.py`, `combat.py`, `demo.py`
- Test: `tests/test_sizes.py`, `tests/helpers.py`

**Interfaces:**
- Produces:
  - `Sizes(NamedTuple)`: `ships_per_side=50, torpedoes_per_side=512, obs_torpedoes=64, impacts=256`; property `ships`. Hashable Python ints, never traced.
  - `sizes_for(scenario, classes) -> Sizes`
  - `draw_battle(key, arrays, sizes=Sizes()) -> State`
  - `NavalEnv(arrays, training_multiplier=3.0, sizes=Sizes())`, `.sizes`, `.num_agents == sizes.ships`
  - `helpers.duel_env(sizes=Sizes(), training_multiplier=3.0, **scenario_changes) -> NavalEnv`

`sizes_for` rule: `n = max(ships_per_side)`; `obs_torpedoes = 16 if n <= 10 else 64`; `torpedoes_per_side = min(512, max(obs_torpedoes, n * most torpedo ammunition of any pooled class))`; `impacts = 256`.

- [ ] **Step 1: Write the failing tests**

```python
def test_sizes_for_small_scenarios():
    assert sizes_for(DUEL, CLASSES) == Sizes(1, 20, 16, 256)
    assert sizes_for(FLOTILLA, CLASSES) == Sizes(5, 100, 16, 256)

def test_small_state_shapes():
    _, s = duel_env(sizes=Sizes(1, 20, 16, 256)).reset(K(0))
    assert s.pos.shape == (2, 2) and s.torpedoes.alive.shape == (40,)

def test_same_seed_same_battle_at_any_size():
    # run 60 steps of charge-the-centre, fire-nearest, at Sizes(1,...) and Sizes()
    for small, full in ((0, 0), (1, 50)):
        assert_allclose(a.pos[small], b.pos[full], atol=1e-5)
        assert_allclose(a.health[small], b.health[full], atol=1e-5)
        assert a.mount_ammo[small].tolist() == b.mount_ammo[full].tolist()

def test_sizes_too_small_is_rejected():
    with pytest.raises(ValueError, match="1.*5"):
        NavalEnv(FLOTILLA_ARRAYS, sizes=Sizes(1, 100, 16, 256))
```

- [ ] **Step 2: Run** `python -m pytest tests/test_sizes.py -q`. Expected: FAIL, no module `navalsim.sizes`.
- [ ] **Step 3: Implement.** Take ship counts from array shapes (`state.pos.shape[0]`) inside step code; `SIDE` and `MAX_SHIPS` stay only as full-size defaults. `observe` uses `state.side` and takes `obs_torpedoes` from `observe(state, obs_torpedoes=64)`. `empty_history(n=MAX_SHIPS)`.
- [ ] **Step 4: Make random draws independent of size.** Class draws use `fold_in(key, i)`. Gun-fire keys are `fold_in(fold_in(fold_in(key, side), index_within_side), mount)`.
- [ ] **Step 5: Run** the whole suite. Expected: PASS. A test that depended on a particular seed's old battle gets a new expected value, noted in the commit message.
- [ ] **Step 6: Commit** `feat: size simulator arrays to the scenario`

### Task 2: Vectorized impact queue with shooters and drop counts

**Files:**
- Modify: `navalsim/combat.py`, `torpedoes.py`, `state.py`, `draw.py`, `env.py`
- Test: `tests/test_combat.py`, `tests/test_stage2_integration.py`

**Interfaces:**
- Produces:
  - `ImpactQueue` gains `shooter: [cap] int32` (-1 unknown); `schedule_impact(queue, target, damage_hp, arrival_time_s, shooter=-1)`
  - `enqueue_hits(queue, hit, target, damage_hp, arrival_s, shooter) -> (queue, dropped)`; inputs `[ships, mounts]`
  - `State.dropped_impacts`, `State.dropped_torpedoes`: cumulative int32 scalars
  - `info["dropped_impacts"]`, `info["dropped_torpedoes"]`: per step

- [ ] **Step 1: Write the failing tests**

```python
def test_enqueue_matches_sequential_scheduling():
    # random hit matrix over a queue with some slots already pending
    assert_trees_equal(enqueue_hits(q, *args)[0], schedule_one_by_one(q, *args))

def test_full_queue_counts_drops():
    _, dropped = enqueue_hits(empty_impact_queue(2), *five_hits)
    assert dropped == 3

def test_shells_in_flight_miss_a_withdrawn_ship():
    state = queued_hit(target=50, damage_hp=500, arrival_time_s=10)
    state = state._replace(withdrawn=state.withdrawn.at[50].set(True))
    after = resolve_due_impacts(state, 10.0)
    assert after.health[50] == 1.0 and not after.impacts.pending.any()
```

- [ ] **Step 2: Run** `python -m pytest tests/test_combat.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `enqueue_hits`, replacing `_enqueue_hits` and its nested scan. Flatten in ship-then-mount order; the k-th hit takes the k-th free slot:

```python
h = hit.reshape(-1)
rank = jnp.cumsum(h) - 1
free = jnp.argsort(queue.pending, stable=True)      # free slots first, in order
ok = h & (rank < (~queue.pending).sum())
slot = jnp.where(ok, free[jnp.clip(rank, 0, free.size - 1)], free.size)
# write each field with .at[slot].set(value, mode="drop")
```

- [ ] **Step 4: Void impacts on withdrawn ships** in `resolve_due_impacts`. Count torpedo drops in `launch_torpedo_salvos` as eligible minus inserted.
- [ ] **Step 5: Run** the suite. Expected: PASS.
- [ ] **Step 6: Commit** `feat: vectorized impact queue with shooter and drop counts`

### Task 3: Fire every barrel

**Files:**
- Modify: `navalsim/combat.py` (`fire_substep`), `state.py`, `draw.py`, `env.py`
- Test: `tests/test_stage2_integration.py`

**Interfaces:**
- Consumes: `enqueue_hits` (Task 2).
- Produces: one impact per salvo whose `damage_hp` sums all its hits; cumulative `State.shells_fired`, `State.shell_hits` (`[2]`, by firing side), reported per step in `info` under the same names.

- [ ] **Step 1: Write the failing tests** (`training_multiplier=1e6` forces probability 1; `nine_gun_duel` is a hand-built state with one 9-barrel 16-inch mount and an unarmored target)

```python
def test_salvo_fires_every_barrel():
    after = fire(nine_gun_duel(), training_multiplier=1e6)
    assert after.impacts.pending.sum() == 1
    assert after.impacts.damage_hp.sum() == pytest.approx(9 * 16**3)

def test_salvo_spends_one_round_per_barrel():
    assert fire(nine_gun_duel()).mount_ammo[0, 0] == before - 1

def test_hit_count_follows_binomial():
    # p set to about 0.3, 2000 keys: mean hits per salvo within 2.7 ± 0.15
```

```python
def test_shell_counters():
    _, s2, _, _, info = env.step_env(K(1), nine_gun_duel_state, fire_actions)
    assert info["shells_fired"].tolist() == [9, 0]
```

- [ ] **Step 2: Run** `python -m pytest tests/test_stage2_integration.py -q`. Expected: the first test FAILS with damage 4096.
- [ ] **Step 3: Implement.** `hits ~ Binomial(barrels, p_hit)`, `deck_hits ~ Binomial(hits, p_deck)`; damage is deck hits times deck damage plus the rest times belt damage. Use the per-mount keys from Task 1. Ammunition logic is unchanged.
- [ ] **Step 4: Run** the suite. Expected: PASS; update Stage 2 tests that assume one shell.
- [ ] **Step 5: Commit** `fix: gun salvos fire every barrel`

### Task 4: Calibrate hit rates

**Files:**
- Modify: `navalsim/settings.py`, `navalsim/combat.py` (`hit_probability`)
- Test: `tests/test_combat.py`

**Interfaces:**
- Produces: `HIT_CURVE_RANGE_FRACTION = (0.0, 0.2308, 0.4615, 0.6923, 1.0)`, `HIT_CURVE_BASE = (0.15, 0.0444, 0.0178, 0.0044, 0.0)`; `hit_probability` keeps its signature.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("range_m,low,high", [
    (9_000, .08, .14), (18_000, .03, .05), (27_000, .005, .02)])
def test_battleship_hit_rate_matches_calibration(range_m, low, high):
    p = hit_probability(range_m, 39_000, target_length_m=270, target_beam_m=33,
                        target_aspect_deg=90, target_speed_mps=0,
                        held_target_s=150, training_multiplier=1)
    assert low <= p <= high
```

- [ ] **Step 2: Run** `python -m pytest tests/test_combat.py -q`. Expected: FAIL, about 0.6 at 9 km.
- [ ] **Step 3: Implement** the base as `jnp.interp` over the two settings tuples; keep every other modifier. In a comment, cite https://dionysus.biz/NavalGunnery.html (secondary source) for 18 km and mark 9 km, 27 km and point-blank as estimates.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Commit** `fix: calibrate gun hit curve to recorded actions`

### Task 5: Damage credit, rewards and battle end

**Files:**
- Create: `navalsim/reward.py`
- Modify: `navalsim/state.py`, `draw.py`, `damage.py`, `combat.py`, `torpedoes.py`, `env.py`, `settings.py`
- Test: `tests/test_reward.py`

**Interfaces:**
- Consumes: `ImpactQueue.shooter` (Task 2).
- Produces:
  - `State.damage_credit: [ships]` cumulative points (value x hitpoint fraction); `State.done: bool`
  - `credit_damage(shooter, target, damage_each, side, health_before, health_after, point_value) -> [ships]`: splits the hitpoints actually removed by each shooter's share; negative on own side; shooter -1 ignored
  - `team_reward(before, after) -> [2]`, `ship_reward(before, after, team) -> [ships]`, `points_destroyed(state) -> [2]` (index = destroying side), `outcome(state) -> [2]` in {-1, 0, 1}
  - `REWARD_DAMAGE=1.0, REWARD_SINK=0.25, REWARD_INFO=0.001, REWARD_WIN=1.0, REWARD_INDIVIDUAL=0.1, DRAW_MARGIN=0.01`
  - `step_env` returns `ship_reward`; `info["team_reward"]`

`V` is the mean of the two fleets' total point values. Team reward for side s, all divided by `V`: damage x (enemy value removed − own removed) this step; sink x (enemy value sunk − own sunk); plus, not divided, info x (share of enemy value side s sees now − the reverse); plus win/loss at the first done step. Ship reward = its team's reward + individual x (credit gained − value it lost) / V. Empty slots get 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_team_reward_is_zero_sum():      # after 100 scripted steps
    assert_allclose(team[:, 0], -team[:, 1], atol=1e-6)

def test_sinking_pays_damage_bonus_and_win():   # equal values, last enemy sunk from full health
    assert team[0] == pytest.approx(1.0 + 0.25 + 1.0 + info_term, abs=1e-6)

def test_small_points_difference_is_a_draw():   # difference 0.5% of V
    assert outcome(state).tolist() == [0, 0]

def test_overkill_credit_is_split_and_capped():
    # 100 hp left, shooters deal 300 and 100: credits 0.75 and 0.25 of the 100 hp

def test_no_reward_after_done():
    _, s2, r, _, info = env.step_env(K(9), finished_state, hold)
    assert not r.any() and not info["team_reward"].any()
```

- [ ] **Step 2: Run** `python -m pytest tests/test_reward.py -q`. Expected: FAIL, no module `navalsim.reward`.
- [ ] **Step 3: Implement.** Gun impacts and torpedo hits call `credit_damage`; collisions credit no one. `done` latches. Update tests that assert zero rewards.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: stage 4 rewards`

### Task 6: Policy interface

**Files:**
- Create: `navalsim/policy_io.py`
- Modify: `navalsim/observe.py`, `state.py`, `draw.py`
- Test: `tests/test_policy_io.py`

**Interfaces:**
- Produces:
  - `State.class_weapons: [ships, 3, 3]` (per group: max range, total barrels, max calibre), `State.time_limit_s`
  - Entity features gain `{main,secondary,torpedo}_{range,barrels,calibre}`, scaled by 40,000 m, 20, 18 in; `Obs.night`, `Obs.time_left` (remaining seconds / 14,400)
  - `TURN_DEG = (-180,-90,-45,-20,-10,-5,0,5,10,20,45,90)`; speed choices `0` astern, `1` stop, `2` one third, `3` two thirds, `4` full
  - target choice: `0` hold, `1` nearest, `2` weakest, `3` most expensive, `4+k` enemy k (index within enemy side)
  - `PolicyAction(turn[ships], speed[ships], target[ships, 3])`
  - `ShipInputs(own[ships, O], entities[ships, ships, E], present[ships, ships], torpedoes[ships, T, F], target_mask[ships, 3, 4+n])`
  - `ship_inputs(obs) -> ShipInputs`; `to_env_actions(action, obs) -> dict`; `OWN`, `ENTITY`, `TORP`: name-to-column dicts

Entities are ordered own side first, then enemy, each by index within side, in the ship's own frame (`forward_m`, `starboard_m` / 20,000; relative heading sin/cos), with `is_self`, `seen_now` and `age`. `own` holds speed, heading sin/cos, health, ammunition and ready time per group, distances to the four map edges, night and time left.

- [ ] **Step 1: Write the failing tests**

```python
def test_ego_frame():            # ship heading 90, enemy 5 km due east
    assert entity(i=0, j=enemy)["forward_m"] == pytest.approx(5000/20000)
    assert entity(i=0, j=enemy)["starboard_m"] == pytest.approx(0, abs=1e-6)

def test_unseen_enemy_leaks_nothing():
    a, b = states_differing_only_in_unseen_enemy
    assert_trees_equal(ship_inputs(observe(a)), ship_inputs(observe(b)))

def test_unseen_enemy_cannot_be_targeted():
    assert m[0, :, 1:].sum() == 0 and m[0, :, 0].all()

def test_missing_weapon_group_only_holds():   # no torpedo mount
    assert m[0, 2].tolist() == [True] + [False] * (3 + n)

def test_to_env_actions():       # heading 350, turn bin 10 deg, "full", enemy 0
    assert out["heading"][0] == 0 and out["speed"][0] == 25 + round(ahead_mps * 2)
    assert out["weapon_target"][0, 0] == n

def test_weapon_range_visible_once_sighted():
    assert entity(i=0, j=enemy)["main_range"] == pytest.approx(15000/40000)
```

- [ ] **Step 2: Run** `python -m pytest tests/test_policy_io.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement,** building only from `Obs` and `ship_view`, never from `State`.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: shared policy input and action interface`

### Task 7: Scripted opponents

**Files:**
- Create: `navalsim/scripts.py`
- Test: `tests/test_scripts.py`

**Interfaces:**
- Consumes: `ShipInputs`, `PolicyAction` (Task 6).
- Produces: `charge`, `gun_line`, `torpedo_run`, `focus_fire`, each `(params, carry, inputs, key) -> (PolicyAction, carry)`; `SCRIPTS: dict[str, fn]`.

Shared rules: the contact is the nearest enemy seen now, else the one with the smallest age, else the map centre. Turns use the `TURN_DEG` bin closest to the wanted relative bearing. An unavailable target choice becomes hold.

| Script | Movement | Targets |
|---|---|---|
| `charge` | Full speed at the contact | all nearest |
| `gun_line` | R = main range. Beyond 0.75 R close at full; inside 0.65 R steer away at full; otherwise the nearer broadside at two thirds | guns nearest, torpedoes hold |
| `torpedo_run` | R = torpedo range. Beyond 0.8 R close at full; inside, keep closing until tubes have fired (reload running), then steer away. No torpedo ammunition: as `gun_line` | all nearest |
| `focus_fire` | Full speed at the contact nearest the centroid of friendly ships | all weakest |

- [ ] **Step 1: Write the failing tests:** one per table row giving a hand-built state and the expected `turn`, `speed` and `target`; plus

```python
@pytest.mark.parametrize("name", SCRIPTS)
def test_script_handles_no_contact_and_no_torpedoes(name):
    act = SCRIPTS[name](None, None, inputs_without_contact, K(0))[0]
    assert (act.target == 0).all() and TURN_DEG[act.turn[0]] == expected_turn_to_centre
```

- [ ] **Step 2: Run** `python -m pytest tests/test_scripts.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** as pure JAX over `ShipInputs`.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: four scripted opponents`

### Task 8: Match runner, simulator gate and throughput

**Files:**
- Create: `navalsim/match.py`
- Modify: `navalsim/bench.py`
- Test: `tests/test_match.py`, `tests/test_bench.py`

**Interfaces:**
- Produces:
  - `play(env, policies, params, keys) -> MatchResult`; `policies = (side0_fn, side1_fn)`; each sees all ships and only its side's actions are used
  - `MatchResult(outcome[B,2], points[B,2], contact[B] bool, decisive[B] bool, duration_s[B], hits_by_side, shells_by_side)`
  - `round_robin(env, names, seeds) -> table`, CLI `python -m navalsim.match --scenario destroyer_duel --seeds 256 --multiplier 3`
  - `bench --sized`: uses `sizes_for` and `charge` for both sides

Decisive means the outcome is not a draw.

- [ ] **Step 1: Write the failing tests:** same keys give the same result; swapping the policies of a mirrored seed negates `outcome` in distribution (64 seeds, mean difference under 0.25); `bench --sized` reports `allocated_slots == 2` for the duel.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** with one jitted `lax.scan`, freezing each battle once done.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Gate the simulator.** Run `python -m navalsim.bench --sized --scenario destroyer_duel --batch-size 128`. Required: `decisions_per_second >= 500` on the 2-core CPU. Run the round robin for both scenarios at 3x and 1x. Required at 3x: contact ≥ 80%, decisive > 50%, zero dropped impacts and torpedoes. Record the tables, hit rate and time to sink in `docs/progress.md`. **If a gate fails, stop and report before Task 9.**
- [ ] **Step 6: Commit** `feat: match runner and simulator gate results`

### Task 9: Recordings

**Files:**
- Create: `navaltrain/__init__.py`, `navaltrain/record.py`
- Modify: `pyproject.toml` (add package; extra `train = ["flax", "optax"]`), `.gitignore` (`recordings/`, `checkpoints/`)
- Test: `tests/test_record.py`

**Interfaces:**
- Consumes: `play`, `round_robin`, `SCRIPTS`, `ShipInputs`.
- Produces:
  - `settings_hash(scenario_name) -> str` (sha256 over public `navalsim.settings` constants, class YAML files, scenario YAML)
  - `global_state(state) -> [ships, G]` full-truth features for the critic
  - `record(scenario, teacher, opponents, out_dir, ship_decisions=5_000_000, seed=0)`
  - `load_shards(dir, scenario) -> iterator[Batch]`; `Batch(inputs, global_state, action, alive, reset, returns)`, time-major sequences

Shards are compressed `.npz`: inputs `float16`, actions `int8`, masks `bool`, only the teacher's ships. Returns use the discount from `ppo` config, default 0.999. `manifest.json` holds scenario, teacher, seeds, commit and `settings_hash`. The teacher is the script with the highest win share (draws count half) across both scenarios, and plays each side equally.

- [ ] **Step 1: Write the failing tests**

```python
def test_recorded_action_matches_teacher(tmp_path):
    assert_trees_equal(teacher(inputs_from_shard).turn, batch.action.turn)

def test_settings_change_refuses_to_load(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REWARD_SINK", 0.5)
    with pytest.raises(ValueError, match="settings_hash"):
        next(load_shards(tmp_path, "destroyer_duel"))

def test_sequences_start_with_reset(tmp_path):
    assert batch.reset[0].all()
```

- [ ] **Step 2: Run** `python -m pytest tests/test_record.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** with CLI `python -m navaltrain.record --scenario flotilla_action --out recordings/`.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Commit** `feat: scripted battle recordings`

### Task 10: Network and imitation

**Files:**
- Create: `navaltrain/network.py`, `navaltrain/bc.py`
- Test: `tests/test_network.py`, `tests/test_bc.py`

**Interfaces:**
- Produces:
  - `Actor(width=128, heads=4, layers=2)`: `(inputs, carry, reset) -> (logits, carry)`; `logits.turn [..., 12]`, `.speed [..., 5]`, `.target [..., 3, 4+n]` already masked
  - `Critic(width=128)`: `(global_state, side) -> value`
  - `as_policy(actor, greedy) -> policy fn` for `play`
  - `train_bc(batches, key, steps) -> params`; checkpoint `checkpoints/bc.msgpack`

Per-ship entity encoder, self-attention with a presence mask, masked-mean pool with torpedoes and `own`, GRU, heads. Enemy-k target logits come from that enemy's entity embedding, so parameters do not depend on `n`.

- [ ] **Step 1: Write the failing tests**

```python
def test_same_params_work_at_duel_and_flotilla_size(): ...   # init at n=1, apply at n=5

def test_finite_with_nothing_visible():
    logits, carry = actor.apply(p, empty_inputs, carry0, reset)
    assert all(jnp.isfinite(softmax(x)).all() for x in logits)

def test_masked_choices_have_zero_probability(): ...

def test_bc_overfits_a_small_batch():
    assert accuracy_after_200_steps > 0.95
```

- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Loss is cross-entropy over the three heads on live ships plus 0.5 x value error on returns; Adam 3e-4.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Gate the clone.** Record and train both scenarios, then `python -m navalsim.match` clone against teacher, 500 seeds. Required: wins − losses ≥ −10 percentage points. Record the result in `docs/progress.md`; if it fails, report before Task 11.
- [ ] **Step 6: Commit** `feat: actor, critic and imitation`

### Task 11: MAPPO

**Files:**
- Create: `navaltrain/ppo.py`
- Test: `tests/test_ppo.py`

**Interfaces:**
- Consumes: `Actor`, `Critic`, `SCRIPTS`, `settings_hash`, `NavalEnv`, `sizes_for`.
- Produces:
  - `PPOConfig`: `num_envs=1024, rollout_steps=64, gamma=0.999, gae_lambda=0.95, clip=0.2, lr=3e-4, epochs=4, minibatches=8, entropy=0.01, script_share=0.5, snapshot_every=20, snapshots=8`
  - `train(config, init_from, out_dir, updates, resume=None)`; CLI `python -m navaltrain.ppo --init checkpoints/bc.msgpack --out checkpoints/run1`
  - Checkpoint: actor, critic, optimizer, opponent snapshots, key, update count, `settings_hash`; `metrics.jsonl` per update

Updates alternate between the two scenarios. Each environment draws an opponent (script with probability 0.5, else current or saved policy) and a side at reset. Loss masks dead and absent ships. Only the learner's ships train.

- [ ] **Step 1: Write the failing tests:** GAE against a hand computation with a `done` inside the rollout; finished environments auto-reset with a zeroed GRU carry; resuming reproduces the next update's metrics exactly; resume with a changed `settings_hash` raises `ValueError`.
- [ ] **Step 2: Run** `python -m pytest tests/test_ppo.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement,** jitted rollout and update, one compiled function per scenario size.
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Smoke run** on CPU: duel only, from random weights, against `charge`, 32 envs, 200 updates. Required: mean episode return over the last 20 updates exceeds the first 20.
- [ ] **Step 6: Commit** `feat: MAPPO training`

### Task 12: Evaluation and H100 runbook

**Files:**
- Create: `navaltrain/evaluate.py`, `docs/stage-4-runbook.md`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `paired_test(scores) -> (mean, t, passed)`; `scores[seed]` = wins − losses over the two swapped games; passes when `t > 1.645`, or all scores equal and positive
  - `evaluate(checkpoint, scenario, seeds=500) -> report`; CLI writes JSON, a Markdown table and three replays per matchup

The report has wins, draws, losses and points margin per script, the script round robin, and policy-vs-itself by side. Runs at 1x, greedy, seeds from 1,000,000,000.

- [ ] **Step 1: Write the failing tests**

```python
def test_all_draws_do_not_pass():
    assert not paired_test(np.zeros(500))[2]

def test_clear_margin_passes():
    assert paired_test(np.r_[np.ones(100), np.zeros(400)])[2]

def test_evaluation_seeds_are_held_out():
    assert eval_seeds(500).min() >= 1_000_000_000
```

- [ ] **Step 2: Run** `python -m pytest tests/test_evaluate.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the suite. Expected: PASS.
- [ ] **Step 5: Write the runbook** with exact commands for the owner: install, `bench --device gpu --sized` for both scenarios, projected hours = planned decision steps / measured rate (stop above 6), record on CPU, imitate, train, resume, evaluate, and what to send back (`metrics.jsonl`, report, replays).
- [ ] **Step 6: Commit** `feat: stage 4 evaluation and runbook`
- [ ] **Step 7: Owner runs the H100 training.** Stage 4 passes when `evaluate` passes all four scripts on both scenarios. Watch the saved replays for quirk exploits, including leaving the map to protect a lead.
