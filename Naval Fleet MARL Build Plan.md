# Naval Fleet MARL Build Plan

Dec 22, 2026 · @Andy

## Goal and stages

The build runs in six stages, each with its own plan and a test it must pass. Stage 1 is detailed below; later plans are detailed once its speed measurements are in.

**Spec:** [Naval Fleet MARL Environment Design](https://claude.ai/artifact/Ebqo6xEuCZYAcA8Cr1tPEU)

**For agents running this plan:** use superpowers:subagent-driven-development or superpowers:executing-plans, task by task.

**Stack:** Python 3.11+, JAX, NumPy, PyYAML, pytest. The environment copies the JaxMARL interface but does not depend on the JaxMARL package. The viewer is plain HTML and JavaScript.

### Global constraints

- Sea: flat, calm, 150,000 × 150,000 m.
- Decision step 20 s; physics sub-step 2 s; battle limit 720 steps.
- Up to 50 ships a side; 100 fixed slots, with masks.
- Heading: 0 to 359 degrees, clockwise from north.
- Agents never choose or change a fleet.
- Friendly contacts are shared 60 s late. Ships fire only at what they see.
- Hit rates: 3× in training; 1× in evaluation and replay.
- Training: at most one H100 for 24 hours in total (assumed), plus CPU data collection.

### Stages

| Stage | Delivers | Passes when |
| --- | --- | --- |
| 1 | Scenarios, movement, sighting, basic replay | Tests pass and speed is measured |
| 2 | Gunnery, armor, damage | Duels give believable hit rates and outcomes |
| 3 | Torpedoes and collisions | Spreads hit as geometry predicts |
| 4 | Rewards, scripted fleets, imitation, MAPPO | Policy beats scripted opponents in small scenarios |
| 5 | All five scenarios and evaluation | Mirrored scenarios win about 50% from either end |
| 6 | Viewer polish | A large battle is clear and impressive to watch |

## Code layout

| File | Responsibility |
| --- | --- |
| `navalsim/schema.py` | Load and validate ship classes and scenarios |
| `navalsim/state.py` | State arrays and constants |
| `navalsim/draw.py` | Draw one battle from a scenario |
| `navalsim/movement.py` | Turning and speed |
| `navalsim/sighting.py` | Detection and delayed shared contacts |
| `navalsim/observe.py` | Build observations |
| `navalsim/env.py` | Reset and step |
| `navalsim/replay.py` | Write replay files |
| `viewer/index.html` | Draw a replay |
| `data/classes/`, `data/scenarios/` | YAML inputs |
| `bench/throughput.py` | Measure speed |

## Review focus

1. A scenario’s limits cannot fill a fleet: loading fails and names the limit.
2. A ship figure is impossible, such as turning radius 0 or armor quality 1.3: loading fails and names the field.
3. A random start puts ships off the map or on top of each other: every seed gives a legal start.
4. Empty or sunk slots leak into observations: they are masked and zeroed.
5. CPU and GPU runs drift apart: battle draws match exactly, and replays are written from the run itself, never re-simulated.

## Stage 1 tasks

Each task follows the same cycle: write the tests, run `pytest` and see them fail, implement, see them pass, commit. Positions are metres (x east, y north). Speeds are m/s inside the simulator.

### Task 1: Ship classes and scenarios

**Files:** `pyproject.toml`, `navalsim/schema.py`, `data/classes/*.yaml`, `data/scenarios/*.yaml`, `tests/test_schema.py`

**Produces:** `load_classes(dir) -> dict[str, ShipClass]`, `load_scenario(path, classes) -> Scenario`, `SchemaError(field, message)`

- `ShipClass` holds every movement, size and sighting figure in the spec. YAML gives speeds in knots; loading converts them.
- `Scenario` holds `name, mirrored, ships_per_side, pools, type_limits, formations, start_kinds, distance_m, night_share, time_limit_steps`.
- Weapon, armor and hitpoint fields are added in stage 2.
- Ship two real classes per type, each figure with its source in the file.
- Ship the five scenarios named in the spec.

```python
def test_rejects_zero_turn_radius():
    with pytest.raises(SchemaError, match="turn_radius_m"):
        load_classes(FIXTURES / "zero_radius")

def test_rejects_bad_armor_quality():
    with pytest.raises(SchemaError, match="belt_quality"):
        load_classes(FIXTURES / "quality_1_3")

def test_rejects_unfillable_fleet():
    with pytest.raises(SchemaError, match="type_limits"):
        load_scenario(FIXTURES / "caps_too_low.yaml", CLASSES)
```

### Task 2: Draw a battle

**Files:** `navalsim/state.py`, `navalsim/draw.py`, `tests/test_draw.py`

**Consumes:** `Scenario`. **Produces:** `compile_scenario(scenario, classes) -> ScenarioArrays`, `draw_battle(key, arrays) -> State`

- `State` arrays, length 100: `pos[100,2], heading_deg, speed, side, alive, withdrawn, class_stats[100,F], contact_history`, plus `night` and `t`. Slots 0–49 are side 0.
- `draw_battle` must work under `jax.jit` and `jax.vmap`.
- Formations: line ahead, line abreast, wedge; 500 m spacing.
- Opposed starts are 40–60 km apart, facing each other. Meeting starts use random headings and 20–60 km.

```python
def test_same_key_same_battle(arrays):
    assert_trees_equal(draw_battle(K(1), arrays), draw_battle(K(1), arrays))

def test_mirrored_is_point_reflection(mirrored):
    s = draw_battle(K(2), mirrored)
    n = mirrored.ships_per_side[0]
    assert_close(s.pos[50:50+n], 150_000 - s.pos[:n])
    assert_close(s.class_stats[50:50+n], s.class_stats[:n])
    assert_close(s.heading_deg[50:50+n], (s.heading_deg[:n] + 180) % 360)

def test_every_seed_is_legal(fleet_action):
    for s in (draw_battle(K(i), fleet_action) for i in range(1000)):
        assert in_map(s) and min_spacing(s) >= 400
        assert capital_ships(s, side=0) <= 12
```

### Task 3: Movement

**Files:** `navalsim/movement.py`, `tests/helpers.py`, `tests/test_movement.py`

**Produces:** `substep_move(state, heading_cmd_deg, speed_cmd_mps, dt) -> State`

- Turn the shorter way at `abs(speed) / turn_radius` radians per second.
- Use `accel_ahead` when the command exceeds current speed, else `accel_astern`. Clamp to class limits.
- A ship that crosses the map edge becomes `withdrawn` and stops.
- `helpers.one_ship(...)` uses a test class: 15 m/s maximum, 400 m radius, 0.1 m/s² both ways.

```python
def test_turn_rate():          # 10 m/s for 20 s
    assert run(one_ship(speed=10), heading=90, speed=10).heading == approx(28.648, abs=0.01)

def test_turns_shortest_way():
    assert run(one_ship(heading=350, speed=10), heading=10, speed=10).heading == approx(10)

def test_stopped_cannot_turn():
    assert run(one_ship(speed=0), heading=90, speed=0).heading == 0

def test_acceleration():
    assert run(one_ship(speed=0), heading=0, speed=10).speed == approx(2.0)

def test_straight_run():
    assert run(one_ship(speed=15), heading=0, speed=15).pos[1] - Y0 == approx(300)

def test_leaving_map_withdraws():
    assert run(one_ship(y=149_900, speed=15), heading=0, speed=15).withdrawn
```

### Task 4: Sighting and shared contacts

**Files:** `navalsim/sighting.py`, `tests/test_sighting.py`

**Produces:** `visible(state) -> bool[100,100]`, `update_contacts(state) -> State`, `shared_contacts(state) -> Contacts`

- Use the observer’s day or night radius. Friendlies are always visible.
- `Contacts` gives, per side and enemy slot, last known position, heading, speed, age in seconds and a known flag.
- Sharing lags by 3 decision steps. Night gun-flash detection arrives in stage 2.

```python
def test_radius_edge():       # radius 20_000
    assert visible(two_ships(19_999))[0, 50]
    assert not visible(two_ships(20_001))[0, 50]

def test_shared_contact_is_60s_late():
    s = scout_sees_enemy()
    assert not shared_contacts(advance(s, steps=2)).known[0, 50]
    c = shared_contacts(advance(s, steps=3))
    assert c.known[0, 50] and c.age_s[0, 50] == 60

def test_sunk_ships_are_never_seen():
    assert not visible(two_ships(1_000, enemy_alive=False))[0, 50]
```

### Task 5: Environment step and observations

**Files:** `navalsim/env.py`, `navalsim/observe.py`, `tests/test_env.py`

**Produces:** `NavalEnv(arrays).reset(key) -> (obs, state)`, `.step_env(key, state, actions) -> (obs, state, rewards, dones, infos)`

- Actions per ship: `heading` 0–359 and `speed` 0–74. Speed in metres per step is `(index - 25) * 10`, clamped to the class.
- Each step runs 10 sub-steps with `jax.lax.scan`.
- `obs` is shared tables, not a copy per ship: `ships[100,F]`, `contacts[2,100,F]`, `sees[100,100]`, `mask[100]`.
- Enemy health appears only as a damage tier. Rewards are zero until stage 4.

```python
def test_step_is_20_seconds(env):
    _, s = env.reset(K(0))
    assert env.step_env(K(1), s, hold(s))[1].t == 20

def test_empty_slots_are_zero(duel):
    obs, _ = duel.reset(K(0))
    assert not obs.mask[1] and not obs.ships[1].any()

def test_unseen_enemy_is_hidden(duel):
    obs, _ = duel.reset(K(0))        # starts beyond sight
    assert not obs.sees[0, 50] and not obs.contacts[0, 50].any()

def test_ends_at_time_limit(short_duel):   # limit 3 steps
    assert run_steps(short_duel, 3).dones["__all__"]
```

### Task 6: Replay and basic viewer

**Files:** `navalsim/replay.py`, `viewer/index.html`, `tests/test_replay.py`

**Produces:** `write_replay(path, frames, meta)`, `read_replay(path) -> (meta, frames)`

- Gzipped JSON, one frame per decision step: ship positions, headings, speeds, status and each side’s contacts.
- The viewer loads a file, pans, zooms, scrubs and toggles each side’s view.

```python
def test_replay_round_trip(tmp_path, three_frames):
    write_replay(tmp_path / "r.json.gz", three_frames, META)
    meta, frames = read_replay(tmp_path / "r.json.gz")
    assert meta == META and frames == three_frames
```

- [ ] Open a fleet-action replay in the viewer: 100 ships move, and the side toggle hides unseen enemies.

### Task 7: Measure speed

**Files:** `bench/throughput.py`, `tests/test_throughput.py`

**Produces:** `measure(env, n_envs, n_steps, seed) -> dict` with `battle_steps_per_s`, `agent_steps_per_s`, `backend`

```python
def test_reports_rates(duel):
    r = measure(duel, n_envs=2, n_steps=5, seed=0)
    assert r["battle_steps_per_s"] > 0 and r["backend"] in {"cpu", "gpu"}
```

- [ ] Run the fleet action on CPU and H100 and record both in `bench/results.md`.
- [ ] Compare the H100 figure with a proposed target of 5,000 battle steps per second, about 200 million steps in 12 hours. If it falls short, revisit physics detail before stage 2.

* [ ] Draw seeds 0 to 99 on both machines: class choices must match exactly, and positions within 1 m.

## Stages 2 to 6

| Task | Delivers | Key test |
| --- | --- | --- |
| 2.1 | Weapon, armor and hitpoint data | Bad firing arcs are rejected |
| 2.2 | Target orders, arcs, reload, ammunition | A gun never fires outside its arc or at an unseen ship |
| 2.3 | Hit chance, fire control, flight time | 3× setting triples expected hits, capped at certainty |
| 2.4 | Penetration, damage, tiers, sinking | Doubling calibre gives 8× penetrating damage |
| 2.5 | Night gun-flash sighting | A firing ship is seen beyond normal night radius |
| 3.1 | Torpedo spreads and lead angle | A straight-running target is hit; a turned one can escape |
| 3.2 | Collisions and friendly torpedo hits | Overlapping hulls damage both |
| 4.1 | Rewards | Damage and information terms sum to zero across sides |
| 4.2 | Scripted fleets: charge, line of battle, hold range | Each finishes every scenario without illegal orders |
| 4.3 | CPU recording and imitation training | Imitator picks the scripted target far more than chance |
| 4.4 | Attention policy with memory, central critic, MAPPO | A short run beats random play in the duel |
| 4.5 | Past-self opponents and scenario schedule | A resumed run continues from its checkpoint |
| 5.1 | Evaluation on held-out seeds | Training and evaluation seeds never overlap |
| 5.2 | Full 24-hour H100 run | Win rates reported for all five scenarios at 1× and 3× |
| 6.1 | Shell arcs, splashes, wakes, torpedoes, fire and smoke | A fleet action replays smoothly and reads clearly |

Stage 5 reports both hit-rate settings because a policy trained at 3× may behave differently at 1×.
