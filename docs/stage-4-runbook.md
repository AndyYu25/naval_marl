# Stage 4 Runbook: Evaluation, Imitation and Small-Scenario Training

**Branch:** `stage-4`  
**Goal:** Run the full Stage 4 pipeline on CPU, then hand off to the H100 owner for the final training run.  
**Budget:** ≤ 6 H100-hours total. Stop if projected hours exceed this cap.

## 1. Install & environment

```powershell
# Activate the conda env
Activate-Env naval-marl

# Install optional deps (flax+optax) if not already present
pip install --upgrade flax==0.12.12 optax==0.2.9 jax==0.12.2

# Set JAX cache dir ( speeds compilation on CPU )
$env:JAX_COMPILATION_CACHE_DIR='C:\Users\hydra\AppData\Local\Temp\opencode\jaxcache'
```

## 2. Benchmark decision-throughput (GPU if available, else CPU)

```powershell
# Measure decisions/second for both scenarios
python -m navalsim.bench --sized --scenario destroyer_duel --batch-size 128
python -m navalsim.bench --sized --scenario flotilla_action --batch-size 128
```

*Record the `decisions_per_second` value.  If using CPU, expect ~1200–1500 decisions/s per battle; the 6-H100-hour cap maps to ≈ 1.2M decision steps on CPU.*

## 3. Record teacher battles (CPU only)

```powershell
# Record destroyer_duel (5M ship-decisions, focus_fire teacher)
python -m navaltrain.record --scenario destroyer_duel --teacher focus_fire \
    --ship-decisions 5000000 --batch-size 32 --out recordings

# Record flotilla_action (5M ship-decisions, focus_fire teacher)
python -m navaltrain.record --scenario flotilla_action --teacher focus_fire \
    --ship-decisions 5000000 --batch-size 32 --out recordings
```

*If memory is tight (∼1.5 GB free), reduce `--ship-decisions` to 2 M per scenario and adjust the clone gate accordingly.  The clone gate requires at least 80 % contact and >50 % decisive at 3× multiplayer.*

## 4. Clone (imitation) the teacher

```powershell
# Train BC on both scenarios
python -m navaltrain.bc --recordings recordings \
    --scenarios destroyer_duel flotilla_action \
    --out checkpoints/bc.msgpack --steps 5000
```

*Gate: the clone must lose ≤ 10 percentage points more than it wins against the teacher on 500 held-out seeds.*

```powershell
# Verify the clone gate
python C:\Users\hydra\AppData\Local\Temp\opencode\gate_clone.py \
    --checkpoint checkpoints/bc.msgpack --scenario destroyer_duel \
    --teacher focus_fire --seeds 500 --out C:\Users\hydra\AppData\Local\Temp\opencode\gate_duel.json

python C:\Users\hydra\AppData\Local\Temp\opencode\gate_clone.py \
    --checkpoint checkpoints/bc.msgpack --scenario flotilla_action \
    --teacher focus_fire --seeds 500 --out C:\Users\hydra\AppData\Local\Temp\opencode\gate_flotilla.json
```

*Required: `wins_minus_losses_pct >= -10` on both scenarios.*

## 5. MAPPO training (CPU, short smoke run)

```powershell
# Smoke run: duel only, random weights, against Charge, 32 envs, 200 updates
python -m navaltrain.ppo --init checkpoints/bc.msgpack --out checkpoints/run1 \
    --updates 200 --num-envs 32 --script-share 0.5
```

*Required: mean episode return over the last 20 updates exceeds the first 20 (policy must learn to score hits against Charge).*

```powershell
# Full training run (both scenarios, alternating updates)
python -m navaltrain.ppo --init checkpoints/bc.msgpack --out checkpoints/run1 \
    --updates 10000 --scenarios destroyer_duel flotilla_action \
    --fixed-opponent charge
```

*Checkpoints are saved every 20 updates (`--snapshot-every 20`).  Resume with `--resume checkpoints/run1/checkpoint.msgpack`.*

## 6. Evaluation against held-out seeds

```powershell
# Evaluate the final checkpoint on 500 held-out seeds per scenario
python -m navaltrain.evaluate --checkpoint checkpoints/run1/checkpoint.msgpack \
    --scenario destroyer_duel --seeds 500 --teacher focus_fire \
    --out eval_report/duel

python -m navaltrain.evaluate --checkpoint checkpoints/run1/checkpoint.msgpack \
    --scenario flotilla_action --seeds 500 --teacher focus_fire \
    --out eval_report/flotilla
```

*Each evaluation runs 500 seeds × 2 sides = 1,000 battles at 1× speed, greedy action.*  
*Required: `wins_minus_losses_pct >= -10` and the paired t-test passes (t > 1.645).*

## 7. Runbook output summary

The pipeline produces the following artifacts, which the owner should archive:

| Artifact | Location | Description |
|---|---|---|
| `checkpoints/bc.msgpack` | repo root | Behaviour‑cloning checkpoint |
| `checkpoints/run1/checkpoint.msgpack` | repo root | MAPPO training checkpoint (resumable) |
| `recordings/` | repo root | Teacher battle shards + manifest |
| `eval_report/*.json` | repo root | JSON evaluation report (wins/draws/losses, points margin, t-stat) |
| `eval_report/*.md` | repo root | Human‑readable markdown summary |
| `eval_report/replays/` | repo root | 3 gzipped replay JSON files per scenario |
| `docs/progress.md` | repo root | Updated gate results and timing |
| `docs/stage-4-runbook.md` | repo root | This file (updated per run) |

## 8. H100 training (owner‑side)

> **Do not run this yourself unless you are the designated owner.**  
> The H100 run follows the same pipeline but on GPU.  Stage 4 passes when `evaluate` passes all four scripts (`charge`, `gun_line`, `torpedo_run`, `focus_fire`) on both scenarios with `wins_minus_losses_pct >= -10` and the paired t‑test t > 1.645.

Typical H100 workflow (≈6 hours total):

```powershell
# 1. Bench GPU throughput
python -m navalsim.bench --sized --device gpu --scenario destroyer_duel --batch-size 128
python -m navalsim.bench --sized --device gpu --scenario flotilla_action --batch-size 128

# 2. Record on GPU (optional, faster)
python -m navaltrain.record --scenario destroyer_duel --teacher focus_fire \
    --ship-decisions 5000000 --batch-size 64 --out recordings_gpu

# 3. Train BC + MAPPO on GPU
python -m navaltrain.bc --recordings recordings_gpu --out checkpoints/bc_gpu.msgpack --steps 5000
python -m navaltrain.ppo --init checkpoints/bc_gpu.msgpack --out checkpoints/run1_gpu \
    --updates 100000 --scenarios destroyer_duel flotilla_action

# 4. Evaluate on GPU‑produced checkpoint
python -m navaltrain.evaluate --checkpoint checkpoints/run1_gpu/checkpoint.msgpack \
    --scenario destroyer_duel --seeds 500 --teacher focus_fire --out eval_gpu/duel
python -m navaltrain.evaluate --checkpoint checkpoints/run1_gpu/checkpoint.msgpack \
    --scenario flotilla_action --seeds 500 --teacher focus_fire --out eval_gpu/flotilla
```

*Stop if projected hours > 6 based on measured GPU decision rate.*

## 9. Final checks before hand‑off

- [ ] `docs/progress.md` has clone‑gate tables for both scenarios
- [ ] `eval_report/*.json` shows `wins_minus_losses_pct >= -10` for both scenarios
- [ ] `eval_report/*.md` shows paired t‑test passed (t > 1.645)
- [ ] Three replays per scenario exist under `eval_report/replays/`
- [ ] `docs/stage-4-runbook.md` is committed and up‑to‑date
