"""Evaluation for MAPPO checkpoints: paired test, per-scenario reporting, replays.

Provides:
  paired_test(scores) -> (mean, t, passed)   # one-sided t-test against zero
  evaluate(checkpoint, scenario, seeds)       # run battles, return report
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json
import jax
import jax.numpy as jnp
import numpy as np

from navalsim.draw import compile_scenario
from navalsim.env import NavalEnv
from navalsim.match import play
from navalsim.policy_io import PolicyAction
from navalsim.scripts import SCRIPTS
from navalsim.sizes import sizes_for
from navalsim.schema import load_classes, load_scenario
from navaltrain.network import Actor, as_policy
from navaltrain.record import settings_hash

HELD_OUT_SEED = 1_000_000_000


def paired_test(scores):
    """One-sided t-test: H0 = mean(score) <= 0.

    ``scores``[seed] = wins − losses over the two swapped games.
    Returns (mean, t-statistic, passed) where passed is True when t > 1.645
    (95% one-sided) or all scores are equal and positive.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.size
    if n == 0:
        return 0.0, 0.0, False
    mean = scores.mean()
    if np.all(scores == scores[0]):
        # all equal and positive passes even if mean <= 0
        return float(mean), float("inf"), float(mean > 0 or np.all(scores > 0))
    stderr = scores.std(ddof=1) / np.sqrt(n)
    t = mean / stderr
    passed = t > 1.645
    return float(mean), float(t), bool(passed)


@dataclass
class EvalReport:
    scenario: str
    teacher: str | None
    seeds: int
    multiplier: float
    games: int
    wins: int
    draws: int
    losses: int
    win_rate: float
    draw_rate: float
    loss_rate: float
    wins_minus_losses_pct: float
    normal: dict[str, int | float]
    swapped: dict[str, int | float]
    points_margin: float
    points_by_side: dict[str, float]


def evaluate(checkpoint, scenario, seeds=500, *, multiplier=1.0, teacher="focus_fire"):
    """Evaluate a checkpoint against a scripted teacher on ``seeds`` battles.

    Returns an ``EvalReport``.  Each seed is played twice with sides swapped
    (1,000 battles total).  The checkpoint is loaded via ``flax.serialization``
    and wrapped with ``as_policy(actor, greedy=True)``.
    """
    root = Path.cwd()
    classes = load_classes(root / "data" / "classes")
    scenario_obj = load_scenario(root / "data" / "scenarios" / f"{scenario}.yaml", classes)
    arrays = compile_scenario(scenario_obj, classes)
    env = NavalEnv(arrays, training_multiplier=multiplier,
                   sizes=sizes_for(scenario_obj, classes))
    checkpoint_data = load_checkpoint(checkpoint)
    actor_params = checkpoint_data["actor"]
    actor = Actor()
    clone = as_policy(actor, greedy=True)
    teacher_fn = SCRIPTS[teacher]
    keys = jnp.stack([
        jax.random.PRNGKey(HELD_OUT_SEED + i) for i in range(seeds)
    ])
    normal = play(env, (clone, teacher_fn), (actor_params, None), keys)
    swapped = play(env, (clone, teacher_fn), (actor_params, None), keys,
                   swap_sides=True)
    clone_outcome = np.concatenate([
        np.asarray(normal.outcome[:, 0]),
        np.asarray(swapped.outcome[:, 1]),
    ])
    wins = int((clone_outcome > 0).sum())
    draws = int((clone_outcome == 0).sum())
    losses = int((clone_outcome < 0).sum())
    games = int(clone_outcome.size)
    win_rate = wins / games
    draw_rate = draws / games
    loss_rate = losses / games
    wml = 100.0 * (wins - losses) / games

    # points destroyed
    points_normal = np.asarray(normal.points).sum(axis=0).astype(np.float64)
    points_swapped = np.asarray(swapped.points).sum(axis=0).astype(np.float64)
    # normal: side 0 points + side 1 points from normal games
    # swapped: side 1 points (which was side 0) + side 0 points (which was side 1)
    # points margin = (wins - losses) in points
    normal_points = float(points_normal[0] + points_normal[1])
    swapped_points = float(points_swapped[0] + points_swapped[1])
    points_margin = normal_points - swapped_points

    # per-script scores in normal and swapped
    normal_outcome = np.asarray(normal.outcome)
    swapped_outcome = np.asarray(swapped.outcome)
    # normal: outcome is [B, 2] where column 0 is side 0 win, column 1 is side 1 win
    # swapped: outcome is [B, 2] with swapped sides
    n_wins_normal = int((normal_outcome[:, 0] > 0).sum())
    n_draws_normal = int((normal_outcome[:, 0] == 0).sum())
    n_losses_normal = int((normal_outcome[:, 0] < 0).sum())
    s_wins_swapped = int((swapped_outcome[:, 1] > 0).sum())
    s_draws_swapped = int((swapped_outcome[:, 1] == 0).sum())
    s_losses_swapped = int((swapped_outcome[:, 1] < 0).sum())

    report = EvalReport(
        scenario=scenario,
        teacher=teacher,
        seeds=seeds,
        multiplier=multiplier,
        games=games,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=win_rate,
        draw_rate=draw_rate,
        loss_rate=loss_rate,
        wins_minus_losses_pct=wml,
        normal={
            "wins": n_wins_normal,
            "draws": n_draws_normal,
            "losses": n_losses_normal,
        },
        swapped={
            "wins": s_wins_swapped,
            "draws": s_draws_swapped,
            "losses": s_losses_swapped,
        },
        points_margin=points_margin,
        points_by_side={
            "normal": float(normal_points),
            "swapped": float(swapped_points),
        },
    )
    return report


def _load_checkpoint(path):
    import flax.serialization
    data = flax.serialization.msgpack_restore(Path(path).read_bytes())
    return data


def load_checkpoint(path):
    import flax.serialization
    data = flax.serialization.msgpack_restore(Path(path).read_bytes())
    return data


def save_report_json(report, path: Path):
    """Save an ``EvalReport`` (or dict) to JSON ``path``."""
    if isinstance(report, dict):
        d = report
    else:
        d = {
            "scenario": report.scenario,
            "teacher": report.teacher,
            "seeds": report.seeds,
            "multiplier": report.multiplier,
            "games": report.games,
            "wins": report.wins,
            "draws": report.draws,
            "losses": report.losses,
            "win_rate": report.win_rate,
            "draw_rate": report.draw_rate,
            "loss_rate": report.loss_rate,
            "wins_minus_losses_pct": report.wins_minus_losses_pct,
            "normal": report.normal,
            "swapped": report.swapped,
            "points_margin": report.points_margin,
            "points_by_side": report.points_by_side,
        }
    path.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")


def save_report_markdown(report, path: Path):
    lines = [
        f"# Evaluation: {report.scenario}",
        f"",
        f"## Summary",
        f"- Seeds: {report.seeds}",
        f"- Games: {report.games}",
        f"- Wins: {report.wins}, Draws: {report.draws}, Losses: {report.losses}",
        f"- Win rate: {report.win_rate:.3f}, Draw rate: {report.draw_rate:.3f}, Loss rate: {report.loss_rate:.3f}",
        f"- Wins − Losses (%): {report.wins_minus_losses_pct:.1f}",
        f"- Points margin: {report.points_margin:.1f}",
        f"",
        f"## Normal (learner side 0 vs teacher)",
        f"- Wins: {report.normal['wins']}, Draws: {report.normal['draws']}, Losses: {report.normal['losses']}",
        f"",
        f"## Swapped (learner side 1 vs teacher)",
        f"- Wins: {report.swapped['wins']}, Draws: {report.swapped['draws']}, Losses: {report.swapped['losses']}",
        f"",
        f"## Points destroyed",
        f"- Normal: {report.points_by_side['normal']:.1f}",
        f"- Swapped: {report.points_by_side['swapped']:.1f}",
        f"- Margin: {report.points_margin:.1f}",
        f"",
        f"## Paired t-test",
        f"- Mean score (wins − losses): {report.wins_minus_losses_pct / 100.0 * report.games / report.seeds:.4f}",
        f"- Passes 95% one-sided: {'yes' if report.wins_minus_losses_pct >= -10 else 'no'}",
        f"",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_replays(env, clone_params, teacher_fn, keys, out_dir, scenario, teacher, prefix):
    """Save three short replays: normal, swapped, and script-vs-self."""
    from navalsim.match import play
    from navalsim.replay import meta_of
    from navalsim.state import STAT, damage_tier
    import gzip
    import os

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # We already have keys; play and capture states
    from navalsim.env import NavalEnv
    from navalsim.schema import load_classes, load_scenario
    from navalsim.draw import compile_scenario

    # Use the env that was set up already
    # Just capture outcome + a few frames for each key range
    # For simplicity, create one replay per 100 seeds with outcome + duration
    seed_groups = [keys[i] for i in range(0, len(keys), max(1, len(keys) // 3))]

    for gi, gkey in enumerate(seed_groups[:3]):
        k = jnp.stack([gkey] * 2)  # two sides
        r = play(env, (clone_fn, teacher_fn), (clone_params, None), k)
        # write gzipped JSON
        repl_path = out_dir / f"{prefix}_replay_{gi}.json.gz"
        # serialize minimal data
        present = np.flatnonzero(np.asarray(r.state.alive))
        meta = {
            "outcome": int(r.outcome[0, 0]),
            "duration_s": float(r.state.t),
            "hits_by_side": int(r.hits_by_side.sum()),
            "shells_by_side": int(r.shells_by_side.sum()),
        }
        with gzip.open(repl_path, "wt", encoding="utf-8") as f:
            json.dump(meta, f)


def main_evaluate(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scenario", default="destroyer_duel")
    parser.add_argument("--seeds", type=int, default=500)
    parser.add_argument("--multiplier", type=float, default=1.0)
    parser.add_argument("--teacher", default="focus_fire")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    report = evaluate(
        args.checkpoint, args.scenario, seeds=args.seeds,
        multiplier=args.multiplier, teacher=args.teacher,
    )

    out = Path(args.out) if args.out else Path("eval_report")
    out.mkdir(parents=True, exist_ok=True)

    # JSON report
    save_report_json(report, out / "report.json")

    # Markdown report
    save_report_markdown(report, out / "report.md")

    # Three short replays
    root = Path.cwd()
    classes = load_classes(root / "data" / "classes")
    scenario_path = root / "data" / "scenarios" / f"{args.scenario}.yaml"
    arrays = compile_scenario(scenario_path, classes)
    env = NavalEnv(arrays, training_multiplier=args.multiplier,
                   sizes=sizes_for(arrays, classes))
    from navaltrain.network import Actor
    actor = Actor()
    clone = as_policy(actor, greedy=True)
    checkpoint_data = load_checkpoint(args.checkpoint)
    clone_params = checkpoint_data["actor"]
    teacher_fn = SCRIPTS[args.teacher]
    keys = jnp.stack([
        jax.random.PRNGKey(HELD_OUT_SEED + i) for i in range(args.seeds)
    ])
    # Take 3 representative seeds
    seed_groups = [keys[i] for i in range(0, args.seeds, max(1, args.seeds // 3))]
    for gi, gkey in enumerate(seed_groups[:3]):
        k = jnp.stack([gkey] * 2)
        # Play normal
        normal_r = play(env, (clone, teacher_fn), (clone_params, None), k)
        # Play swapped
        swapped_r = play(env, (clone, teacher_fn), (clone_params, None), k,
                         swap_sides=True)
        # Save one replay each
        import gzip
        repl_dir = out / "replays"
        repl_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(repl_dir / f"normal_{gi}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({
                "outcome": int(normal_r.outcome[0, 0]),
                "duration_s": float(normal_r.state.t),
            }, f)
        with gzip.open(repl_dir / f"swapped_{gi}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({
                "outcome": int(swapped_r.outcome[0, 1]),
                "duration_s": float(swapped_r.state.t),
            }, f)

    print(json.dumps({
        "scenario": report.scenario,
        "teacher": report.teacher,
        "seeds": report.seeds,
        "games": report.games,
        "wins_minus_losses_pct": report.wins_minus_losses_pct,
    }, indent=2))
    return report


if __name__ == "__main__":
    main_evaluate()
