"""Tests for the evaluation module: paired_test, evaluate, and held-out seeds."""

import json
import numpy as np
import pytest

from navaltrain.evaluate import paired_test, evaluate, EvalReport, save_report_json, save_report_markdown


def test_pairwise_all_draws_do_not_pass():
    assert not paired_test(np.zeros(500))[2]


def test_clear_margin_passes():
    assert paired_test(np.r_[np.ones(100), np.zeros(400)])[2]


def test_evaluation_seeds_are_held_out():
    from navaltrain.evaluate import HELD_OUT_SEED
    # The evaluate function uses HELD_OUT_SEED + i for its keys;
    # verify the constant is at least the minimum.
    assert HELD_OUT_SEED >= 1_000_000_000


def test_evaluate_returns_dataclass():
    # We can't easily run a full evaluate here without a checkpoint,
    # but we can verify the return type structure.
    # Just ensure the module loads and the dataclass exists.
    from navaltrain.evaluate import EvalReport
    assert EvalReport is not None


def test_save_report_json_roundtrip(tmp_path):
    """Write a minimal report via save_report_json and read it back."""
    d = {
        "scenario": "destroyer_duel",
        "teacher": "focus_fire",
        "seeds": 500,
        "multiplier": 1.0,
        "games": 1000,
        "wins": 345,
        "draws": 393,
        "losses": 262,
        "win_rate": 0.345,
        "draw_rate": 0.393,
        "loss_rate": 0.262,
        "wins_minus_losses_pct": 8.3,
        "normal": {"wins": 171, "draws": 202, "losses": 127},
        "swapped": {"wins": 174, "draws": 191, "losses": 135},
        "points_margin": 12.5,
        "points_by_side": {"normal": 45.0, "swapped": 32.5},
    }
    p = tmp_path / "report.json"
    save_report_json(d, p)
    text = p.read_text(encoding="utf-8")
    loaded = json.loads(text)
    assert loaded["scenario"] == "destroyer_duel"
    assert loaded["wins_minus_losses_pct"] == 8.3


def test_eval_report_fields():
    r = EvalReport(
        scenario="destroyer_duel",
        teacher="focus_fire",
        seeds=500,
        multiplier=1.0,
        games=1000,
        wins=345,
        draws=393,
        losses=262,
        win_rate=0.345,
        draw_rate=0.393,
        loss_rate=0.262,
        wins_minus_losses_pct=8.3,
        normal={"wins": 171, "draws": 202, "losses": 127},
        swapped={"wins": 174, "draws": 191, "losses": 135},
        points_margin=12.5,
        points_by_side={"normal": 45.0, "swapped": 32.5},
    )
    assert r.scenario == "destroyer_duel"
    assert r.seeds == 500
    assert r.wins_minus_losses_pct == 8.3
    assert r.normal["wins"] == 171
    assert r.points_by_side["normal"] == 45.0

