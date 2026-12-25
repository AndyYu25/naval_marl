import math

import jax
import numpy as np
import pytest

from navalsim import bench
from navalsim.bench import parse_args, run_benchmark


def test_benchmark_cli_accepts_device_batch_steps_and_sized():
    config = parse_args(["--device", "cpu", "--batch-size", "1", "--warmup", "0",
                         "--steps", "1", "--sized", "--scenario", "destroyer_duel"])
    assert config.device == "cpu"
    assert config.batch_size == 1
    assert config.warmup == 0
    assert config.steps == 1
    assert config.sized is True
    assert config.scenario == "destroyer_duel"


def test_cli_prints_metrics_without_dumping_final_positions(monkeypatch, capsys):
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: {
        "platform": "cpu", "elapsed_seconds": 1.0, "decisions_per_second": 2.0,
        "final_positions": [[1, 2]],
    })
    bench.main(["--device", "cpu", "--batch-size", "1", "--warmup", "0", "--steps", "2"])
    output = capsys.readouterr().out
    assert '"decisions_per_second": 2.0' in output
    assert "final_positions" not in output


@pytest.mark.parametrize("args", [
    ["--batch-size", "0"], ["--warmup", "-1"], ["--steps", "0"],
])
def test_benchmark_rejects_nonpositive_workload_counts(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_benchmark_run_is_finite_and_advances_state():
    result = run_benchmark(batch_size=1, warmup=0, steps=1, device="cpu", seed=17)
    assert math.isfinite(result["elapsed_seconds"]) and result["elapsed_seconds"] > 0
    assert result["timed_decision_steps"] == 1
    assert result["final_t_seconds"] == [20]


def test_benchmark_reports_reproducible_workload():
    result = run_benchmark(batch_size=1, warmup=0, steps=1, device="cpu", seed=23)
    assert result["platform"] == "cpu"
    assert result["jax_version"] == jax.__version__
    assert result["batch_size"] == 1
    assert result["active_ships_per_battle"] == [100]
    assert result["allocated_slots"] == 100
    assert result["timed_decision_steps"] == 1
    assert result["decisions_per_second"] > 0
    assert result["ship_decisions_per_second"] > 0
    assert result["seed"] == 23


def test_benchmark_sized_allocates_only_scenario_slots():
    result = run_benchmark(batch_size=1, warmup=0, steps=1, device="cpu", seed=0,
                           scenario_name="destroyer_duel", sized=True)
    assert result["sized"] is True
    assert result["allocated_slots"] == 2
    assert result["active_ships_per_battle"] == [2]
    assert result["timed_decision_steps"] == 1
    assert result["decisions_per_second"] > 0


def test_benchmark_compiled_batch_matches_scalar_semantics():
    batch = run_benchmark(batch_size=2, warmup=0, steps=1, device="cpu", seed=31)
    scalar0 = run_benchmark(batch_size=1, warmup=0, steps=1, device="cpu", seed=31)
    scalar1 = run_benchmark(batch_size=1, warmup=0, steps=1, device="cpu", seed=32)
    assert batch["final_t_seconds"] == scalar0["final_t_seconds"] + scalar1["final_t_seconds"]
    np.testing.assert_allclose(
        batch["final_positions"], scalar0["final_positions"] + scalar1["final_positions"], atol=1e-4
    )
