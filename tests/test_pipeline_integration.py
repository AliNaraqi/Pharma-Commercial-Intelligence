"""End-to-end: CLI contract and a full models-only pipeline run."""
from __future__ import annotations

import json
import os

import pytest

import main as pipeline_main
from src import config as cfg

from .conftest import requires_warehouse


# ------------------------------------------------------------------ CLI ---
def test_argument_defaults():
    args = pipeline_main.parse_args([])
    assert args.track_mlflow is True
    assert args.skip_ingest is False
    assert args.ingest_only is False
    assert args.years is None
    assert args.drug is None


def test_argument_flags():
    args = pipeline_main.parse_args(
        ["--skip-ingest", "--no-mlflow", "--skip-forecast", "--offline",
         "--drug", "Eliquis", "--years", "2023", "2024"])
    assert args.skip_ingest and not args.track_mlflow
    assert args.skip_forecast and args.offline
    assert args.drug == "Eliquis"
    assert args.years == [2023, 2024]


def test_ingest_only_is_available():
    assert pipeline_main.parse_args(["--ingest-only"]).ingest_only


def test_fmt_num_scales_sensibly():
    assert pipeline_main._fmt_num(1_500_000_000) == "1.50B"
    assert pipeline_main._fmt_num(2_300_000) == "2.3M"
    assert pipeline_main._fmt_num(812) == "812"


# ------------------------------------------------------------- full run ---
@requires_warehouse
@pytest.mark.slow
def test_full_pipeline_runs_via_the_cli():
    """Run the real entry point end to end, exactly as a user would.

    Deliberately a SUBPROCESS rather than an in-process call. `run_pipeline`
    opens its own DuckDB connection, and DuckDB will not grant a second handle
    while this process holds one - an earlier version had the test close the
    shared session connection instead, which then poisoned every later test
    that used it. Running the CLI out of process also exercises argument
    parsing, logging setup, and the exit code, which an in-process call skips.
    """
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "main.py", "--skip-ingest", "--no-mlflow", "--offline"],
        cwd=str(cfg.ROOT), capture_output=True, text=True, timeout=1800,
        env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"},
    )
    assert result.returncode == 0, result.stderr[-3000:]

    summary = json.loads((cfg.ARTIFACT_DIR / "run_summary.json").read_text())
    assert summary["source"].startswith("CMS")
    assert summary["validation_passed"]
    assert len(summary["years_available"]) >= 3
    assert summary["kpis"]["total_claims"] > 1e9      # Part D is ~1.5B claims
    assert 0 < summary["kpis"]["generic_share"] < 1
    assert summary["segmentation"]["k"] >= cfg.SEGMENT_COUNT_RANGE[0]
    assert summary["targeting"]["targets"] > 0
    assert "decision" in summary["adaptive"]
    assert summary["duration_s"] > 0


@requires_warehouse
@pytest.mark.slow
def test_forecast_beats_its_best_baseline(con, tmp_path, monkeypatch):
    """The forecasting module's headline claim, asserted rather than assumed.

    A model that loses to a naive baseline is not worth deploying, and on real
    annual data the baselines are genuinely strong - this guards the
    growth-anchored formulation that made the model competitive.
    """
    monkeypatch.setattr(cfg, "ARTIFACT_DIR", tmp_path)
    from src.forecasting.model import run_forecasting

    result = run_forecasting(con, track=False)
    name, baseline_wape = result.best_baseline
    assert result.beats_baseline, (
        f"XGBoost WAPE {result.metrics['xgboost']['wape']:.4f} lost to "
        f"{name} at {baseline_wape:.4f}")


@requires_warehouse
@pytest.mark.slow
def test_pipeline_is_reproducible(con, tmp_path, monkeypatch):
    """Same inputs, same headline numbers."""
    monkeypatch.setattr(cfg, "ARTIFACT_DIR", tmp_path)
    from src.segmentation.cluster import run_segmentation

    first = run_segmentation(con, track=False)
    second = run_segmentation(con, track=False)

    assert first.k == second.k
    assert first.silhouette == pytest.approx(second.silhouette, abs=1e-12)
    assert (first.profiles["segment_name"].tolist()
            == second.profiles["segment_name"].tolist())
