"""MLflow helper.

Tracking is useful but must never be the reason a pipeline run fails, so every
entry point degrades to a no-op if MLflow is unavailable or misconfigured.
Runs are written to a local SQLite file (`mlflow.db`) with artifacts under
`mlruns/` - no tracking server or cloud account needed.
"""
from __future__ import annotations

import contextlib
import logging
from typing import Iterator

from src import config as cfg

log = logging.getLogger(__name__)


@contextlib.contextmanager
def mlflow_run(experiment: str, run_name: str, enabled: bool = True) -> Iterator[object | None]:
    """Yield an active MLflow run, or None when tracking is off or broken."""
    if not enabled:
        yield None
        return

    try:
        import mlflow
    except ImportError:  # pragma: no cover - environment dependent
        log.warning("MLflow not installed; skipping experiment tracking")
        yield None
        return

    try:
        mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
        name = f"pharma-ci/{experiment}"
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=cfg.MLFLOW_ARTIFACT_ROOT)
        mlflow.set_experiment(name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({"project": "pharma-commercial-intelligence",
                             "data": "synthetic", "module": experiment})
            yield run
    except Exception as exc:  # pragma: no cover - environment dependent
        log.warning("MLflow tracking unavailable (%s); continuing without it", exc)
        yield None
