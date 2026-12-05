"""
MLflow experiment tracking for each pipeline run.

Tracking is best-effort: if MLflow is unavailable the pipeline still runs and
the run id is simply left empty. Scalar metrics go to MLflow metrics, and the
full result JSON is stored as an artifact.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.core.config import get_settings

log = logging.getLogger(__name__)


_INVALID_KEY = re.compile(r"[^A-Za-z0-9_\-./ ]")


def _metric_key(key: str) -> str:
    """MLflow only accepts alphanumerics, _, -, ., space and /. Model names like 'ARIMA(2,1,2)' need cleaning."""
    return _INVALID_KEY.sub("_", key)[:250]


def _flatten(prefix: str, obj: Any, out: dict[str, float]) -> None:
    if isinstance(obj, bool):
        out[_metric_key(prefix)] = float(obj)
    elif isinstance(obj, (int, float)):
        out[_metric_key(prefix)] = float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)


def log_run(upload_id: int, user_id: int, params: dict[str, Any], metrics: dict[str, Any],
            full_result: dict[str, Any]) -> str | None:
    try:
        import mlflow
        s = get_settings()
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        mlflow.set_experiment(s.mlflow_experiment)
        flat: dict[str, float] = {}
        _flatten("", metrics, flat)
        with mlflow.start_run(run_name=f"upload-{upload_id}") as run:
            mlflow.set_tags({"upload_id": str(upload_id), "user_id": str(user_id)})
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: v for k, v in flat.items() if _finite(v)})
            mlflow.log_dict(full_result, "pipeline_result.json")
            return run.info.run_id
    except Exception as exc:  # tracking must never break the pipeline
        log.warning("MLflow tracking skipped: %s", exc)
        return None


def _finite(x: float) -> bool:
    import math
    return math.isfinite(x)
