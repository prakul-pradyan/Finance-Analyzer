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


REGISTERED_MODEL = "finance-categorizer"
CHAMPION_ALIAS = "champion"


def log_run(upload_id: int, user_id: int, params: dict[str, Any], metrics: dict[str, Any],
            full_result: dict[str, Any], model_path: str | None = None) -> str | None:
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
            if model_path:
                mlflow.log_artifact(model_path, artifact_path="categorizer")
            return run.info.run_id
    except Exception as exc:  # tracking must never break the pipeline
        log.warning("MLflow tracking skipped: %s", exc)
        return None


def register_categorizer(run_id: str, model_path: str, macro_f1: float) -> dict[str, Any] | None:
    """
    Register this run's categorizer as a new version of REGISTERED_MODEL. The
    'champion' alias moves to it only if its hold-out macro-F1 beats the current
    champion's, so a weaker retrain never replaces a better model.
    """
    try:
        import mlflow
        from pathlib import Path as _Path
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        client = MlflowClient()
        try:
            client.create_registered_model(REGISTERED_MODEL)
        except Exception:  # already registered
            pass
        source = f"runs:/{run_id}/categorizer/{_Path(model_path).name}"
        version = client.create_model_version(
            REGISTERED_MODEL, source=source, run_id=run_id, tags={"macro_f1": f"{macro_f1:.4f}"},
        )
        champion_score = _champion_score(client)
        is_champion = champion_score is None or macro_f1 > champion_score
        if is_champion:
            client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, version.version)
        return {
            "name": REGISTERED_MODEL,
            "version": int(version.version),
            "macro_f1": round(float(macro_f1), 4),
            "champion": bool(is_champion),
            "champion_macro_f1_before": None if champion_score is None else round(champion_score, 4),
        }
    except Exception as exc:  # registry must never break the pipeline
        log.warning("Model registration skipped: %s", exc)
        return None


def _champion_score(client) -> float | None:
    try:
        champion = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
        return float(champion.tags["macro_f1"])
    except Exception:  # no champion yet
        return None


def _finite(x: float) -> bool:
    import math
    return math.isfinite(x)
