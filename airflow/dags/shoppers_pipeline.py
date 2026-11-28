"""Thin Airflow DAGs — call the FastAPI service (business logic stays in src/)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator

API_BASE = os.getenv("SHOPPERS_API_URL", "http://api:8000")


def _http_json(method: str, path: str, timeout: int = 600) -> dict[str, Any]:
    url = f"{API_BASE}{path}"
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            parsed: dict[str, Any] = json.loads(body) if body else {}
            return parsed
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed ({exc.code}): {detail}") from exc


def _run_retrain() -> str:
    """Trigger prepare/train/evaluate via API (no sklearn in Airflow image)."""
    result = _http_json("POST", "/train", timeout=900)
    return str(result.get("run_id", "unknown"))


def _run_drift() -> str:
    """Build Evidently report via API (seeds predicts if log empty)."""
    result = _http_json("POST", "/drift?seed_if_empty=true&reseed=false", timeout=300)
    return str(result.get("report_path", "unknown"))


with DAG(
    dag_id="shoppers_retrain",
    description="Retrain shoppers model via FastAPI /train",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["shoppers", "mlops"],
) as retrain_dag:
    PythonOperator(
        task_id="prepare_train_evaluate",
        python_callable=_run_retrain,
    )


with DAG(
    dag_id="shoppers_drift",
    description="Build Evidently drift report via FastAPI /drift",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["shoppers", "evidently"],
) as drift_dag:
    PythonOperator(
        task_id="build_drift_report",
        python_callable=_run_drift,
    )
