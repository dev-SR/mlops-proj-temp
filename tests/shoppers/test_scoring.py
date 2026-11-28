"""Tests for scoring helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.shoppers import scoring


def _tiny_pipe() -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    X = pd.DataFrame({"a": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], "seg": ["x", "x", "y", "y", "x", "y"]})
    y = pd.Series([0, 1, 0, 1, 0, 1])
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    pipe.fit(X[["a"]], y)
    return pipe, X, y


def test_compute_metrics() -> None:
    pipe, X, y = _tiny_pipe()
    metrics = scoring.compute_metrics(pipe, X[["a"]], y, threshold=0.5)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_slice_metrics_skips_small_and_missing() -> None:
    pipe, X, y = _tiny_pipe()
    # min_rows=10 → no slices
    assert scoring.slice_metrics(pipe, X, y, "seg", min_rows=10) == {}
    # missing column
    assert scoring.slice_metrics(pipe, X[["a"]], y, "seg") == {}


def test_slice_metrics_produces_keys() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=80),
            "seg": ["A"] * 40 + ["B"] * 40,
        }
    )
    y = pd.Series((X["a"] > 0).astype(int))
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    pipe.fit(X[["a"]], y)
    out = scoring.slice_metrics(pipe, X, y, "seg", min_rows=30)
    assert "f1_slice_seg_A" in out
    assert "f1_slice_seg_B" in out


def test_as_series_from_dataframe() -> None:
    series = scoring._as_series(pd.DataFrame({"y": [0, 1, 0]}))
    assert list(series) == [0, 1, 0]


def test_as_series_rejects_wide_dataframe() -> None:
    with pytest.raises(ValueError, match="single-column"):
        scoring._as_series(pd.DataFrame({"a": [1], "b": [2]}))


def test_slice_metrics_accepts_dataframe_target() -> None:
    pipe, X, y = _tiny_pipe()
    out = scoring.slice_metrics(
        pipe, X, pd.DataFrame({"y": y}), "seg", min_rows=2, threshold=0.5
    )
    assert out  # at least one slice with enough rows
