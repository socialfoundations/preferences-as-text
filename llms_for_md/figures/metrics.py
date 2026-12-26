"""Per-user metrics of the paper's tables and figures, on one user's predictions (columns score, label, class_pred).

The ranking metrics are `textprefbench.metrics` in the tie mode of the paper's tables (`numpy-2.3.5`: NDCG on
`argsort_numpy_2_3_5(-score)`, precision@k and recall@k on `argsort_numpy_2_3_5(score)[-k:]`, MRR on
`argsort_numpy_2_3_5(score)[::-1]`; ties depend on the row order), with the paper's values for a user without a positive
or a negative (`llms_for_md.utils.user_wise_metrics.paper_user_metrics`). The label metrics come from scikit-learn;
the calibration error stays here.
"""
from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np
import pandas as pd

from llms_for_md.utils.user_wise_metrics import paper_user_metrics

# Metric names of the figures -> textprefbench.metrics names.
RANKING = {"roc_auc": "auc", "precision_at_10": "precision@10", "recall_at_10": "recall@10",
           "mean_reciprocal_rank": "mrr", "ndcg_at_10": "ndcg@10"}
# Metric names of the figures -> scikit-learn functions of (labels, class predictions).
LABEL_METRICS = {"precision": "precision_score", "accuracy": "accuracy_score",
                 "balanced_accuracy": "balanced_accuracy_score", "recall": "recall_score", "f1": "f1_score"}


def _with_precomputed_fallback(metric_fn: Callable[[pd.DataFrame], float], metric_name: str
                               ) -> Callable[[pd.DataFrame], float]:
    """Wrap a metric function to read a pre-computed column `_precomputed_<metric>` first."""
    col = f"_precomputed_{metric_name}"

    def wrapper(df: pd.DataFrame) -> float:
        if col in df.columns:
            return df[col].iloc[0]
        return metric_fn(df)

    return wrapper


def ranking_metric(df: pd.DataFrame, name: str) -> float:
    """One `textprefbench.metrics` metric (e.g. "ndcg@10") of one user's rows, ties="numpy-2.3.5"."""
    labels = df["label"].to_numpy(dtype=float)
    return paper_user_metrics(labels, df["score"].to_numpy(dtype=float), (name,), ties="numpy-2.3.5")[name]


def _label_metric(name: str) -> Callable[[pd.DataFrame], float]:
    from sklearn import metrics

    function = getattr(metrics, LABEL_METRICS[name])
    return lambda df: function(df["label"], df["class_pred"])


def get_metric_fn(metric_name: str) -> Callable[[pd.DataFrame], float]:
    """The function of a figure metric (RANKING, LABEL_METRICS, "ece" or "expected_calibration_error") on one
    user's DataFrame."""
    metric_fn: Callable[[pd.DataFrame], float]
    if metric_name in RANKING:
        metric_fn = functools.partial(ranking_metric, name=RANKING[metric_name])
    elif metric_name in LABEL_METRICS:
        metric_fn = _label_metric(metric_name)
    elif metric_name in ("ece", "expected_calibration_error"):
        metric_fn = expected_calibration_error
    else:
        raise ValueError(f"Invalid metric name: {metric_name}")
    return _with_precomputed_fallback(metric_fn, metric_name)


def expected_calibration_error(df: pd.DataFrame, n_bins: int = 10) -> float:
    """Expected calibration error of the scores: `n_bins` equal-width bins on [0, 1] (the last one closed), each
    |mean score - mean label| weighted by its share of the rows."""
    scores = df["score"].to_numpy().copy()
    labels = df["label"].to_numpy()
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lower_bound = bin_boundaries[i]
        upper_bound = bin_boundaries[i + 1]
        if i == n_bins - 1:  # inclusive upper bound for the last bin
            mask = (scores >= lower_bound) & (scores <= upper_bound)
        else:
            mask = (scores >= lower_bound) & (scores < upper_bound)
        bin_scores = scores[mask]
        if bin_scores.size == 0:
            continue
        weight = bin_scores.size / scores.size
        ece += weight * abs(bin_scores.mean() - labels[mask].mean())
    return ece
