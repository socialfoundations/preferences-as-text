"""The pooled metrics of the paper's eval_stats.json: accuracy, AUC, average confidence, cross-entropy and P@k.

Predictions are probability pairs [1 - p, p] per candidate and labels one-hot pairs [1 - y, y], as the evaluation
scripts store them; the values depend on the scale of p (a per-user min-max for the popularity and CF models), not
only on the ranking.
"""
from __future__ import annotations

import numpy as np

from llms_for_md.utils.user_wise_metrics import paper_user_metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, *, precision_at_k: int | None = None) -> dict:
    """Accuracy (argmax of each pair), AUC (scikit-learn on the class-0 column; NaN with one class), avg_confidence
    (mean probability of the true class), cross-entropy (probabilities clipped to [1e-15, 1 - 1e-15]) and, with
    `precision_at_k`, precision_at_<k>: the share of positives among the k highest p, ties in the paper's NumPy
    2.3.5 order (`textprefbench.metrics`, ties="numpy-2.3.5"; row order matters).

    `y_true` and `y_pred` have shape (n, 2): [1 - y, y] and [1 - p, p] per row."""
    from sklearn.metrics import roc_auc_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_true, axis=1)
    res = {"accuracy": float(np.mean(y_pred_classes == y_true_classes))}
    one_class = np.sum(y_true[:, 0]) in {0, len(y_true)}
    res["auc"] = float("nan") if one_class else float(roc_auc_score(y_true[:, 0], y_pred[:, 0]))
    res["avg_confidence"] = float(np.mean([probs[true] for probs, true in zip(y_pred, y_true_classes)]))
    clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
    res["cross_entropy"] = float(-np.mean(np.sum(y_true * np.log(clipped), axis=1)))
    if precision_at_k is not None:
        name = f"precision@{precision_at_k}"
        res[f"precision_at_{precision_at_k}"] = paper_user_metrics(y_true[:, -1], y_pred[:, -1], (name,),
                                                                   ties="numpy-2.3.5")[name]
    return res
