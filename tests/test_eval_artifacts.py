"""`llms_for_md.pipeline.eval_artifacts`: the result files of an evaluation (eval stats and predictions CSV)."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
from textprefbench.errors import InputError

from llms_for_md.pipeline import eval_artifacts

CANDIDATES = pd.DataFrame({"user_id": ["b", "b", "b", "a", "a"], "item_id": ["3", "1", "2", "1", "4"],
                           "label": np.array([0, 1, 0, 1, 0], dtype=np.int8)})


def _save(tmp_path, scores, **overrides):
    """save_user_interactions_eval_artifacts with test defaults, `overrides` replacing or adding arguments."""
    arguments = {"candidates": CANDIDATES, "scores": scores, "num_profile_interactions": {"a": 4, "b": 6},
                 "classifier_details": {"class_name": "RandomClassifier", "seed": 1},
                 "data_details": {"dataset": "d"}, "results_dir": tmp_path,
                 "results_file_prefix": "P_random_baseline_test", "eval_split": "test"}
    return eval_artifacts.save_user_interactions_eval_artifacts(**{**arguments, **overrides})


def test_eval_stats_and_predictions(tmp_path):
    scores = np.array([0.2, 0.9, 0.4, 0.3, 0.6], dtype=np.float32)
    stats = _save(tmp_path, scores)
    assert list(stats) == ["eval_metrics", "user_wise_metrics", "user_num_profile_interactions", "classifier_details",
                           "data_details", "results_dir", "results_file_prefix", "eval_split", "dataset_dir",
                           "predictions_path", "eval_stats_path"]
    assert stats["user_num_profile_interactions"] == [6, 4]   # users in candidate order: b, a
    assert stats["data_details"] == {"n_eval_samples": 5, "n_invalid_eval_samples": 0, "dataset": "d"}
    assert [m["auc"] for m in stats["user_wise_metrics"]] == [1.0, 0.0]
    assert stats["eval_metrics"]["user_wise_auc"] == 0.5
    assert json.loads((tmp_path / "P_random_baseline_test_eval_stats.json").read_text()) == stats
    preds = pd.read_csv(stats["predictions_path"], dtype={"user_id": str, "item_id": str, "score": str})
    assert list(preds.columns) == ["class_label", "class_pred", "score", "confidence", "user_id",
                                   "num_profile_interactions", "item_id", "label"]
    assert [float(s) for s in preds.score] == [float(s) for s in scores]   # float32 values written as doubles
    assert preds.class_pred.tolist() == [0, 1, 0, 0, 1]
    assert preds.confidence.tolist() == pytest.approx([0.8, 0.9, 0.6, 0.3, 0.4])
    assert preds.item_id.tolist() == ["3", "1", "2", "1", "4"]
    assert preds.num_profile_interactions.tolist() == [6, 6, 6, 4, 4]


def test_nan_scores_are_left_out_of_the_pooled_metrics(tmp_path):
    stats = _save(tmp_path, np.array([0.2, np.nan, 0.4, 0.3, 0.6]))
    assert stats["data_details"]["n_eval_samples"] == 4 and stats["data_details"]["n_invalid_eval_samples"] == 1
    assert len(pd.read_csv(stats["predictions_path"])) == 4


def test_refusals(tmp_path):
    with pytest.raises(InputError, match="one value per candidate row"):
        _save(tmp_path, np.zeros(4))
    with pytest.raises(InputError, match="collides"):
        _save(tmp_path, np.zeros(5), extra_eval_stats={"eval_split": "x"})
    for key in eval_artifacts.WRITTEN:   # added only when the files are written: still refused
        with pytest.raises(InputError, match="collides"):
            _save(tmp_path, np.zeros(5), extra_eval_stats={key: "x"})
    for key in eval_artifacts.COUNTED:
        with pytest.raises(InputError, match="computed from the scores"):
            _save(tmp_path, np.zeros(5), data_details={key: 1})
    assert not list(tmp_path.iterdir())


def test_a_failed_write_leaves_no_eval_stats(tmp_path):
    """The eval stats are written through a temporary file: a write that fails (here, a value JSON cannot hold)
    leaves no *eval_stats.json, the marker of a finished run, and no temporary file."""
    with pytest.raises(TypeError):
        _save(tmp_path, np.zeros(5), classifier_details={"model": object()}, results_file_prefix="P")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["P_predictions.csv"]


def test_prefix_names_the_paper_split():
    assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_gpt_5_validation",
                        eval_artifacts.results_file_prefix("azure/gpt-5", "train"))
    assert eval_artifacts.results_file_prefix("random_baseline", "test").endswith("_random_baseline_test")
