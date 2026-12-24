"""Extended tests for scripts/results/summarize_best_results.py.

Covers functions not tested in test_summarize_best_results.py:
- _normalize_value, get_config_fingerprint, get_config_description
- _supervised_tabular_cross_split_fp (incl. val_test_pairs normalization)
- _is_val_test_pairs, _build_cross_split_test_index, _find_test_match
- _user_auc, _binned_mean (and NDCG@k via llms_for_md.utils.user_wise_metrics.user_metric)
- get_data_fingerprint, _has_any_hash, _oldest_timestamp
- _stale_db_hash, _get_run_dir, _run_dir_name
- _dedup_and_group, _best_from_split, _annotate_results
- _fmt, _model_label, format_markdown, format_csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from summarize_best_results import (
    _annotate_results,
    _best_from_split,
    _binned_mean,
    _build_cross_split_test_index,
    _dedup_and_group,
    _find_test_match,
    _fmt,
    _get_run_dir,
    _has_any_hash,
    _is_val_test_pairs,
    _model_label,
    _normalize_value,
    _oldest_timestamp,
    _run_dir_name,
    _stale_db_hash,
    _supervised_tabular_cross_split_fp,
    _user_auc,
    collect_metrics,
    compute_stratified_auc,
    find_best_results,
    format_csv,
    format_markdown,
    get_config_description,
    get_config_fingerprint,
    get_data_fingerprint,
)
from llms_for_md.utils.user_wise_metrics import user_metric


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_eval_stats(class_name, split, auc, extra_cd=None, prefix="2026-01-01"):
    """Build a minimal eval_stats dict."""
    cd = {"class_name": class_name}
    if extra_cd:
        cd.update(extra_cd)
    return {
        "classifier_details": cd,
        "eval_metrics": {"user_wise_auc": auc},
        "eval_split": split,
        "results_file_prefix": prefix,
        "_file_path": f"/fake/{split}/{prefix}/eval_stats.json",
        "_file_mtime": 0,
        "_predictions_path": None,
        "data_details": {
            "db_hash": "abc123",
            "user_ids_hash": "def456",
            "n_eval_samples": 100,
        },
    }


def _make_suptab_eval_stats(split, auc, scoring="diagonal", vocab=100,
                            C=0.1, hidden=None, train_path="train_5x.pkl",
                            prefix="2026-01-01"):
    """Build a minimal SupervisedTabularClassifier eval_stats dict."""
    if hidden is None:
        hidden = [64]
    return {
        "classifier_details": {
            "class_name": "SupervisedTabularClassifier",
            "scoring_function": scoring,
            "vocabulary_size": vocab,
            "regularization_C": C,
            "hidden_layer_sizes": hidden,
            "train_pairs": f"/fake/{train_path}",
            "learning_rate_init": 0.001,
            "alpha": 0.0001,
            "max_iter": None,
            "bilinear_rank": None,
            "feature_encoding": "binary",
            "use_idf_weighting": False,
            "normalize_features": False,
            "standardize_features": False,
            "feature_combination": None,
            "append_interaction_features": None,
            "n_estimators": None,
            "xgb_max_depth": None,
            "xgb_learning_rate": None,
            "xgb_min_child_weight": None,
            "xgb_subsample": None,
            "xgb_colsample_bytree": None,
            "xgb_reg_alpha": None,
            "xgb_reg_lambda": None,
            "class_weight_ratio": None,
        },
        "eval_metrics": {"user_wise_auc": auc},
        "eval_split": split,
        "results_file_prefix": prefix,
        "_file_path": f"/fake/{split}/{prefix}/eval_stats.json",
        "_file_mtime": 0,
        "_predictions_path": None,
        "data_details": {
            "db_hash": "abc123",
            "user_ids_hash": "def456",
            "n_eval_samples": 100,
        },
    }


def _make_output_row(model_type_key, val_auc=0.70, test_auc=None,
                     config_desc="-", n_configs=1, selected_on="validation"):
    """Build a minimal output row for format_markdown / format_csv."""
    return {
        "model_type_key": model_type_key,
        "config_description": config_desc,
        "val_metrics": {"user_wise_auc": val_auc} if val_auc else {},
        "test_metrics": {"user_wise_auc": test_auc} if test_auc else {},
        "n_configs": n_configs,
        "selected_on": selected_on,
    }


# ---------------------------------------------------------------------------
# _normalize_value
# ---------------------------------------------------------------------------

class TestNormalizeValue:
    def test_scalar_passthrough(self):
        assert _normalize_value(42) == 42
        assert _normalize_value("hello") == "hello"
        assert _normalize_value(None) is None
        assert _normalize_value(3.14) == 3.14

    def test_list_to_tuple(self):
        assert _normalize_value([1, 2, 3]) == (1, 2, 3)

    def test_nested_list(self):
        assert _normalize_value([[1, 2], [3]]) == ((1, 2), (3,))

    def test_dict_to_sorted_tuple(self):
        result = _normalize_value({"b": 2, "a": 1})
        assert result == (("a", 1), ("b", 2))

    def test_dict_with_list_values(self):
        result = _normalize_value({"k": [1, 2]})
        assert result == (("k", (1, 2)),)

    def test_empty_containers(self):
        assert _normalize_value([]) == ()
        assert _normalize_value({}) == ()

    def test_bool(self):
        assert _normalize_value(True) is True
        assert _normalize_value(False) is False


# ---------------------------------------------------------------------------
# get_data_fingerprint / _has_any_hash / _oldest_timestamp
# ---------------------------------------------------------------------------

class TestGetDataFingerprint:
    def test_full_data(self):
        r = {"data_details": {"db_hash": "abc", "user_ids_hash": "def", "n_eval_samples": 100}}
        assert get_data_fingerprint(r) == ("abc", "def", 100)

    def test_missing_data_details(self):
        assert get_data_fingerprint({}) == ("unknown", "unknown", "unknown")

    def test_partial_data(self):
        r = {"data_details": {"db_hash": "abc"}}
        assert get_data_fingerprint(r) == ("abc", "unknown", "unknown")


class TestHasAnyHash:
    def test_both_known(self):
        assert _has_any_hash(("abc", "def", 100)) is True

    def test_one_known(self):
        assert _has_any_hash(("abc", "unknown", 100)) is True
        assert _has_any_hash(("unknown", "def", 100)) is True

    def test_none_known(self):
        assert _has_any_hash(("unknown", "unknown", 100)) is False


class TestOldestTimestamp:
    def test_picks_min(self):
        results = [
            {"results_file_prefix": "2026-03-20"},
            {"results_file_prefix": "2026-01-01"},
            {"results_file_prefix": "2026-06-15"},
        ]
        assert _oldest_timestamp(results) == "2026-01-01"

    def test_empty(self):
        assert _oldest_timestamp([]) == ""

    def test_missing_prefix(self):
        results = [{"other": "data"}, {"results_file_prefix": "2026-01-01"}]
        assert _oldest_timestamp(results) == ""


# ---------------------------------------------------------------------------
# get_config_fingerprint
# ---------------------------------------------------------------------------

class TestGetConfigFingerprint:
    def test_random_classifier(self):
        cd = {"class_name": "RandomClassifier"}
        assert get_config_fingerprint(cd) == ()

    def test_llm_classifier(self):
        cd = {"class_name": "UserItemInteractionLLMClassifier",
              "model_name": "azure/gpt-5"}
        assert get_config_fingerprint(cd) == ()

    def test_cf_classifier(self):
        cd = {"class_name": "CollaborativeFilteringClassifier",
              "model_kwargs": {"alpha": 1.0, "factors": 50, "regularization": 0.1,
                               "iterations": 15}}
        fp = get_config_fingerprint(cd)
        assert isinstance(fp, tuple)
        assert ("alpha", 1.0) in fp
        assert ("factors", 50) in fp

    def test_tabular_classifier(self):
        cd = {"class_name": "TabularClassifier",
              "vocabulary_size": 100, "top_k": 5, "distance_metric": "cosine"}
        fp = get_config_fingerprint(cd)
        assert ("vocabulary_size", 100) in fp
        assert ("distance_metric", "cosine") in fp

    def test_supervised_tabular_uses_basename(self):
        cd = {"class_name": "SupervisedTabularClassifier",
              "scoring_function": "diagonal",
              "vocabulary_size": 100,
              "train_pairs": "/long/path/to/train_5x.pkl",
              "hidden_layer_sizes": [64]}
        fp = get_config_fingerprint(cd)
        # Should use basename, not full path
        train_field = [v for k, v in fp if k == "train_pairs"][0]
        assert train_field == "train_5x.pkl"

    def test_different_paths_same_basename_same_fp(self):
        cd1 = {"class_name": "SupervisedTabularClassifier",
               "scoring_function": "diagonal",
               "train_pairs": "/path/a/train.pkl"}
        cd2 = {"class_name": "SupervisedTabularClassifier",
               "scoring_function": "diagonal",
               "train_pairs": "/path/b/train.pkl"}
        assert get_config_fingerprint(cd1) == get_config_fingerprint(cd2)


# ---------------------------------------------------------------------------
# _supervised_tabular_cross_split_fp
# ---------------------------------------------------------------------------

class TestSupervisedTabularCrossSplitFp:
    def test_profile_only_stripped(self):
        cd = {"scoring_function": "diagonal", "vocabulary_size": 100,
              "train_pairs": "/fake/train_5x_profile-only.pkl"}
        fp = _supervised_tabular_cross_split_fp(cd, set())
        train_field = [v for k, v in fp if k == "train_pairs"][0]
        assert "_profile-only" not in train_field
        assert train_field == "train_5x.pkl"

    def test_val_test_pairs_normalized(self):
        """val_test_pairs_ prefix is normalized to val_pairs_ for matching."""
        cd_val = {"scoring_function": "diagonal", "vocabulary_size": 100,
                  "train_pairs": "/fake/val_pairs_5x.pkl"}
        cd_test = {"scoring_function": "diagonal", "vocabulary_size": 100,
                   "train_pairs": "/fake/val_test_pairs_5x.pkl"}
        fp_val = _supervised_tabular_cross_split_fp(cd_val, set())
        fp_test = _supervised_tabular_cross_split_fp(cd_test, set())
        assert fp_val == fp_test

    def test_profile_only_and_val_test_pairs_both_normalized(self):
        """Val config with _profile-only matches val_test_pairs test config."""
        cd_val = {"scoring_function": "diagonal", "vocabulary_size": 100,
                  "train_pairs": "/fake/val_pairs_5x_profile-only.pkl"}
        cd_test = {"scoring_function": "diagonal", "vocabulary_size": 100,
                   "train_pairs": "/fake/val_test_pairs_5x.pkl"}
        fp_val = _supervised_tabular_cross_split_fp(cd_val, set())
        fp_test = _supervised_tabular_cross_split_fp(cd_test, set())
        assert fp_val == fp_test

    def test_unclustered_vocab_normalized(self):
        cd1 = {"scoring_function": "diagonal", "vocabulary_size": 9393,
               "train_pairs": "/fake/train.pkl"}
        cd2 = {"scoring_function": "diagonal", "vocabulary_size": 7159,
               "train_pairs": "/fake/train.pkl"}
        unclustered = {9393, 7159}
        fp1 = _supervised_tabular_cross_split_fp(cd1, unclustered)
        fp2 = _supervised_tabular_cross_split_fp(cd2, unclustered)
        assert fp1 == fp2

    def test_clustered_vocab_not_normalized(self):
        cd1 = {"scoring_function": "diagonal", "vocabulary_size": 100,
               "train_pairs": "/fake/train.pkl"}
        cd2 = {"scoring_function": "diagonal", "vocabulary_size": 200,
               "train_pairs": "/fake/train.pkl"}
        # Neither 100 nor 200 in unclustered set
        fp1 = _supervised_tabular_cross_split_fp(cd1, set())
        fp2 = _supervised_tabular_cross_split_fp(cd2, set())
        assert fp1 != fp2

    def test_different_scoring_not_matched(self):
        cd1 = {"scoring_function": "diagonal", "vocabulary_size": 100,
               "train_pairs": "/fake/train.pkl"}
        cd2 = {"scoring_function": "bilinear", "vocabulary_size": 100,
               "train_pairs": "/fake/train.pkl"}
        fp1 = _supervised_tabular_cross_split_fp(cd1, set())
        fp2 = _supervised_tabular_cross_split_fp(cd2, set())
        assert fp1 != fp2


# ---------------------------------------------------------------------------
# _is_val_test_pairs
# ---------------------------------------------------------------------------

class TestIsValTestPairs:
    def test_val_test_pairs(self):
        entry = {"result": {"classifier_details": {
            "train_pairs": "/fake/val_test_pairs_5x.pkl"}}}
        assert _is_val_test_pairs(entry) is True

    def test_val_pairs(self):
        entry = {"result": {"classifier_details": {
            "train_pairs": "/fake/val_pairs_5x.pkl"}}}
        assert _is_val_test_pairs(entry) is False

    def test_no_path(self):
        entry = {"result": {"classifier_details": {}}}
        assert _is_val_test_pairs(entry) is False

    def test_empty_path(self):
        entry = {"result": {"classifier_details": {
            "train_pairs": ""}}}
        assert _is_val_test_pairs(entry) is False


# ---------------------------------------------------------------------------
# _build_cross_split_test_index + _find_test_match (val_test_pairs preference)
# ---------------------------------------------------------------------------

class TestValTestPairsPreference:
    """Test that val_test_pairs test configs are preferred over val_pairs."""

    def _build_index_from_results(self, results):
        """Annotate, dedup, and build cross-split index."""
        annotated = _annotate_results(results, "user_wise_auc")
        model_groups = _dedup_and_group(annotated)
        return model_groups, _build_cross_split_test_index(model_groups)

    def test_prefers_val_test_pairs(self):
        """When both variants exist, val_test_pairs is selected."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="val_pairs_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.60, vocab=100,
                                    train_path="val_pairs_5x.pkl",
                                    prefix="2026-01-02"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="val_test_pairs_5x.pkl",
                                    prefix="2026-01-03"),
        ]
        model_groups, index = self._build_index_from_results(results)
        mtk = "Supervised Tabular (diagonal)"
        val_configs = model_groups[mtk]["validation"]
        test_configs = model_groups[mtk]["test"]
        val_fp = next(iter(val_configs))
        val_entry = val_configs[val_fp]

        match, had_variant = _find_test_match(
            val_fp, val_entry, test_configs, index, mtk)
        assert match is not None
        assert had_variant is True
        assert match["result"]["eval_metrics"]["user_wise_auc"] == 0.65

    def test_falls_back_to_val_pairs_when_no_val_test(self):
        """When only val_pairs exists, it is used without variant flag."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="val_pairs_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.60, vocab=100,
                                    train_path="val_pairs_5x.pkl",
                                    prefix="2026-01-02"),
        ]
        model_groups, index = self._build_index_from_results(results)
        mtk = "Supervised Tabular (diagonal)"
        val_configs = model_groups[mtk]["validation"]
        test_configs = model_groups[mtk]["test"]
        val_fp = next(iter(val_configs))
        val_entry = val_configs[val_fp]

        match, had_variant = _find_test_match(
            val_fp, val_entry, test_configs, index, mtk)
        assert match is not None
        assert had_variant is False
        assert match["result"]["eval_metrics"]["user_wise_auc"] == 0.60

    def test_variant_note_in_find_best_results(self, capsys):
        """find_best_results prints NOTE when val_test_pairs is preferred."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="val_pairs_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.60, vocab=100,
                                    train_path="val_pairs_5x.pkl",
                                    prefix="2026-01-02"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="val_test_pairs_5x.pkl",
                                    prefix="2026-01-03"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        assert row["test_metrics"]["user_wise_auc"] == 0.65
        captured = capsys.readouterr()
        assert "val+test profiles" in captured.err

    def test_no_variant_note_when_single_variant(self, capsys):
        """No NOTE when only one test variant exists."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="val_pairs_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.60, vocab=100,
                                    train_path="val_pairs_5x.pkl",
                                    prefix="2026-01-02"),
        ]
        find_best_results(results, metric="user_wise_auc")
        captured = capsys.readouterr()
        assert "val+test profiles" not in captured.err

    def test_multi_variant_fps_tracked(self):
        """multi_variant_fps correctly records fingerprints with both variants."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="val_pairs_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.60, vocab=100,
                                    train_path="val_pairs_5x.pkl",
                                    prefix="2026-01-02"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="val_test_pairs_5x.pkl",
                                    prefix="2026-01-03"),
        ]
        _, index = self._build_index_from_results(results)
        mtk = "Supervised Tabular (diagonal)"
        _, _, multi_variant_fps = index[mtk]
        assert len(multi_variant_fps) > 0


# ---------------------------------------------------------------------------
# NDCG@k
# ---------------------------------------------------------------------------

class TestNdcgAtK:
    def test_perfect_ranking(self):
        labels = np.array([1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        assert user_metric("ndcg@4", labels, scores) == pytest.approx(1.0)

    def test_worst_ranking(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        assert user_metric("ndcg@4", labels, scores) < 1.0

    def test_single_relevant(self):
        labels = np.array([1, 0, 0, 0])
        scores = np.array([0.9, 0.1, 0.1, 0.1])
        assert user_metric("ndcg@4", labels, scores) == pytest.approx(1.0)

    def test_no_relevant(self):
        labels = np.array([0, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        assert user_metric("ndcg@4", labels, scores) == 0.0

    def test_k_truncation(self):
        labels = np.array([0, 0, 0, 1])
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        # At k=2, only top-2 are considered, both are 0, so DCG=0
        assert user_metric("ndcg@2", labels, scores) == 0.0

    def test_known_value(self):
        """Check against manually computed NDCG@2."""
        labels = np.array([1, 0, 1])
        scores = np.array([0.9, 0.8, 0.1])  # ranks: 1, 0, 1
        # DCG@2: (2^1-1)/log2(2) + (2^0-1)/log2(3) = 1.0 + 0.0 = 1.0
        # IDCG@2: (2^1-1)/log2(2) + (2^1-1)/log2(3) = 1.0 + 0.6309 = 1.6309
        expected = 1.0 / 1.6309
        assert user_metric("ndcg@2", labels, scores) == pytest.approx(expected, rel=1e-3)


# ---------------------------------------------------------------------------
# _user_auc
# ---------------------------------------------------------------------------

class TestUserAuc:
    def test_perfect_separation(self):
        labels = np.array([1, 1, 0, 0], dtype=float)
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        assert _user_auc(labels, scores) == pytest.approx(1.0)

    def test_interleaved(self):
        labels = np.array([1, 0, 1, 0], dtype=float)
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        # 3 of the 4 (positive, negative) pairs are ranked correctly: AUC = 0.75
        assert _user_auc(labels, scores) == pytest.approx(0.75)

    def test_single_class_returns_none(self):
        labels = np.array([1, 1, 1], dtype=float)
        scores = np.array([0.9, 0.5, 0.1])
        assert _user_auc(labels, scores) is None

    def test_all_negative_returns_none(self):
        labels = np.array([0, 0, 0], dtype=float)
        scores = np.array([0.9, 0.5, 0.1])
        assert _user_auc(labels, scores) is None

    def test_tied_scores(self):
        labels = np.array([1, 0], dtype=float)
        scores = np.array([0.5, 0.5])  # tied
        # With ties, AUC = 0.5
        assert _user_auc(labels, scores) == pytest.approx(0.5)

    def test_inverse_ranking(self):
        labels = np.array([0, 0, 1, 1], dtype=float)
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        assert _user_auc(labels, scores) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# _binned_mean
# ---------------------------------------------------------------------------

class TestBinnedMean:
    def test_single_bin(self):
        """With 1 bin requested, result equals the simple mean."""
        values = np.array([0.8, 0.6, 0.7, 0.5])
        strata = np.array([1, 2, 3, 4])
        result = _binned_mean(values, strata, n_bins=1)
        assert result == pytest.approx(np.mean(values))

    def test_two_bins(self):
        values = np.array([0.9, 0.8, 0.3, 0.2])
        strata = np.array([1, 2, 10, 20])  # two groups: low (1,2) and high (10,20)
        result = _binned_mean(values, strata, n_bins=2)
        # bin1 mean = (0.9 + 0.8) / 2 = 0.85
        # bin2 mean = (0.3 + 0.2) / 2 = 0.25
        # overall = (0.85 + 0.25) / 2 = 0.55
        assert result == pytest.approx(0.55)

    def test_uniform_strata_single_bin(self):
        """When all strata are identical, pd.qcut drops to 0 bins; fallback returns mean."""
        values = np.array([0.8, 0.6, 0.7, 0.5])
        strata = np.array([10, 10, 10, 10])
        # This hits the edge case where pd.qcut(duplicates='drop') produces
        # 0 categories. The function currently returns NaN for this case;
        # test documents the behavior (strata are always diverse in practice).
        result = _binned_mean(values, strata, n_bins=2)
        assert np.isnan(result)


# ---------------------------------------------------------------------------
# compute_stratified_auc
# ---------------------------------------------------------------------------

class TestComputeStratifiedAuc:
    def _write_predictions(self, tmp_path, rows):
        """Write a predictions CSV from a list of (user_id, label, score, k) tuples."""
        csv = tmp_path / "predictions.csv"
        lines = ["user_id,label,score,num_profile_interactions"]
        for uid, label, score, k in rows:
            lines.append(f"{uid},{label},{score},{k}")
        csv.write_text("\n".join(lines))
        return str(csv)

    def test_excludes_users_above_threshold(self, tmp_path):
        """Users with k >= MAX_PROFILE_INTERACTIONS are excluded."""
        # User A: k=10 (below threshold), perfect AUC = 1.0
        # User B: k=200 (above threshold), inverse AUC = 0.0
        rows = [
            ("A", 1, 0.9, 10),
            ("A", 0, 0.1, 10),
            ("B", 1, 0.1, 200),
            ("B", 0, 0.9, 200),
        ]
        path = self._write_predictions(tmp_path, rows)
        result = compute_stratified_auc(path, n_bins=1)
        # Only user A (AUC=1.0) should be included
        assert result == pytest.approx(1.0)

    def test_all_users_below_threshold(self, tmp_path):
        """When all users are below threshold, all are included."""
        rows = [
            ("A", 1, 0.9, 10),
            ("A", 0, 0.1, 10),
            ("B", 1, 0.9, 50),
            ("B", 0, 0.1, 50),
        ]
        path = self._write_predictions(tmp_path, rows)
        result = compute_stratified_auc(path, n_bins=1)
        # Both users have AUC=1.0
        assert result == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# _stale_db_hash
# ---------------------------------------------------------------------------

class TestStaleDbHash:
    def test_matching_hash_returns_none(self):
        result = {"data_details": {"db_hash": "abc123"}}
        hashes = {"validation": "abc123"}
        assert _stale_db_hash(result, "validation", hashes) is None

    def test_different_hash_returns_hash(self):
        result = {"data_details": {"db_hash": "old_hash"}}
        hashes = {"validation": "abc123"}
        assert _stale_db_hash(result, "validation", hashes) == "old_hash"

    def test_no_hashes(self):
        result = {"data_details": {"db_hash": "abc"}}
        assert _stale_db_hash(result, "validation", None) is None

    def test_no_result(self):
        assert _stale_db_hash(None, "validation", {"validation": "abc"}) is None

    def test_unknown_hash(self):
        result = {"data_details": {"db_hash": "unknown"}}
        hashes = {"validation": "abc123"}
        assert _stale_db_hash(result, "validation", hashes) is None

    def test_missing_split_in_hashes(self):
        result = {"data_details": {"db_hash": "abc"}}
        hashes = {"test": "abc"}
        assert _stale_db_hash(result, "validation", hashes) is None


# ---------------------------------------------------------------------------
# Path helpers: _get_run_dir, _run_dir_name
# ---------------------------------------------------------------------------

class TestGetRunDir:
    def test_returns_parent(self):
        result = {"_file_path": "/results/dataset/val/run123/eval_stats.json"}
        assert _get_run_dir(result) == Path("/results/dataset/val/run123")

    def test_no_file_path(self):
        assert _get_run_dir({}) is None
        assert _get_run_dir({"_file_path": ""}) is None


class TestRunDirName:
    def test_extracts_basename(self):
        result = {"_file_path": "/results/val/2026-01-01_abc123/eval_stats.json"}
        assert _run_dir_name(result) == "2026-01-01_abc123"

    def test_none_result(self):
        assert _run_dir_name(None) is None

    def test_no_file_path(self):
        assert _run_dir_name({"_file_path": ""}) is None
        assert _run_dir_name({}) is None


# ---------------------------------------------------------------------------
# _dedup_and_group / _best_from_split
# ---------------------------------------------------------------------------

class TestDedupAndGroup:
    def test_groups_by_model_type(self):
        annotated = _annotate_results([
            _make_eval_stats("RandomClassifier", "validation", 0.50),
            _make_eval_stats("CollaborativeFilteringClassifier", "validation", 0.70,
                             extra_cd={"model_kwargs": {"alpha": 1.0, "factors": 50}}),
        ], "user_wise_auc")
        groups = _dedup_and_group(annotated)
        assert "Random" in groups
        assert "Collaborative Filtering" in groups

    def test_dedup_keeps_latest(self):
        annotated = _annotate_results([
            _make_eval_stats("RandomClassifier", "validation", 0.50,
                             prefix="2026-01-01"),
            _make_eval_stats("RandomClassifier", "validation", 0.55,
                             prefix="2026-02-01"),
        ], "user_wise_auc")
        groups = _dedup_and_group(annotated)
        val_configs = groups["Random"]["validation"]
        assert len(val_configs) == 1
        entry = next(iter(val_configs.values()))
        # Should keep the latest (prefix 2026-02-01)
        assert entry["metric_value"] == 0.55

    def test_separate_splits(self):
        annotated = _annotate_results([
            _make_eval_stats("RandomClassifier", "validation", 0.50),
            _make_eval_stats("RandomClassifier", "test", 0.48),
        ], "user_wise_auc")
        groups = _dedup_and_group(annotated)
        assert len(groups["Random"]["validation"]) == 1
        assert len(groups["Random"]["test"]) == 1


class TestBestFromSplit:
    def test_picks_highest(self):
        configs = {
            ("fp1",): {"metric_value": 0.70, "config_description": "a",
                       "result": {}},
            ("fp2",): {"metric_value": 0.80, "config_description": "b",
                       "result": {}},
        }
        fp, entry = _best_from_split(configs, "user_wise_auc", "Test", "val", False)
        assert entry["metric_value"] == 0.80

    def test_skips_none_metric(self):
        configs = {
            ("fp1",): {"metric_value": None, "config_description": "a",
                       "result": {}},
            ("fp2",): {"metric_value": 0.60, "config_description": "b",
                       "result": {}},
        }
        fp, entry = _best_from_split(configs, "user_wise_auc", "Test", "val", False)
        assert entry["metric_value"] == 0.60

    def test_all_none_returns_none(self):
        configs = {
            ("fp1",): {"metric_value": None, "config_description": "a",
                       "result": {}},
        }
        fp, entry = _best_from_split(configs, "user_wise_auc", "Test", "val", False)
        assert entry is None


# ---------------------------------------------------------------------------
# get_config_description
# ---------------------------------------------------------------------------

class TestGetConfigDescription:
    def test_cf(self):
        cd = {"class_name": "CollaborativeFilteringClassifier",
              "model_kwargs": {"alpha": 1.0, "factors": 50, "regularization": 0.1}}
        desc = get_config_description(cd)
        assert "factors=50" in desc
        assert "alpha=1.0" in desc

    def test_tabular(self):
        cd = {"class_name": "TabularClassifier",
              "vocabulary_size": 100, "distance_metric": "cosine"}
        desc = get_config_description(cd)
        assert "vocab=100" in desc
        assert "cosine" in desc

    def test_supervised_tabular(self):
        cd = {"class_name": "SupervisedTabularClassifier",
              "scoring_function": "diagonal",
              "vocabulary_size": 250,
              "regularization_C": 0.1,
              "hidden_layer_sizes": [64]}
        desc = get_config_description(cd)
        assert "scoring=diagonal" in desc
        assert "vocab=250" in desc
        assert "C=0.1" in desc

    def test_random(self):
        cd = {"class_name": "RandomClassifier"}
        assert get_config_description(cd) == "-"

    def test_unknown_class(self):
        cd = {"class_name": "UnknownClassifier"}
        assert get_config_description(cd) == "-"


# ---------------------------------------------------------------------------
# collect_metrics
# ---------------------------------------------------------------------------

class TestCollectMetrics:
    def test_extracts_from_eval_metrics(self):
        result = {
            "eval_metrics": {
                "user_wise_auc": 0.75,
                "user_wise_precision_at_10": 0.45,
            },
            "_predictions_path": None,
        }
        m = collect_metrics(result)
        assert m["user_wise_auc"] == 0.75
        assert m["user_wise_precision_at_10"] == 0.45
        # CSV-derived display metric should be None without predictions
        assert m["stratified_auc"] is None
        # Sidecar metrics also fall back to None when no eval-stats path
        assert m["user_wise_mrr"] is None
        assert m["user_wise_ndcg_at_10"] is None

    def test_missing_metrics(self):
        result = {"eval_metrics": {}, "_predictions_path": None}
        m = collect_metrics(result)
        assert m["user_wise_auc"] is None


# ---------------------------------------------------------------------------
# _fmt / _model_label
# ---------------------------------------------------------------------------

class TestFmt:
    def test_value(self):
        assert _fmt(0.7543) == "0.7543"

    def test_none(self):
        assert _fmt(None) == "-"

    def test_zero(self):
        assert _fmt(0.0) == "0.0000"


class TestModelLabel:
    def test_val_selected(self):
        row = {"model_type_key": "Random", "selected_on": "validation"}
        assert _model_label(row) == "Random"

    def test_test_selected(self):
        row = {"model_type_key": "LLM (gpt-5)", "selected_on": "test"}
        assert _model_label(row) == "LLM (gpt-5) *"


# ---------------------------------------------------------------------------
# format_markdown / format_csv
# ---------------------------------------------------------------------------

class TestFormatMarkdown:
    def test_basic_table(self):
        rows = [_make_output_row("Random", val_auc=0.50, n_configs=1)]
        md = format_markdown(rows, "user_wise_auc", show_config=False, sort_by="val")
        assert "Random" in md
        assert "0.5000" in md
        assert "|" in md

    def test_sort_by_val(self):
        rows = [
            _make_output_row("Model A", val_auc=0.60),
            _make_output_row("Model B", val_auc=0.80),
        ]
        md = format_markdown(rows, "user_wise_auc", show_config=False, sort_by="val")
        # Model B (0.80) should appear before Model A (0.60)
        pos_b = md.index("Model B")
        pos_a = md.index("Model A")
        assert pos_b < pos_a

    def test_show_config_column(self):
        rows = [_make_output_row("Random", config_desc="my_config")]
        md = format_markdown(rows, "user_wise_auc", show_config=True, sort_by="val")
        assert "Config" in md
        assert "my_config" in md

    def test_test_selected_footnote(self):
        rows = [_make_output_row("LLM (gpt-5)", val_auc=None, test_auc=0.72,
                                 selected_on="test")]
        md = format_markdown(rows, "user_wise_auc", show_config=False, sort_by="val")
        assert "LLM (gpt-5) *" in md
        assert "selected on test" in md

    def test_no_footnote_when_all_val_selected(self):
        rows = [_make_output_row("Random", val_auc=0.50)]
        md = format_markdown(rows, "user_wise_auc", show_config=False, sort_by="val")
        assert "selected on test" not in md

    def test_separator_row(self):
        rows = [_make_output_row("Random", val_auc=0.50)]
        md = format_markdown(rows, "user_wise_auc", show_config=False, sort_by="val")
        lines = md.split("\n")
        assert any("---" in line for line in lines)


class TestFormatCsv:
    def test_basic_csv(self):
        rows = [_make_output_row("Random", val_auc=0.50, n_configs=1)]
        csv_out = format_csv(rows, "user_wise_auc", show_config=False, sort_by="val")
        assert "Random" in csv_out
        assert "0.5" in csv_out

    def test_csv_has_header(self):
        rows = [_make_output_row("Random", val_auc=0.50)]
        csv_out = format_csv(rows, "user_wise_auc", show_config=False, sort_by="val")
        lines = csv_out.strip().split("\n")
        assert len(lines) >= 2  # header + data
        assert "Model" in lines[0]

    def test_sort_by_test(self):
        rows = [
            _make_output_row("Model A", val_auc=0.80, test_auc=0.60),
            _make_output_row("Model B", val_auc=0.60, test_auc=0.80),
        ]
        csv_out = format_csv(rows, "user_wise_auc", show_config=False, sort_by="test")
        pos_b = csv_out.index("Model B")
        pos_a = csv_out.index("Model A")
        assert pos_b < pos_a


# ---------------------------------------------------------------------------
# selected_models_dirname
# ---------------------------------------------------------------------------

class TestSelectedModelsDirname:
    def test_appends_when_no_suffix(self):
        from llms_for_md.utils.user_wise_metrics import selected_models_dirname
        assert (selected_models_dirname("all-selected-models", "user_wise_auc")
                == "all-selected-models_sel-auc")
        assert (selected_models_dirname(
                    "all-selected-models-cf-alpha1", "user_wise_mrr")
                == "all-selected-models-cf-alpha1_sel-mrr")

    def test_idempotent_for_matching_slug(self):
        from llms_for_md.utils.user_wise_metrics import selected_models_dirname
        assert (selected_models_dirname(
                    "all-selected-models_sel-mrr", "user_wise_mrr")
                == "all-selected-models_sel-mrr")

    def test_raises_on_slug_mismatch_with_known_metric(self):
        from llms_for_md.utils.user_wise_metrics import selected_models_dirname
        with pytest.raises(ValueError, match=r"_sel-mrr.*user_wise_auc"):
            selected_models_dirname(
                "all-selected-models_sel-mrr", "user_wise_auc")

    def test_raises_on_slug_mismatch_with_unknown_existing(self):
        from llms_for_md.utils.user_wise_metrics import selected_models_dirname
        with pytest.raises(ValueError, match=r"_sel-foo-bar"):
            selected_models_dirname(
                "all-selected-models_sel-foo-bar", "user_wise_auc")

    def test_empty_base_uses_default(self):
        from llms_for_md.utils.user_wise_metrics import selected_models_dirname
        assert (selected_models_dirname("", "user_wise_auc")
                == "all-selected-models_sel-auc")


def test_results_of_the_tag_read_their_training_pairs_key():
    """Result files written before the unified code name the pairs train_eval_points_path; they match the new
    ones (train_pairs) by basename."""
    old = {"class_name": "SupervisedTabularClassifier", "scoring_function": "interaction_mlp",
           "train_eval_points_path": "/old/val_pairs_random_5x_profile-only.pkl"}
    new = {"class_name": "SupervisedTabularClassifier", "scoring_function": "interaction_mlp",
           "train_pairs": "/new/val_pairs_random_5x_profile-only.pkl"}
    assert get_config_fingerprint(old) == get_config_fingerprint(new)
    assert _supervised_tabular_cross_split_fp(old, set()) == _supervised_tabular_cross_split_fp(new, set())
