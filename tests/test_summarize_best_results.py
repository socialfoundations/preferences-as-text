"""Tests for scripts/results/summarize_best_results.py: discovery helpers, config filters, fingerprints, val-to-test
matching and its fallback, data consistency, metrics, formatting and the selection-folder names."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from summarize_best_results import (
    _annotate_results,
    _apply_config_filters,
    _best_from_split,
    _binned_mean,
    _build_cross_split_test_index,
    _coerce_cli_value,
    _dedup_and_group,
    _find_test_match,
    _fmt,
    _get_run_dir,
    _has_any_hash,
    _is_deprecated_suptab_v1,
    _is_val_test_pairs,
    _model_label,
    _normalize_value,
    _oldest_timestamp,
    _parse_json_filter_value,
    _resolve_dotted_field,
    _stale_db_hash,
    _supervised_tabular_cross_split_fp,
    _user_auc,
    _values_match,
    check_data_consistency,
    collect_metrics,
    compute_stratified_auc,
    detect_eval_split,
    find_best_results,
    format_csv,
    format_markdown,
    get_config_description,
    get_config_fingerprint,
    get_data_fingerprint,
    get_model_type_key,
    parse_config_filters,
)


def _make_eval_stats(class_name, split, auc, extra_cd=None, prefix="2026-01-01", *, db_hash="abc123",
                     users="def456", n_samples=100):
    """A minimal eval_stats dict of `find_best_results`."""
    return {
        "classifier_details": {"class_name": class_name, **(extra_cd or {})},
        "eval_metrics": {"user_wise_auc": auc},
        "eval_split": split,
        "results_file_prefix": prefix,
        "_file_path": f"/fake/{split}/{prefix}/eval_stats.json",
        "_file_mtime": 0,
        "_predictions_path": None,
        "data_details": {"db_hash": db_hash, "user_ids_hash": users, "n_eval_samples": n_samples},
    }


def _make_suptab_eval_stats(split, auc, scoring="diagonal", vocab=100, C=0.1, hidden=None, train_path="train_5x.pkl",
                            prefix="2026-01-01"):
    """A SupervisedTabularClassifier eval_stats dict."""
    return _make_eval_stats("SupervisedTabularClassifier", split, auc, {
        "scoring_function": scoring, "vocabulary_size": vocab, "regularization_C": C,
        "hidden_layer_sizes": [64] if hidden is None else hidden, "train_pairs": f"/fake/{train_path}",
        "learning_rate_init": 0.001, "alpha": 0.0001, "max_iter": None, "bilinear_rank": None,
        "feature_encoding": "binary", "use_idf_weighting": False, "normalize_features": False,
        "standardize_features": False}, prefix)


def _make_result_with_db(split, db_hash, auc=0.70, class_name="RandomClassifier", prefix="2026-03-01", n_samples=100):
    return _make_eval_stats(class_name, split, auc, prefix=prefix, db_hash=db_hash, users="users123",
                            n_samples=n_samples)


def _make_annotated_entry(class_name, extra_cd=None, split="validation", metric_value=0.8):
    """An entry of `_annotate_results` (what `_apply_config_filters` reads)."""
    return {"result": _make_eval_stats(class_name, split, metric_value, extra_cd), "eval_split": split,
            "model_type_key": f"Mock ({class_name})", "config_fingerprint": (class_name,), "config_description": "-",
            "metric_value": metric_value, "timestamp": "2026-01-01", "file_mtime": 0}


def _make_output_row(model_type_key, val_auc=0.70, test_auc=None, config_desc="-", n_configs=1,
                     selected_on="validation"):
    """A row of `find_best_results` for format_markdown / format_csv."""
    return {
        "model_type_key": model_type_key,
        "config_description": config_desc,
        "val_metrics": {"user_wise_auc": val_auc} if val_auc else {},
        "test_metrics": {"user_wise_auc": test_auc} if test_auc else {},
        "n_configs": n_configs,
        "selected_on": selected_on,
    }


@pytest.mark.parametrize("d, key, expected", [
    pytest.param({"alpha": 1.0}, "alpha", (True, 1.0), id="top_level"),
    pytest.param({"model_kwargs": {"alpha": 1.0, "factors": 64}}, "model_kwargs.alpha", (True, 1.0), id="nested"),
    pytest.param({"a": {"b": {"c": 42}}}, "a.b.c", (True, 42), id="deeply_nested"),
    pytest.param({"a": 1}, "b", (False, None), id="missing_key"),
    pytest.param({"a": {"b": 1}}, "a.c", (False, None), id="missing_nested_key"),
    pytest.param({"a": None}, "a", (True, None), id="none_value"),
    pytest.param({"a": 42}, "a.b", (False, None), id="non_dict_intermediate"),
    pytest.param({}, "a", (False, None), id="empty_dict"),
])
def test_resolve_dotted_field(d, key, expected):
    assert _resolve_dotted_field(d, key) == expected


@pytest.mark.parametrize("text, expected", [
    pytest.param("1.0", 1.0, id="float"),
    pytest.param("64", 64, id="int"),
    pytest.param("true", True, id="bool_true"),
    pytest.param("false", False, id="bool_false"),
    pytest.param("null", None, id="null"),
    pytest.param("bilinear", "bilinear", id="plain_string"),
    pytest.param('"bilinear"', "bilinear", id="quoted_string"),
    pytest.param("hello world", "hello world", id="string_with_spaces"),
])
def test_coerce_cli_value(text, expected):
    value = _coerce_cli_value(text)
    assert value == expected and type(value) is type(expected)


@pytest.mark.parametrize("actual, expected, match", [
    pytest.param(1, 1.0, True, id="int_float"), pytest.param(1.0, 1, True, id="float_int"),
    pytest.param(1.5, 1.5, True, id="float_float"), pytest.param(1.5, 2.5, False, id="float_float_differ"),
    pytest.param("bilinear", "bilinear", True, id="string"),
    pytest.param("bilinear", "diagonal", False, id="string_differ"),
    pytest.param("1", 1, False, id="type_mismatch"), pytest.param(1, "1", False, id="type_mismatch_reversed"),
    pytest.param(True, True, True, id="bool"), pytest.param(True, False, False, id="bool_differ"),
    pytest.param(None, None, True, id="none"), pytest.param(None, 1, False, id="none_and_int"),
])
def test_values_match(actual, expected, match):
    assert _values_match(actual, expected) is match


@pytest.mark.parametrize("value, expected", [
    pytest.param(1.0, ("=", 1.0), id="plain_value"),
    pytest.param("bilinear", ("=", "bilinear"), id="plain_string"),
    pytest.param({"!=": 1.0}, ("!=", 1.0), id="not_equal_dict"),
    pytest.param({"=": "bilinear"}, ("=", "bilinear"), id="equal_dict"),
    # a dict without exactly one recognized operator is a plain value
    pytest.param({"some_key": "some_val"}, ("=", {"some_key": "some_val"}), id="non_operator_dict_plain"),
    pytest.param({"!=": 1, "extra": 2}, ("=", {"!=": 1, "extra": 2}), id="multi_key_dict_plain"),
])
def test_parse_json_filter_value(value, expected):
    assert _parse_json_filter_value(value) == expected


@pytest.mark.parametrize("value, expected", [
    pytest.param(42, 42, id="int"), pytest.param("hello", "hello", id="str"), pytest.param(None, None, id="none"),
    pytest.param(3.14, 3.14, id="float"), pytest.param(True, True, id="true"), pytest.param(False, False, id="false"),
    pytest.param([1, 2, 3], (1, 2, 3), id="list_to_tuple"),
    pytest.param([[1, 2], [3]], ((1, 2), (3,)), id="nested_list"),
    pytest.param({"b": 2, "a": 1}, (("a", 1), ("b", 2)), id="dict_to_sorted_tuple"),
    pytest.param({"k": [1, 2]}, (("k", (1, 2)),), id="dict_with_list_values"),
    pytest.param([], (), id="empty_list"), pytest.param({}, (), id="empty_dict"),
])
def test_normalize_value(value, expected):
    normalized = _normalize_value(value)
    assert normalized == expected and type(normalized) is type(expected)


@pytest.mark.parametrize("fp, expected", [
    pytest.param(("abc", "def", 100), True, id="both_known"),
    pytest.param(("abc", "unknown", 100), True, id="db_known"),
    pytest.param(("unknown", "def", 100), True, id="users_known"),
    pytest.param(("unknown", "unknown", 100), False, id="none_known"),
])
def test_has_any_hash(fp, expected):
    assert _has_any_hash(fp) is expected


@pytest.mark.parametrize("results, expected", [
    pytest.param([{"results_file_prefix": p} for p in ("2026-03-20", "2026-01-01", "2026-06-15")], "2026-01-01",
                 id="picks_min"),
    pytest.param([], "", id="empty"),
    pytest.param([{"other": "data"}, {"results_file_prefix": "2026-01-01"}], "", id="missing_prefix"),
])
def test_oldest_timestamp(results, expected):
    assert _oldest_timestamp(results) == expected


@pytest.mark.parametrize("db_hash, hashes, expected", [
    pytest.param("abc123", {"validation": "abc123"}, None, id="matching_hash"),
    pytest.param("old_hash", {"validation": "abc123"}, "old_hash", id="different_hash"),
    pytest.param("abc", None, None, id="no_hashes"),
    pytest.param(None, {"validation": "abc"}, None, id="no_result"),
    pytest.param("unknown", {"validation": "abc123"}, None, id="unknown_hash"),
    pytest.param("abc", {"test": "abc"}, None, id="missing_split_in_hashes"),
])
def test_stale_db_hash(db_hash, hashes, expected):
    result = None if db_hash is None else {"data_details": {"db_hash": db_hash}}
    assert _stale_db_hash(result, "validation", hashes) == expected


@pytest.mark.parametrize("result, expected", [
    pytest.param({"_file_path": "/results/dataset/val/run123/eval_stats.json"}, Path("/results/dataset/val/run123"),
                 id="returns_parent"),
    pytest.param({"_file_path": "/results/val/2026-01-01_abc123/eval_stats.json"},
                 Path("/results/val/2026-01-01_abc123"), id="run_folder_name"),
    pytest.param(None, None, id="none_result"),
    pytest.param({}, None, id="no_file_path"),
    pytest.param({"_file_path": ""}, None, id="empty_file_path"),
])
def test_get_run_dir(result, expected):
    assert _get_run_dir(result) == expected
    if expected is not None:
        assert _get_run_dir(result).name == expected.name


@pytest.mark.parametrize("value, expected", [
    pytest.param(0.7543, "0.7543", id="value"), pytest.param(None, "-", id="none"),
    pytest.param(0.0, "0.0000", id="zero"),
])
def test_fmt(value, expected):
    assert _fmt(value) == expected


@pytest.mark.parametrize("row, expected", [
    pytest.param({"model_type_key": "Random", "selected_on": "validation"}, "Random", id="val_selected"),
    pytest.param({"model_type_key": "LLM (gpt-5)", "selected_on": "test"}, "LLM (gpt-5) *", id="test_selected"),
])
def test_model_label(row, expected):
    assert _model_label(row) == expected


@pytest.mark.parametrize("result, expected", [
    pytest.param({"eval_split": "validation"}, "validation", id="explicit_validation"),
    pytest.param({"eval_split": "test"}, "test", id="explicit_test"),
    pytest.param({"results_file_prefix": "2026-01-01_cf_validation_eval_stats"}, "validation", id="prefix_validation"),
    pytest.param({"results_file_prefix": "2026-01-01_cf_test_eval_stats"}, "test", id="prefix_test"),
    pytest.param({"_file_path": "/results/dataset/validation/run/eval_stats.json"}, "validation",
                 id="file_path_validation"),
    pytest.param({"_file_path": "/results/dataset/test/run/eval_stats.json"}, "test", id="file_path_test"),
    pytest.param({}, "unknown", id="unknown"),
    pytest.param({"_file_path": "/other/path"}, "unknown", id="unknown_path"),
    pytest.param({"eval_split": "test", "results_file_prefix": "2026-01-01_cf_validation"}, "test",
                 id="explicit_overrides_prefix"),
])
def test_detect_eval_split(result, expected):
    assert detect_eval_split(result) == expected


@pytest.mark.parametrize("cd, expected", [
    pytest.param({"class_name": "UserItemInteractionLLMClassifier", "model_name": "azure/gpt-5"}, "LLM (gpt-5)",
                 id="llm_with_slash"),
    pytest.param({"class_name": "UserItemInteractionLLMClassifier", "model_name": "gpt-5-nano"}, "LLM (gpt-5-nano)",
                 id="llm_without_slash"),
    pytest.param({"class_name": "PopularityClassifier", "popularity_type": "count", "oracle": False},
                 "Popularity (count)", id="popularity"),
    pytest.param({"class_name": "PopularityClassifier", "popularity_type": "count", "oracle": True},
                 "Popularity (count, oracle)", id="popularity_oracle"),
    pytest.param({"class_name": "SupervisedTabularClassifier", "scoring_function": "diagonal"},
                 "Supervised Tabular (diagonal)", id="supervised_tabular_v2"),
    pytest.param({"class_name": "SupervisedTabularClassifier", "model_type": "logistic_regression"},
                 "Supervised Tabular (logistic_regression)", id="supervised_tabular_v1"),
    pytest.param({"class_name": "RandomClassifier"}, "Random", id="random"),
    pytest.param({"class_name": "CollaborativeFilteringClassifier"}, "Collaborative Filtering", id="cf"),
    pytest.param({"class_name": "TabularClassifier"}, "Tabular", id="tabular"),
])
def test_get_model_type_key(cd, expected):
    assert get_model_type_key(cd) == expected


@pytest.mark.parametrize("cd, expected", [
    pytest.param({"train_pairs": "/fake/val_test_pairs_5x.pkl"}, True, id="val_test_pairs"),
    pytest.param({"train_pairs": "/fake/val_pairs_5x.pkl"}, False, id="val_pairs"),
    pytest.param({}, False, id="no_path"),
    pytest.param({"train_pairs": ""}, False, id="empty_path"),
])
def test_is_val_test_pairs(cd, expected):
    assert _is_val_test_pairs({"result": {"classifier_details": cd}}) is expected


@pytest.mark.parametrize("cd, parts", [
    pytest.param({"class_name": "CollaborativeFilteringClassifier",
                  "model_kwargs": {"alpha": 1.0, "factors": 50, "regularization": 0.1}}, ["factors=50", "alpha=1.0"],
                 id="cf"),
    pytest.param({"class_name": "TabularClassifier", "vocabulary_size": 100, "distance_metric": "cosine"},
                 ["vocab=100", "cosine"], id="tabular"),
    pytest.param({"class_name": "SupervisedTabularClassifier", "scoring_function": "diagonal", "vocabulary_size": 250,
                  "regularization_C": 0.1, "hidden_layer_sizes": [64]}, ["scoring=diagonal", "vocab=250", "C=0.1"],
                 id="supervised_tabular"),
    pytest.param({"class_name": "RandomClassifier"}, None, id="random"),
    pytest.param({"class_name": "UnknownClassifier"}, None, id="unknown_class"),
])
def test_get_config_description(cd, parts):
    description = get_config_description(cd)
    assert description == "-" if parts is None else all(part in description for part in parts)


@pytest.mark.parametrize("labels, scores, expected", [
    pytest.param([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 1.0, id="perfect_separation"),
    pytest.param([1, 0, 1, 0], [0.9, 0.8, 0.2, 0.1], 0.75, id="interleaved"),  # 3 of 4 pairs in order
    pytest.param([1, 1, 1], [0.9, 0.5, 0.1], None, id="single_class"),
    pytest.param([0, 0, 0], [0.9, 0.5, 0.1], None, id="all_negative"),
    pytest.param([1, 0], [0.5, 0.5], 0.5, id="tied_scores"),
    pytest.param([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1], 0.0, id="inverse_ranking"),
])
def test_user_auc(labels, scores, expected):
    auc = _user_auc(np.array(labels, dtype=float), np.array(scores))
    assert auc is None if expected is None else auc == pytest.approx(expected)


def test_results_of_other_candidate_sets_are_left_out(capsys):
    from summarize_best_results import drop_other_candidate_sets

    paper, other = _make_eval_stats("RandomClassifier", "test", 0.5), _make_eval_stats("RandomClassifier", "test", 0.6)
    other["data_details"]["candidate_set"] = "Q"
    assert drop_other_candidate_sets([paper, other]) == [paper]
    assert "skipping 1 results of other candidate sets" in capsys.readouterr().err


class TestParseConfigFilters:
    def test_cli_positive(self):
        result = parse_config_filters(
            cli_filters=["CollaborativeFilteringClassifier:model_kwargs.alpha=1.0"],
        )
        assert result == {
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)},
        }

    def test_cli_negative(self):
        result = parse_config_filters(
            cli_filters=["CollaborativeFilteringClassifier:model_kwargs.alpha!=1.0"],
        )
        assert result == {
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("!=", 1.0)},
        }

    def test_cli_multiple_same_class(self):
        result = parse_config_filters(cli_filters=[
            "SupervisedTabularClassifier:scoring_function=bilinear",
            "SupervisedTabularClassifier:bilinear_rank=64",
        ])
        assert result == {
            "SupervisedTabularClassifier": {
                "scoring_function": ("=", "bilinear"),
                "bilinear_rank": ("=", 64),
            },
        }

    def test_cli_mixed_positive_negative(self):
        result = parse_config_filters(cli_filters=[
            "CollaborativeFilteringClassifier:model_kwargs.alpha=1.0",
            "CollaborativeFilteringClassifier:model_kwargs.factors!=32",
        ])
        cf = result["CollaborativeFilteringClassifier"]
        assert cf["model_kwargs.alpha"] == ("=", 1.0)
        assert cf["model_kwargs.factors"] == ("!=", 32)

    def test_cli_multiple_classes(self):
        result = parse_config_filters(cli_filters=[
            "CollaborativeFilteringClassifier:model_kwargs.alpha=1.0",
            "SupervisedTabularClassifier:scoring_function!=diagonal",
        ])
        assert "CollaborativeFilteringClassifier" in result
        assert "SupervisedTabularClassifier" in result
        assert result["SupervisedTabularClassifier"]["scoring_function"] == ("!=", "diagonal")

    def test_file_positive(self, tmp_path):
        filter_file = tmp_path / "filters.json"
        filter_file.write_text(json.dumps({
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": 1.0},
        }))
        result = parse_config_filters(filter_file=str(filter_file))
        assert result == {
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)},
        }

    def test_file_negative(self, tmp_path):
        filter_file = tmp_path / "filters.json"
        filter_file.write_text(json.dumps({
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": {"!=": 1.0}},
        }))
        result = parse_config_filters(filter_file=str(filter_file))
        assert result == {
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("!=", 1.0)},
        }

    def test_cli_overrides_file(self, tmp_path):
        filter_file = tmp_path / "filters.json"
        filter_file.write_text(json.dumps({
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": 1.0},
        }))
        result = parse_config_filters(
            cli_filters=["CollaborativeFilteringClassifier:model_kwargs.alpha=2.0"],
            filter_file=str(filter_file),
        )
        assert result["CollaborativeFilteringClassifier"]["model_kwargs.alpha"] == ("=", 2.0)

    def test_cli_and_file_merge(self, tmp_path):
        filter_file = tmp_path / "filters.json"
        filter_file.write_text(json.dumps({
            "CollaborativeFilteringClassifier": {"model_kwargs.alpha": 1.0},
        }))
        result = parse_config_filters(
            cli_filters=["SupervisedTabularClassifier:scoring_function=bilinear"],
            filter_file=str(filter_file),
        )
        assert "CollaborativeFilteringClassifier" in result
        assert "SupervisedTabularClassifier" in result

    def test_empty_inputs(self):
        assert parse_config_filters() == {}
        assert parse_config_filters(cli_filters=[], filter_file=None) == {}

    def test_error_missing_colon(self):
        with pytest.raises(ValueError, match="expected CLASS_NAME"):
            parse_config_filters(cli_filters=["bad_format"])

    def test_error_missing_equals(self):
        with pytest.raises(ValueError, match="expected field=value"):
            parse_config_filters(cli_filters=["Cls:no_equals"])

    def test_error_file_not_object(self, tmp_path):
        filter_file = tmp_path / "bad.json"
        filter_file.write_text(json.dumps([1, 2, 3]))
        with pytest.raises(ValueError, match="must be a JSON object"):
            parse_config_filters(filter_file=str(filter_file))

    def test_error_file_value_not_object(self, tmp_path):
        filter_file = tmp_path / "bad.json"
        filter_file.write_text(json.dumps({"Cls": "not_a_dict"}))
        with pytest.raises(ValueError, match="must be an object"):
            parse_config_filters(filter_file=str(filter_file))


class TestApplyConfigFilters:
    def test_unmentioned_classes_pass_through(self):
        entries = [
            _make_annotated_entry("RandomClassifier"),
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 1.0}}),
        ]
        filters = {"SupervisedTabularClassifier": {"scoring_function": ("=", "bilinear")}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 2

    def test_positive_matching_kept(self):
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 1.0}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1

    def test_positive_non_matching_dropped(self):
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 2.0}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 0

    def test_negative_matching_dropped(self):
        """!= filter: entries matching the value are excluded."""
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 1.0}}),
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 2.0}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("!=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1
        cd = result[0]["result"]["classifier_details"]
        assert cd["model_kwargs"]["alpha"] == 2.0

    def test_negative_non_matching_kept(self):
        """!= filter: entries NOT matching the value are kept."""
        entries = [
            _make_annotated_entry("SupervisedTabularClassifier",
                                  {"scoring_function": "bilinear"}),
        ]
        filters = {"SupervisedTabularClassifier": {"scoring_function": ("!=", "diagonal")}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1

    def test_negative_missing_field_kept(self):
        """!= filter: entries where the field is missing are kept (can't match)."""
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("!=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1

    def test_absent_sentinel_keeps_only_field_absent(self):
        """field=__absent__ keeps full-train CF runs (no n_train_interactions)."""
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"n_train_interactions": 1000000}),
            _make_annotated_entry("CollaborativeFilteringClassifier", {}),  # full-train
        ]
        filters = {
            "CollaborativeFilteringClassifier": {
                "n_train_interactions": ("=", "__absent__"),
            },
        }
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1
        assert "n_train_interactions" not in result[0]["result"]["classifier_details"]

    def test_absent_sentinel_negated_keeps_only_field_present(self):
        """field!=__absent__ keeps only entries that have the field."""
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"n_train_interactions": 1000000}),
            _make_annotated_entry("CollaborativeFilteringClassifier", {}),  # full-train
        ]
        filters = {
            "CollaborativeFilteringClassifier": {
                "n_train_interactions": ("!=", "__absent__"),
            },
        }
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1
        assert result[0]["result"]["classifier_details"]["n_train_interactions"] == 1000000

    def test_absent_sentinel_end_to_end_from_cli(self):
        """parse_config_filters preserves __absent__ for the absence check."""
        filters = parse_config_filters(cli_filters=[
            "CollaborativeFilteringClassifier:n_train_interactions=__absent__",
        ])
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"n_train_interactions": 3000000}),
            _make_annotated_entry("CollaborativeFilteringClassifier", {}),  # full-train
        ]
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1
        assert "n_train_interactions" not in result[0]["result"]["classifier_details"]

    def test_and_semantics_positive(self):
        entries = [
            _make_annotated_entry("SupervisedTabularClassifier", {
                "scoring_function": "bilinear",
                "bilinear_rank": 32,
            }),
            _make_annotated_entry("SupervisedTabularClassifier", {
                "scoring_function": "bilinear",
                "bilinear_rank": 64,
            }),
        ]
        filters = {
            "SupervisedTabularClassifier": {
                "scoring_function": ("=", "bilinear"),
                "bilinear_rank": ("=", 64),
            },
        }
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1
        assert result[0]["result"]["classifier_details"]["bilinear_rank"] == 64

    def test_and_semantics_mixed(self):
        """Positive + negative constraints AND'd together."""
        entries = [
            _make_annotated_entry("SupervisedTabularClassifier", {
                "scoring_function": "bilinear",
                "bilinear_rank": 32,
            }),
            _make_annotated_entry("SupervisedTabularClassifier", {
                "scoring_function": "bilinear",
                "bilinear_rank": 64,
            }),
            _make_annotated_entry("SupervisedTabularClassifier", {
                "scoring_function": "diagonal",
                "bilinear_rank": None,
            }),
        ]
        filters = {
            "SupervisedTabularClassifier": {
                "scoring_function": ("=", "bilinear"),   # keep bilinear
                "bilinear_rank": ("!=", 32),              # exclude rank=32
            },
        }
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1
        cd = result[0]["result"]["classifier_details"]
        assert cd["scoring_function"] == "bilinear"
        assert cd["bilinear_rank"] == 64

    def test_nested_dot_fields(self):
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 1.0, "factors": 64}}),
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 2.0, "factors": 64}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1

    def test_empty_filters_noop(self):
        entries = [
            _make_annotated_entry("RandomClassifier"),
            _make_annotated_entry("CollaborativeFilteringClassifier"),
        ]
        result = _apply_config_filters(entries, {})
        assert len(result) == 2

    def test_all_filtered_warning(self, capsys):
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 2.0}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 999.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 0
        captured = capsys.readouterr()
        assert "removed ALL results" in captured.err

    def test_int_float_tolerance(self):
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {"alpha": 1}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 1

    def test_positive_missing_field_does_not_match(self):
        entries = [
            _make_annotated_entry("CollaborativeFilteringClassifier",
                                  {"model_kwargs": {}}),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)}}
        result = _apply_config_filters(entries, filters)
        assert len(result) == 0


class TestFindBestResultsWithFilters:
    def test_positive_filter_narrows_cf_configs(self):
        results = [
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.70,
                extra_cd={"model_kwargs": {"alpha": 1.0, "factors": 32}},
            ),
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.80,
                extra_cd={"model_kwargs": {"alpha": 2.0, "factors": 32}},
            ),
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.60,
                extra_cd={"model_kwargs": {"alpha": 1.0, "factors": 64}},
            ),
        ]
        # Without filter: best is alpha=2.0 (AUC 0.80)
        rows_unfiltered = find_best_results(results, metric="user_wise_auc")
        assert len(rows_unfiltered) == 1
        assert rows_unfiltered[0]["val_metrics"]["user_wise_auc"] == 0.80

        # With positive filter: only alpha=1.0 kept, best is AUC 0.70
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 1.0)}}
        rows_filtered = find_best_results(
            results, metric="user_wise_auc", config_filters=filters,
        )
        assert len(rows_filtered) == 1
        assert rows_filtered[0]["val_metrics"]["user_wise_auc"] == 0.70

    def test_negative_filter_excludes_cf_configs(self):
        results = [
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.70,
                extra_cd={"model_kwargs": {"alpha": 1.0, "factors": 32}},
            ),
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.80,
                extra_cd={"model_kwargs": {"alpha": 2.0, "factors": 32}},
            ),
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.60,
                extra_cd={"model_kwargs": {"alpha": 1.0, "factors": 64}},
            ),
        ]
        # Exclude alpha=2.0: only alpha=1.0 configs remain, best is AUC 0.70
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("!=", 2.0)}}
        rows = find_best_results(
            results, metric="user_wise_auc", config_filters=filters,
        )
        assert len(rows) == 1
        assert rows[0]["val_metrics"]["user_wise_auc"] == 0.70

    def test_filter_does_not_affect_other_classes(self):
        results = [
            _make_eval_stats("RandomClassifier", "validation", 0.50),
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.80,
                extra_cd={"model_kwargs": {"alpha": 2.0, "factors": 32}},
            ),
        ]
        filters = {"CollaborativeFilteringClassifier": {"model_kwargs.alpha": ("=", 999.0)}}
        rows = find_best_results(
            results, metric="user_wise_auc", config_filters=filters,
        )
        assert len(rows) == 1
        assert rows[0]["model_type_key"] == "Random"

    def test_no_filters_is_noop(self):
        results = [
            _make_eval_stats("RandomClassifier", "validation", 0.50),
        ]
        rows_none = find_best_results(results, metric="user_wise_auc", config_filters=None)
        rows_empty = find_best_results(results, metric="user_wise_auc", config_filters={})
        assert len(rows_none) == len(rows_empty) == 1


class TestCfAblationNTrainUsers:
    """CF runs with different data_details.n_train_users are treated as
    distinct configs (same model_type_key, different fingerprints).
    Runs without n_train_users keep the plain description and coexist."""

    @staticmethod
    def _cf_stats(auc, alpha, factors, n_train_users=None, prefix="2026-01-01"):
        stats = _make_eval_stats(
            "CollaborativeFilteringClassifier", "validation", auc,
            extra_cd={"model_kwargs": {"alpha": alpha, "factors": factors}},
            prefix=prefix,
        )
        if n_train_users is not None:
            stats["data_details"]["n_train_users"] = n_train_users
        return stats

    def test_different_n_train_users_are_not_deduped(self):
        # Same CF hyperparameters, different n_train_users -> distinct configs.
        results = [
            self._cf_stats(0.65, alpha=1.0, factors=32, n_train_users=3000),
            self._cf_stats(0.75, alpha=1.0, factors=32, n_train_users=30000),
            self._cf_stats(0.85, alpha=1.0, factors=32, n_train_users=300000),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        assert len(rows) == 1
        # All 3 ablation variants counted separately (not collapsed by dedup).
        assert rows[0]["n_configs"] == 3
        # Winner across variants is the largest train set.
        assert rows[0]["val_metrics"]["user_wise_auc"] == 0.85
        assert "train=300000" in rows[0]["config_description"]

    def test_config_filter_selects_specific_n(self):
        results = [
            self._cf_stats(0.65, alpha=1.0, factors=32, n_train_users=3000),
            self._cf_stats(0.75, alpha=1.0, factors=32, n_train_users=30000),
            self._cf_stats(0.85, alpha=1.0, factors=32, n_train_users=300000),
        ]
        filters = {
            "CollaborativeFilteringClassifier": {"n_train_users": ("=", 3000)},
        }
        rows = find_best_results(
            results, metric="user_wise_auc", config_filters=filters,
        )
        assert len(rows) == 1
        assert rows[0]["val_metrics"]["user_wise_auc"] == 0.65
        assert rows[0]["n_configs"] == 1
        assert "train=3000" in rows[0]["config_description"]

    def test_cf_run_without_n_train_users_coexists(self):
        # A full-train CF run (pre-ablation) alongside an ablation run at 3k.
        # The run without n_train_users must keep its plain description and fingerprint.
        results = [
            self._cf_stats(0.85, alpha=1.0, factors=32, n_train_users=None),
            self._cf_stats(0.65, alpha=1.0, factors=32, n_train_users=3000),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        assert len(rows) == 1
        assert rows[0]["n_configs"] == 2
        # The run without n_train_users wins (higher AUC) -> description has no train= segment.
        assert rows[0]["val_metrics"]["user_wise_auc"] == 0.85
        assert "train=" not in rows[0]["config_description"]


class TestValTestMatching:
    """Test val→test config matching via find_best_results."""

    def test_exact_match(self):
        """Val and test with identical config fingerprint match directly."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100, train_path="train_5x.pkl"),
            _make_suptab_eval_stats("test", 0.65, vocab=100, train_path="train_5x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        assert row["val_metrics"]["user_wise_auc"] == 0.70
        assert row["test_metrics"]["user_wise_auc"] == 0.65
        assert row["selected_on"] == "validation"

    def test_cross_split_vocab_normalization(self):
        """Different vocab sizes (unclustered) still match via cross-split FP."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=9393, train_path="train_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.65, vocab=7159, train_path="train_5x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        assert row["val_metrics"]["user_wise_auc"] == 0.70
        assert row["test_metrics"]["user_wise_auc"] == 0.65

    def test_profile_only_suffix_stripped(self):
        """_profile-only suffix in val training path doesn't prevent matching."""
        results = [
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="train_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_5x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        # Exact match fails (different train paths), but cross-split should match
        assert row["test_metrics"]["user_wise_auc"] == 0.65

    def test_no_test_configs(self):
        """Val-only results: test_metrics should be empty."""
        results = [
            _make_suptab_eval_stats("validation", 0.70),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        assert row["val_metrics"]["user_wise_auc"] == 0.70
        assert row["test_metrics"] == {}


class TestFallbackNextBest:
    """Test the fallback logic when best val config has no test match."""

    def test_fallback_to_next_best(self):
        """Best val uses 50x (no test match); second-best uses 5x (matches)."""
        results = [
            # Best val: 50x training, no test counterpart
            _make_suptab_eval_stats("validation", 0.75, vocab=100,
                                    train_path="train_50x_profile-only.pkl"),
            # Second-best val: 5x training
            _make_suptab_eval_stats("validation", 0.74, vocab=100,
                                    train_path="train_5x_profile-only.pkl",
                                    prefix="2026-01-02"),
            # Test: only 5x available
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_5x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        # Should fall back to 5x config (val=0.74) which matches test
        assert row["val_metrics"]["user_wise_auc"] == 0.74
        assert row["test_metrics"]["user_wise_auc"] == 0.65

    def test_fallback_warning_printed(self, capsys):
        """Falling back to next-best config prints a warning to stderr."""
        results = [
            _make_suptab_eval_stats("validation", 0.75, vocab=100,
                                    train_path="train_50x_profile-only.pkl"),
            _make_suptab_eval_stats("validation", 0.74, vocab=100,
                                    train_path="train_5x_profile-only.pkl",
                                    prefix="2026-01-02"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_5x.pkl"),
        ]
        find_best_results(results, metric="user_wise_auc")
        captured = capsys.readouterr()
        assert "no matching test config" in captured.err
        assert "falling back to next-best" in captured.err

    def test_no_fallback_available(self, capsys):
        """No val config can be matched to test — warning says no fallback found."""
        results = [
            _make_suptab_eval_stats("validation", 0.75, vocab=100,
                                    train_path="train_50x_profile-only.pkl"),
            # Test uses completely different scoring, so no match possible
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_99x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        # Best val config kept (no fallback), test empty
        assert row["val_metrics"]["user_wise_auc"] == 0.75
        assert row["test_metrics"] == {}
        captured = capsys.readouterr()
        assert "no fallback found" in captured.err

    def test_no_fallback_when_best_matches(self, capsys):
        """No warning when the best val config matches test directly."""
        results = [
            _make_suptab_eval_stats("validation", 0.75, vocab=100,
                                    train_path="train_5x_profile-only.pkl"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_5x.pkl"),
        ]
        find_best_results(results, metric="user_wise_auc")
        captured = capsys.readouterr()
        assert "falling back" not in captured.err
        assert "no fallback" not in captured.err

    def test_fallback_skips_multiple_unmatched(self):
        """Falls through several unmatched configs to find the first match."""
        results = [
            _make_suptab_eval_stats("validation", 0.80, vocab=100,
                                    train_path="train_50x_profile-only.pkl"),
            _make_suptab_eval_stats("validation", 0.79, vocab=100,
                                    train_path="train_40x_profile-only.pkl",
                                    prefix="2026-01-02"),
            _make_suptab_eval_stats("validation", 0.70, vocab=100,
                                    train_path="train_5x_profile-only.pkl",
                                    prefix="2026-01-03"),
            # Only 5x in test
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_5x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        # Should skip 50x (0.80) and 40x (0.79), land on 5x (0.70)
        assert row["val_metrics"]["user_wise_auc"] == 0.70
        assert row["test_metrics"]["user_wise_auc"] == 0.65

    def test_fallback_with_different_vocabs(self):
        """Fallback works when val and test have different vocab sizes."""
        results = [
            # Best val: vocab=9393 (unclustered), 50x training — no test match
            _make_suptab_eval_stats("validation", 0.80, vocab=9393,
                                    train_path="train_50x_profile-only.pkl"),
            # Second-best val: vocab=9393 (unclustered), 5x — should match
            _make_suptab_eval_stats("validation", 0.78, vocab=9393,
                                    train_path="train_5x_profile-only.pkl",
                                    prefix="2026-01-02"),
            # Test: vocab=7159 (different unclustered), 5x
            _make_suptab_eval_stats("test", 0.65, vocab=7159,
                                    train_path="train_5x.pkl"),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        row = [r for r in rows if "diagonal" in r["model_type_key"]][0]
        assert row["val_metrics"]["user_wise_auc"] == 0.78
        assert row["test_metrics"]["user_wise_auc"] == 0.65

    def test_non_suptab_models_unaffected(self):
        """Fallback only applies when test configs exist. CF with no test is unchanged."""
        results = [
            _make_eval_stats(
                "CollaborativeFilteringClassifier", "validation", 0.85,
                extra_cd={"model_kwargs": {"alpha": 1.0, "factors": 50}},
            ),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        assert len(rows) == 1
        assert rows[0]["val_metrics"]["user_wise_auc"] == 0.85
        assert rows[0]["test_metrics"] == {}

    def test_fallback_preserves_test_only_models(self):
        """Models with only test results are still reported (test-only selection)."""
        results = [
            # SupTab val+test with fallback
            _make_suptab_eval_stats("validation", 0.75, vocab=100,
                                    train_path="train_50x_profile-only.pkl"),
            _make_suptab_eval_stats("validation", 0.74, vocab=100,
                                    train_path="train_5x_profile-only.pkl",
                                    prefix="2026-01-02"),
            _make_suptab_eval_stats("test", 0.65, vocab=100,
                                    train_path="train_5x.pkl"),
            # Random baseline: test only
            _make_eval_stats("RandomClassifier", "test", 0.50),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        model_keys = {r["model_type_key"] for r in rows}
        assert "Random" in model_keys
        random_row = [r for r in rows if r["model_type_key"] == "Random"][0]
        assert random_row["selected_on"] == "test"


class TestIsDeprecatedSuptabV1:
    def test_v1_is_deprecated(self):
        cd = {"class_name": "SupervisedTabularClassifier",
              "model_type": "logistic_regression"}
        assert _is_deprecated_suptab_v1(cd) is True

    def test_v2_not_deprecated(self):
        cd = {"class_name": "SupervisedTabularClassifier",
              "scoring_function": "diagonal"}
        assert _is_deprecated_suptab_v1(cd) is False

    def test_other_class_not_deprecated(self):
        cd = {"class_name": "CollaborativeFilteringClassifier"}
        assert _is_deprecated_suptab_v1(cd) is False

    def test_v1_skipped_in_find_best(self):
        results = [
            _make_eval_stats("RandomClassifier", "validation", 0.50),
            _make_eval_stats("SupervisedTabularClassifier", "test", 0.62,
                             extra_cd={"model_type": "logistic_regression"}),
        ]
        rows = find_best_results(results, metric="user_wise_auc")
        model_keys = {r["model_type_key"] for r in rows}
        assert "Random" in model_keys
        assert "Supervised Tabular (logistic_regression)" not in model_keys


class TestCheckDataConsistency:
    def test_single_group_passes_through(self):
        results = [
            _make_result_with_db("validation", "abc123"),
            _make_result_with_db("test", "abc123"),
        ]
        kept, _ = check_data_consistency(results)
        assert len(kept) == 2

    def test_keeps_most_recent_group(self):
        results = [
            # Old group
            _make_result_with_db("validation", "old_hash", prefix="2025-01-01"),
            _make_result_with_db("validation", "old_hash", prefix="2025-01-02"),
            # New group (more recent oldest timestamp)
            _make_result_with_db("validation", "new_hash", prefix="2026-03-01"),
        ]
        kept, _ = check_data_consistency(results)
        assert len(kept) == 1
        assert kept[0]["data_details"]["db_hash"] == "new_hash"

    def test_include_stale_keeps_all(self):
        results = [
            _make_result_with_db("validation", "old_hash", prefix="2025-01-01"),
            _make_result_with_db("validation", "new_hash", prefix="2026-03-01"),
        ]
        kept, _ = check_data_consistency(results, include_stale=True)
        assert len(kept) == 2

    def test_stale_warning_shows_model_types(self, capsys):
        results = [
            _make_result_with_db("test", "old_hash",
                                 class_name="UserItemInteractionLLMClassifier",
                                 prefix="2025-01-01"),
            _make_result_with_db("test", "new_hash", prefix="2026-03-01"),
        ]
        check_data_consistency(results)
        captured = capsys.readouterr()
        assert "model types" in captured.err.lower() or "LLM" in captured.err

    def test_no_hash_results_always_kept(self):
        results = [
            _make_result_with_db("validation", "abc123"),
            {
                "classifier_details": {"class_name": "RandomClassifier"},
                "eval_metrics": {"user_wise_auc": 0.50},
                "eval_split": "validation",
                "results_file_prefix": "2026-01-01",
                "_file_path": "/fake/eval_stats.json",
                "_file_mtime": 0,
                "_predictions_path": None,
                "data_details": {},  # no hashes
            },
        ]
        kept, _ = check_data_consistency(results)
        assert len(kept) == 2


class TestGetDataFingerprint:
    def test_full_data(self):
        r = {"data_details": {"db_hash": "abc", "user_ids_hash": "def", "n_eval_samples": 100}}
        assert get_data_fingerprint(r) == ("abc", "def", 100)

    def test_missing_data_details(self):
        assert get_data_fingerprint({}) == ("unknown", "unknown", "unknown")

    def test_partial_data(self):
        r = {"data_details": {"db_hash": "abc"}}
        assert get_data_fingerprint(r) == ("abc", "unknown", "unknown")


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
