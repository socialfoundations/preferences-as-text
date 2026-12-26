"""Tests for scripts/results/summarize_best_results.py: discovery helpers, config filters, fingerprints, val-to-test
matching and its fallback, data consistency, metrics, formatting and the selection-folder names."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from llms_for_md.utils.user_wise_metrics import selected_eval_stats, selected_models_dirname
from summarize_best_results import (
    Unselectable,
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
    discover_results,
    drop_other_candidate_sets,
    find_best_results,
    format_csv,
    format_markdown,
    get_config_description,
    get_config_fingerprint,
    get_data_fingerprint,
    get_model_type_key,
    parse_config_filters,
    update_symlinks,
)

CF, SUPTAB = "CollaborativeFilteringClassifier", "SupervisedTabularClassifier"
SUPTAB_KEY = "Supervised Tabular (diagonal)"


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


def suptab(split, auc, train, vocab=100, prefix="2026-01-01"):
    """A SupervisedTabularClassifier (diagonal) eval_stats dict trained on the pairs file `train`."""
    return _make_eval_stats(SUPTAB, split, auc, {
        "scoring_function": "diagonal", "vocabulary_size": vocab, "regularization_C": 0.1, "hidden_layer_sizes": [64],
        "train_pairs": f"/fake/{train}", "learning_rate_init": 0.001, "alpha": 0.0001, "max_iter": None,
        "bilinear_rank": None, "feature_encoding": "binary", "use_idf_weighting": False, "normalize_features": False,
        "standardize_features": False}, prefix)


def best_row(results):
    """The diagonal Supervised Tabular row of `find_best_results`."""
    return [r for r in find_best_results(results, metric="user_wise_auc") if r["model_type_key"] == SUPTAB_KEY][0]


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
    paper, other = _make_eval_stats("RandomClassifier", "test", 0.5), _make_eval_stats("RandomClassifier", "test", 0.6)
    other["data_details"]["candidate_set"] = "Q"
    assert drop_other_candidate_sets([paper, other]) == [paper]
    assert "skipping 1 results of other candidate sets" in capsys.readouterr().err


ALPHA_1 = ("model_kwargs.alpha", ("=", 1.0))


@pytest.mark.parametrize("cli, expected", [
    pytest.param([f"{CF}:model_kwargs.alpha=1.0"], {CF: dict([ALPHA_1])}, id="cli_positive"),
    pytest.param([f"{CF}:model_kwargs.alpha!=1.0"], {CF: {"model_kwargs.alpha": ("!=", 1.0)}}, id="cli_negative"),
    pytest.param([f"{SUPTAB}:scoring_function=bilinear", f"{SUPTAB}:bilinear_rank=64"],
                 {SUPTAB: {"scoring_function": ("=", "bilinear"), "bilinear_rank": ("=", 64)}},
                 id="cli_multiple_same_class"),
    pytest.param([f"{CF}:model_kwargs.alpha=1.0", f"{CF}:model_kwargs.factors!=32"],
                 {CF: {"model_kwargs.alpha": ("=", 1.0), "model_kwargs.factors": ("!=", 32)}},
                 id="cli_mixed_positive_negative"),
    pytest.param([f"{CF}:model_kwargs.alpha=1.0", f"{SUPTAB}:scoring_function!=diagonal"],
                 {CF: dict([ALPHA_1]), SUPTAB: {"scoring_function": ("!=", "diagonal")}}, id="cli_multiple_classes"),
])
def test_parse_config_filters_cli(cli, expected):
    assert parse_config_filters(cli_filters=cli) == expected


@pytest.mark.parametrize("content, cli, expected", [
    pytest.param({CF: {"model_kwargs.alpha": 1.0}}, None, {CF: dict([ALPHA_1])}, id="file_positive"),
    pytest.param({CF: {"model_kwargs.alpha": {"!=": 1.0}}}, None, {CF: {"model_kwargs.alpha": ("!=", 1.0)}},
                 id="file_negative"),
    pytest.param({CF: {"model_kwargs.alpha": 1.0}}, [f"{CF}:model_kwargs.alpha=2.0"],
                 {CF: {"model_kwargs.alpha": ("=", 2.0)}}, id="cli_overrides_file"),
    pytest.param({CF: {"model_kwargs.alpha": 1.0}}, [f"{SUPTAB}:scoring_function=bilinear"],
                 {CF: dict([ALPHA_1]), SUPTAB: {"scoring_function": ("=", "bilinear")}}, id="cli_and_file_merge"),
])
def test_parse_config_filters_file(tmp_path, content, cli, expected):
    (tmp_path / "filters.json").write_text(json.dumps(content))
    assert parse_config_filters(cli_filters=cli, filter_file=str(tmp_path / "filters.json")) == expected


@pytest.mark.parametrize("cli, content, match", [
    pytest.param(["bad_format"], None, "expected CLASS_NAME", id="error_missing_colon"),
    pytest.param(["Cls:no_equals"], None, "expected field=value", id="error_missing_equals"),
    pytest.param(None, [1, 2, 3], "must be a JSON object", id="error_file_not_object"),
    pytest.param(None, {"Cls": "not_a_dict"}, "must be an object", id="error_file_value_not_object"),
])
def test_parse_config_filters_errors(tmp_path, cli, content, match):
    (tmp_path / "bad.json").write_text(json.dumps(content))
    with pytest.raises(ValueError, match=match):
        parse_config_filters(cli_filters=cli, filter_file=None if content is None else str(tmp_path / "bad.json"))


def test_parse_config_filters_empty_inputs():
    assert parse_config_filters() == {}
    assert parse_config_filters(cli_filters=[], filter_file=None) == {}


def _rank(rank, scoring="bilinear"):
    return (SUPTAB, {"scoring_function": scoring, "bilinear_rank": rank})


def _alpha(alpha, **kwargs):
    return (CF, {"model_kwargs": {"alpha": alpha, **kwargs}})


@pytest.mark.parametrize("entries, filters, kept", [
    pytest.param([("RandomClassifier", None), _alpha(1.0)], {SUPTAB: {"scoring_function": ("=", "bilinear")}}, [0, 1],
                 id="unmentioned_classes_pass_through"),
    pytest.param([_alpha(1.0)], {CF: dict([ALPHA_1])}, [0], id="positive_matching_kept"),
    pytest.param([_alpha(2.0)], {CF: dict([ALPHA_1])}, [], id="positive_non_matching_dropped"),
    pytest.param([_alpha(1.0), _alpha(2.0)], {CF: {"model_kwargs.alpha": ("!=", 1.0)}}, [1],
                 id="negative_matching_dropped"),
    pytest.param([(SUPTAB, {"scoring_function": "bilinear"})], {SUPTAB: {"scoring_function": ("!=", "diagonal")}}, [0],
                 id="negative_non_matching_kept"),
    # a missing field cannot match, so != keeps it and = drops it
    pytest.param([(CF, {"model_kwargs": {}})], {CF: {"model_kwargs.alpha": ("!=", 1.0)}}, [0],
                 id="negative_missing_field_kept"),
    pytest.param([(CF, {"model_kwargs": {}})], {CF: dict([ALPHA_1])}, [], id="positive_missing_field_does_not_match"),
    # field=__absent__ keeps the full-train CF runs (no n_train_interactions); != keeps only those with the field
    pytest.param([(CF, {"n_train_interactions": 1000000}), (CF, {})],
                 {CF: {"n_train_interactions": ("=", "__absent__")}}, [1],
                 id="absent_sentinel_keeps_only_field_absent"),
    pytest.param([(CF, {"n_train_interactions": 1000000}), (CF, {})],
                 {CF: {"n_train_interactions": ("!=", "__absent__")}}, [0],
                 id="absent_sentinel_negated_keeps_only_field_present"),
    pytest.param([_rank(32), _rank(64)], {SUPTAB: {"scoring_function": ("=", "bilinear"), "bilinear_rank": ("=", 64)}},
                 [1], id="and_semantics_positive"),
    pytest.param([_rank(32), _rank(64), _rank(None, "diagonal")],
                 {SUPTAB: {"scoring_function": ("=", "bilinear"), "bilinear_rank": ("!=", 32)}}, [1],
                 id="and_semantics_mixed"),
    pytest.param([_alpha(1.0, factors=64), _alpha(2.0, factors=64)], {CF: dict([ALPHA_1])}, [0],
                 id="nested_dot_fields"),
    pytest.param([("RandomClassifier", None), (CF, None)], {}, [0, 1], id="empty_filters_noop"),
    pytest.param([_alpha(1)], {CF: dict([ALPHA_1])}, [0], id="int_float_tolerance"),
])
def test_apply_config_filters(entries, filters, kept):
    entries = [_make_annotated_entry(class_name, cd) for class_name, cd in entries]
    result = _apply_config_filters(entries, filters)
    assert [next(i for i, entry in enumerate(entries) if entry is r) for r in result] == kept


def test_absent_sentinel_end_to_end_from_cli():
    """parse_config_filters keeps __absent__ for the absence check."""
    filters = parse_config_filters(cli_filters=[f"{CF}:n_train_interactions=__absent__"])
    entries = [_make_annotated_entry(CF, {"n_train_interactions": 3000000}), _make_annotated_entry(CF, {})]
    assert _apply_config_filters(entries, filters) == [entries[1]]


def test_all_filtered_warning(capsys):
    entries = [_make_annotated_entry(*_alpha(2.0))]
    assert _apply_config_filters(entries, {CF: {"model_kwargs.alpha": ("=", 999.0)}}) == []
    assert "removed ALL results" in capsys.readouterr().err


def _cf_results():
    return [_make_eval_stats(CF, "validation", auc, {"model_kwargs": {"alpha": alpha, "factors": factors}})
            for auc, alpha, factors in ((0.70, 1.0, 32), (0.80, 2.0, 32), (0.60, 1.0, 64))]


@pytest.mark.parametrize("filters, auc, n_configs, description", [
    pytest.param({CF: dict([ALPHA_1])}, 0.70, 2, "alpha=1.0", id="positive_filter_narrows_cf_configs"),
    pytest.param({CF: {"model_kwargs.alpha": ("!=", 2.0)}}, 0.70, 2, "alpha=1.0",
                 id="negative_filter_excludes_cf_configs"),
    pytest.param(None, 0.80, 3, "alpha=2.0", id="no_filters_is_noop-none"),
    pytest.param({}, 0.80, 3, "alpha=2.0", id="no_filters_is_noop-empty"),
])
def test_find_best_results_with_filters(filters, auc, n_configs, description):
    rows = find_best_results(_cf_results(), metric="user_wise_auc", config_filters=filters)
    assert [(r["val_metrics"]["user_wise_auc"], r["n_configs"]) for r in rows] == [(auc, n_configs)]
    assert description in rows[0]["config_description"]


def test_filter_does_not_affect_other_classes():
    results = [_make_eval_stats("RandomClassifier", "validation", 0.50), _cf_results()[1]]
    rows = find_best_results(results, metric="user_wise_auc", config_filters={CF: {"model_kwargs.alpha": ("=", 999.0)}})
    assert [r["model_type_key"] for r in rows] == ["Random"]


def _cf_ablation(*runs):
    """CF runs of (AUC, data_details.n_train_users or None) with the same hyperparameters."""
    results = []
    for auc, n_train_users in runs:
        results.append(_make_eval_stats(CF, "validation", auc, {"model_kwargs": {"alpha": 1.0, "factors": 32}}))
        if n_train_users is not None:
            results[-1]["data_details"]["n_train_users"] = n_train_users
    return results


ABLATION = ((0.65, 3000), (0.75, 30000), (0.85, 300000))


@pytest.mark.parametrize("filters, auc, n_configs, description", [
    # different n_train_users are distinct configs, not collapsed by the dedup; the largest train set wins
    pytest.param(None, 0.85, 3, "train=300000", id="different_n_train_users_are_not_deduped"),
    pytest.param({CF: {"n_train_users": ("=", 3000)}}, 0.65, 1, "train=3000", id="config_filter_selects_specific_n"),
])
def test_cf_ablation_n_train_users(filters, auc, n_configs, description):
    rows = find_best_results(_cf_ablation(*ABLATION), metric="user_wise_auc", config_filters=filters)
    assert [(r["val_metrics"]["user_wise_auc"], r["n_configs"]) for r in rows] == [(auc, n_configs)]
    assert description in rows[0]["config_description"]


def test_cf_run_without_n_train_users_coexists():
    """A full-train CF run (no n_train_users) next to an ablation run keeps its plain description."""
    rows = find_best_results(_cf_ablation((0.85, None), (0.65, 3000)), metric="user_wise_auc")
    assert [(r["val_metrics"]["user_wise_auc"], r["n_configs"]) for r in rows] == [(0.85, 2)]
    assert "train=" not in rows[0]["config_description"]


V, T = "validation", "test"
FALLBACK = (suptab(V, 0.75, "train_50x_profile-only.pkl"),
            suptab(V, 0.74, "train_5x_profile-only.pkl", prefix="2026-01-02"), suptab(T, 0.65, "train_5x.pkl"))


@pytest.mark.parametrize("results, val_auc, test_auc, present, absent", [
    pytest.param((suptab(V, 0.70, "train_5x.pkl"), suptab(T, 0.65, "train_5x.pkl")), 0.70, 0.65, (), (),
                 id="exact_match"),
    # different (unclustered) vocabularies and the _profile-only suffix still match across splits
    pytest.param((suptab(V, 0.70, "train_5x_profile-only.pkl", vocab=9393),
                  suptab(T, 0.65, "train_5x.pkl", vocab=7159)), 0.70, 0.65, (), (),
                 id="cross_split_vocab_normalization"),
    pytest.param((suptab(V, 0.70, "train_5x_profile-only.pkl"), suptab(T, 0.65, "train_5x.pkl")), 0.70, 0.65, (), (),
                 id="profile_only_suffix_stripped"),
    pytest.param((suptab(V, 0.70, "train_5x.pkl"),), 0.70, None, (), (), id="no_test_configs"),
    # the best validation config (50x) has no test match: the next best (5x) is used
    pytest.param(FALLBACK, 0.74, 0.65, (), (), id="fallback_to_next_best"),
    pytest.param(FALLBACK, 0.74, 0.65, ("no matching test config", "falling back to next-best"), (),
                 id="fallback_warning_printed"),
    pytest.param((suptab(V, 0.75, "train_50x_profile-only.pkl"), suptab(T, 0.65, "train_99x.pkl")), 0.75, None,
                 ("no fallback found",), (), id="no_fallback_available"),
    pytest.param((suptab(V, 0.75, "train_5x_profile-only.pkl"), suptab(T, 0.65, "train_5x.pkl")), 0.75, 0.65, (),
                 ("falling back", "no fallback"), id="no_fallback_when_best_matches"),
    pytest.param((suptab(V, 0.80, "train_50x_profile-only.pkl"),
                  suptab(V, 0.79, "train_40x_profile-only.pkl", prefix="2026-01-02"),
                  suptab(V, 0.70, "train_5x_profile-only.pkl", prefix="2026-01-03"), suptab(T, 0.65, "train_5x.pkl")),
                 0.70, 0.65, (), (), id="fallback_skips_multiple_unmatched"),
    pytest.param((suptab(V, 0.80, "train_50x_profile-only.pkl", vocab=9393),
                  suptab(V, 0.78, "train_5x_profile-only.pkl", vocab=9393, prefix="2026-01-02"),
                  suptab(T, 0.65, "train_5x.pkl", vocab=7159)), 0.78, 0.65, (), (),
                 id="fallback_with_different_vocabs"),
])
def test_val_to_test_matching(capsys, results, val_auc, test_auc, present, absent):
    row = best_row(copy.deepcopy(list(results)))
    assert (row["val_metrics"]["user_wise_auc"], row["selected_on"]) == (val_auc, "validation")
    if test_auc is None:
        assert row["test_metrics"] == {}
    else:
        assert row["test_metrics"]["user_wise_auc"] == test_auc
    err = capsys.readouterr().err
    assert [s for s in present if s not in err] == [] and [s for s in absent if s in err] == []


def test_non_suptab_models_unaffected():
    """The fallback applies only when test configs exist."""
    rows = find_best_results([_make_eval_stats(CF, V, 0.85, {"model_kwargs": {"alpha": 1.0, "factors": 50}})],
                             metric="user_wise_auc")
    assert [(r["val_metrics"]["user_wise_auc"], r["test_metrics"]) for r in rows] == [(0.85, {})]


def test_fallback_preserves_test_only_models():
    """Models with only test results are still reported (selected on test)."""
    rows = find_best_results(copy.deepcopy(list(FALLBACK)) + [_make_eval_stats("RandomClassifier", T, 0.50)],
                             metric="user_wise_auc")
    assert [r["selected_on"] for r in rows if r["model_type_key"] == "Random"] == ["test"]


@pytest.mark.parametrize("cd, deprecated", [
    pytest.param({"class_name": SUPTAB, "model_type": "logistic_regression"}, True, id="v1_is_deprecated"),
    pytest.param({"class_name": SUPTAB, "scoring_function": "diagonal"}, False, id="v2_not_deprecated"),
    pytest.param({"class_name": CF}, False, id="other_class_not_deprecated"),
])
def test_is_deprecated_suptab_v1(cd, deprecated):
    assert _is_deprecated_suptab_v1(cd) is deprecated


def test_v1_skipped_in_find_best():
    results = [_make_eval_stats("RandomClassifier", V, 0.50),
               _make_eval_stats(SUPTAB, T, 0.62, extra_cd={"model_type": "logistic_regression"})]
    model_keys = {r["model_type_key"] for r in find_best_results(results, metric="user_wise_auc")}
    assert "Random" in model_keys and "Supervised Tabular (logistic_regression)" not in model_keys


class TestCheckDataConsistency:
    def test_single_group_passes_through(self):
        results = [_make_eval_stats("RandomClassifier", split, 0.70, db_hash="abc123") for split in (V, T)]
        kept, _ = check_data_consistency(results)
        assert len(kept) == 2

    def test_keeps_most_recent_group(self):
        # the new group has the more recent oldest timestamp
        results = [_make_eval_stats("RandomClassifier", V, 0.70, prefix=prefix, db_hash=db_hash)
                   for prefix, db_hash in (("2025-01-01", "old_hash"), ("2025-01-02", "old_hash"),
                                           ("2026-03-01", "new_hash"))]
        kept, _ = check_data_consistency(results)
        assert [r["data_details"]["db_hash"] for r in kept] == ["new_hash"]

    def test_include_stale_keeps_all(self):
        results = [_make_eval_stats("RandomClassifier", V, 0.70, prefix="2025-01-01", db_hash="old_hash"),
                   _make_eval_stats("RandomClassifier", V, 0.70, prefix="2026-03-01", db_hash="new_hash")]
        kept, _ = check_data_consistency(results, include_stale=True)
        assert len(kept) == 2

    def test_stale_warning_shows_model_types(self, capsys):
        check_data_consistency([
            _make_eval_stats("UserItemInteractionLLMClassifier", T, 0.70, prefix="2025-01-01", db_hash="old_hash"),
            _make_eval_stats("RandomClassifier", T, 0.70, prefix="2026-03-01", db_hash="new_hash")])
        err = capsys.readouterr().err
        assert "model types" in err.lower() or "LLM" in err

    def test_no_hash_results_always_kept(self):
        no_hash = _make_eval_stats("RandomClassifier", V, 0.50)
        no_hash["data_details"] = {}
        kept, _ = check_data_consistency([_make_eval_stats("RandomClassifier", V, 0.70, db_hash="abc123"), no_hash])
        assert len(kept) == 2


@pytest.mark.parametrize("result, expected", [
    pytest.param({"data_details": {"db_hash": "abc", "user_ids_hash": "def", "n_eval_samples": 100}},
                 ("abc", "def", 100), id="full_data"),
    pytest.param({}, ("unknown", "unknown", "unknown"), id="missing_data_details"),
    pytest.param({"data_details": {"db_hash": "abc"}}, ("abc", "unknown", "unknown"), id="partial_data"),
])
def test_get_data_fingerprint(result, expected):
    assert get_data_fingerprint(result) == expected


@pytest.mark.parametrize("cd", [
    pytest.param({"class_name": "RandomClassifier"}, id="random_classifier"),
    pytest.param({"class_name": "UserItemInteractionLLMClassifier", "model_name": "azure/gpt-5"}, id="llm_classifier"),
])
def test_get_config_fingerprint_is_empty(cd):
    assert get_config_fingerprint(cd) == ()


@pytest.mark.parametrize("cd, parts", [
    pytest.param({"class_name": CF, "model_kwargs": {"alpha": 1.0, "factors": 50, "regularization": 0.1,
                                                     "iterations": 15}}, [("alpha", 1.0), ("factors", 50)],
                 id="cf_classifier"),
    pytest.param({"class_name": "TabularClassifier", "vocabulary_size": 100, "top_k": 5, "distance_metric": "cosine"},
                 [("vocabulary_size", 100), ("distance_metric", "cosine")], id="tabular_classifier"),
    # the basename of the training pairs, not the full path
    pytest.param({"class_name": SUPTAB, "scoring_function": "diagonal", "vocabulary_size": 100,
                  "train_pairs": "/long/path/to/train_5x.pkl", "hidden_layer_sizes": [64]},
                 [("train_pairs", "train_5x.pkl")], id="supervised_tabular_uses_basename"),
])
def test_get_config_fingerprint(cd, parts):
    fp = get_config_fingerprint(cd)
    assert isinstance(fp, tuple) and [part for part in parts if part not in fp] == []


def test_different_paths_same_basename_same_fp():
    cd = {"class_name": SUPTAB, "scoring_function": "diagonal"}
    assert (get_config_fingerprint({**cd, "train_pairs": "/path/a/train.pkl"})
            == get_config_fingerprint({**cd, "train_pairs": "/path/b/train.pkl"}))


def _st(train="train.pkl", vocab=100, scoring="diagonal"):
    return {"scoring_function": scoring, "vocabulary_size": vocab, "train_pairs": f"/fake/{train}"}


@pytest.mark.parametrize("cd1, cd2, unclustered, same", [
    pytest.param(_st("train_5x_profile-only.pkl"), _st("train_5x.pkl"), set(), True, id="profile_only_stripped"),
    # val_test_pairs_ is read as val_pairs_ for matching, also with the _profile-only suffix
    pytest.param(_st("val_pairs_5x.pkl"), _st("val_test_pairs_5x.pkl"), set(), True, id="val_test_pairs_normalized"),
    pytest.param(_st("val_pairs_5x_profile-only.pkl"), _st("val_test_pairs_5x.pkl"), set(), True,
                 id="profile_only_and_val_test_pairs_both_normalized"),
    pytest.param(_st(vocab=9393), _st(vocab=7159), {9393, 7159}, True, id="unclustered_vocab_normalized"),
    pytest.param(_st(vocab=100), _st(vocab=200), set(), False, id="clustered_vocab_not_normalized"),
    pytest.param(_st(), _st(scoring="bilinear"), set(), False, id="different_scoring_not_matched"),
])
def test_supervised_tabular_cross_split_fp(cd1, cd2, unclustered, same):
    fp1, fp2 = (_supervised_tabular_cross_split_fp(cd, unclustered) for cd in (cd1, cd2))
    assert (fp1 == fp2) is same


def _pairs(n=3):
    """A validation config and its test configs on val_pairs and on val_test_pairs."""
    return [suptab(V, 0.70, "val_pairs_5x_profile-only.pkl"), suptab(T, 0.60, "val_pairs_5x.pkl", prefix="2026-01-02"),
            suptab(T, 0.65, "val_test_pairs_5x.pkl", prefix="2026-01-03")][:n]


def _pairs_index(n=3):
    model_groups = _dedup_and_group(_annotate_results(_pairs(n), "user_wise_auc"))
    return model_groups, _build_cross_split_test_index(model_groups)


@pytest.mark.parametrize("n, auc, variant", [
    pytest.param(3, 0.65, True, id="prefers_val_test_pairs"),
    pytest.param(2, 0.60, False, id="falls_back_to_val_pairs_when_no_val_test"),
])
def test_find_test_match_prefers_val_test_pairs(n, auc, variant):
    model_groups, index = _pairs_index(n)
    configs = model_groups[SUPTAB_KEY]
    (val_fp, val_entry), = configs["validation"].items()
    match, had_variant = _find_test_match(val_fp, val_entry, configs["test"], index, SUPTAB_KEY)
    assert (match["result"]["eval_metrics"]["user_wise_auc"], had_variant) == (auc, variant)


@pytest.mark.parametrize("n, auc, noted", [
    pytest.param(3, 0.65, True, id="variant_note_in_find_best_results"),
    pytest.param(2, 0.60, False, id="no_variant_note_when_single_variant"),
])
def test_val_test_pairs_note(capsys, n, auc, noted):
    assert best_row(_pairs(n))["test_metrics"]["user_wise_auc"] == auc
    assert ("val+test profiles" in capsys.readouterr().err) is noted


def test_multi_variant_fps_tracked():
    _, _, multi_variant_fps = _pairs_index()[1][SUPTAB_KEY]
    assert len(multi_variant_fps) > 0


class TestBinnedMean:
    def test_single_bin(self):
        """With 1 bin requested, result equals the simple mean."""
        values = np.array([0.8, 0.6, 0.7, 0.5])
        assert _binned_mean(values, np.array([1, 2, 3, 4]), n_bins=1) == pytest.approx(np.mean(values))

    def test_two_bins(self):
        # bins (1, 2) and (10, 20): (0.85 + 0.25) / 2
        result = _binned_mean(np.array([0.9, 0.8, 0.3, 0.2]), np.array([1, 2, 10, 20]), n_bins=2)
        assert result == pytest.approx(0.55)

    def test_uniform_strata_single_bin(self):
        """Identical strata leave pd.qcut(duplicates='drop') no bins, so the result is NaN (strata are always
        diverse in practice)."""
        assert np.isnan(_binned_mean(np.array([0.8, 0.6, 0.7, 0.5]), np.array([10, 10, 10, 10]), n_bins=2))


@pytest.mark.parametrize("rows", [
    # user B (k=200) is at or above MAX_PROFILE_INTERACTIONS and is left out; its inverse AUC 0.0 would count
    pytest.param([("A", 1, 0.9, 10), ("A", 0, 0.1, 10), ("B", 1, 0.1, 200), ("B", 0, 0.9, 200)],
                 id="excludes_users_above_threshold"),
    pytest.param([("A", 1, 0.9, 10), ("A", 0, 0.1, 10), ("B", 1, 0.9, 50), ("B", 0, 0.1, 50)],
                 id="all_users_below_threshold"),
])
def test_compute_stratified_auc(tmp_path, rows):
    csv = tmp_path / "predictions.csv"
    csv.write_text("\n".join(["user_id,label,score,num_profile_interactions", *(",".join(map(str, r)) for r in rows)]))
    assert compute_stratified_auc(str(csv), n_bins=1) == pytest.approx(1.0)


@pytest.mark.parametrize("results, expected", [
    pytest.param([("RandomClassifier", V, 0.50), (CF, V, 0.70, {"model_kwargs": {"alpha": 1.0, "factors": 50}})],
                 {"Random": {V: [0.50]}, "Collaborative Filtering": {V: [0.70]}}, id="groups_by_model_type"),
    # the latest run (prefix 2026-02-01) of a config is kept
    pytest.param([("RandomClassifier", V, 0.50, None, "2026-01-01"), ("RandomClassifier", V, 0.55, None, "2026-02-01")],
                 {"Random": {V: [0.55]}}, id="dedup_keeps_latest"),
    pytest.param([("RandomClassifier", V, 0.50), ("RandomClassifier", T, 0.48)], {"Random": {V: [0.50], T: [0.48]}},
                 id="separate_splits"),
])
def test_dedup_and_group(results, expected):
    groups = _dedup_and_group(_annotate_results([_make_eval_stats(*r) for r in results], "user_wise_auc"))
    assert {mtk: {split: [e["metric_value"] for e in configs.values()] for split, configs in splits.items() if configs}
            for mtk, splits in groups.items()} == expected


@pytest.mark.parametrize("values, best", [
    pytest.param([0.70, 0.80], 0.80, id="picks_highest"),
    pytest.param([None, 0.60], Unselectable, id="refuses_to_rank_without_the_metric"),
    pytest.param([None], None, id="the_only_config_needs_no_metric"),
])
def test_best_from_split(values, best):
    configs = {(f"fp{i}",): {"metric_value": v, "config_description": "-", "result": {}} for i, v in enumerate(values)}
    if best is Unselectable:
        with pytest.raises(Unselectable, match="1 of the 2 val configurations of Test have no user_wise_auc"):
            _best_from_split(configs, "user_wise_auc", "Test", "val", False)
        return
    _, entry = _best_from_split(configs, "user_wise_auc", "Test", "val", False)
    assert entry in configs.values() and entry["metric_value"] == best


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
@pytest.mark.parametrize("damage", ["file", "folder", "json"])
def test_results_it_cannot_read_stop_the_selection(tmp_path, damage):
    """A results file or folder that cannot be read, or holds no JSON object, is an error: left out, it would look
    like an experiment that was not run, and the next best configuration would be selected in its place."""
    for name in ("a", "b"):
        (tmp_path / "validation" / name).mkdir(parents=True)
        (tmp_path / "validation" / name / "x_eval_stats.json").write_text(json.dumps(_make_eval_stats(CF, V, 0.5)))
    stats = tmp_path / "validation" / "a" / "x_eval_stats.json"
    if damage == "json":
        stats.write_text("[]")
    else:
        (stats if damage == "file" else stats.parent).chmod(0)
    try:
        with pytest.raises(Unselectable, match="cannot read 1 results"):
            discover_results(tmp_path)
    finally:
        stats.parent.chmod(0o700)
        stats.chmod(0o600)
    stats.unlink()
    assert len(discover_results(tmp_path)) == 1


def test_test_scores_never_choose_among_configurations():
    """One test-only configuration is shown (selected on test); of several, none is chosen by its test score."""
    one = [_make_eval_stats(CF, T, 0.5, {"model_kwargs": {"factors": 2}})]
    assert [row["selected_on"] for row in find_best_results(copy.deepcopy(one), "user_wise_auc")] == ["test"]
    two = one + [_make_eval_stats(CF, T, 0.6, {"model_kwargs": {"factors": 3}}, prefix="2026-01-02")]
    with pytest.raises(Unselectable, match="2 test configurations and no validation results"):
        find_best_results(two, "user_wise_auc")


def test_a_model_with_one_configuration_is_selected_without_the_metric():
    """A model's only configuration needs no ranking: without the selection metric (no predictions CSV for NDCG) it is
    still selected, not left out as if it had not been run."""
    for split in (V, T):
        rows = find_best_results([_make_eval_stats(CF, split, 0.5)], "user_wise_ndcg_at_10")
        assert [row["selected_on"] for row in rows] == ["validation" if split == V else "test"]


class TestCollectMetrics:
    def test_extracts_from_eval_metrics(self):
        m = collect_metrics({"eval_metrics": {"user_wise_auc": 0.75, "user_wise_precision_at_10": 0.45},
                             "_predictions_path": None})
        assert (m["user_wise_auc"], m["user_wise_precision_at_10"]) == (0.75, 0.45)
        # without predictions or an eval-stats path, the CSV-derived and sidecar metrics are None
        assert m["stratified_auc"] is None and m["user_wise_mrr"] is None and m["user_wise_ndcg_at_10"] is None

    def test_missing_metrics(self):
        assert collect_metrics({"eval_metrics": {}, "_predictions_path": None})["user_wise_auc"] is None


@pytest.mark.parametrize("fmt, rows, kwargs, present, absent, before", [
    pytest.param(format_markdown, [_make_output_row("Random", val_auc=0.50)], {}, ["Random", "0.5000", "|"], [], None,
                 id="basic_table"),
    pytest.param(format_markdown, [_make_output_row("Model A", val_auc=0.60), _make_output_row("Model B", val_auc=0.8)],
                 {}, [], [], ("Model B", "Model A"), id="sort_by_val"),
    pytest.param(format_markdown, [_make_output_row("Random", config_desc="my_config")], {"show_config": True},
                 ["Config", "my_config"], [], None, id="show_config_column"),
    pytest.param(format_markdown, [_make_output_row("LLM (gpt-5)", val_auc=None, test_auc=0.72, selected_on="test")],
                 {}, ["LLM (gpt-5) *", "selected on test"], [], None, id="test_selected_footnote"),
    pytest.param(format_markdown, [_make_output_row("Random", val_auc=0.50)], {}, [], ["selected on test"], None,
                 id="no_footnote_when_all_val_selected"),
    pytest.param(format_markdown, [_make_output_row("Random", val_auc=0.50)], {}, ["---"], [], None,
                 id="separator_row"),
    pytest.param(format_csv, [_make_output_row("Random", val_auc=0.50)], {}, ["Random", "0.5"], [], None,
                 id="basic_csv"),
    pytest.param(format_csv, [_make_output_row("Random", val_auc=0.50)], {}, [], [], ("Model,", "\nRandom,"),
                 id="csv_has_header"),
    pytest.param(format_csv, [_make_output_row("Model A", val_auc=0.80, test_auc=0.60),
                              _make_output_row("Model B", val_auc=0.60, test_auc=0.80)], {"sort_by": "test"},
                 [], [], ("Model B", "Model A"), id="sort_by_test"),
])
def test_format_table(fmt, rows, kwargs, present, absent, before):
    out = fmt(rows, "user_wise_auc", **{"show_config": False, "sort_by": "val", **kwargs})
    assert [s for s in present if s not in out] == [] and [s for s in absent if s in out] == []
    if before:
        assert -1 < out.find(before[0]) < out.find(before[1])


@pytest.mark.parametrize("base, metric, expected", [
    pytest.param("all-selected-models", "user_wise_auc", "all-selected-models_sel-auc", id="appends_when_no_suffix"),
    pytest.param("all-selected-models-cf-alpha1", "user_wise_mrr", "all-selected-models-cf-alpha1_sel-mrr",
                 id="appends_when_no_suffix-variant"),
    pytest.param("all-selected-models_sel-mrr", "user_wise_mrr", "all-selected-models_sel-mrr",
                 id="idempotent_for_matching_slug"),
    pytest.param("", "user_wise_auc", "all-selected-models_sel-auc", id="empty_base_uses_default"),
])
def test_selected_models_dirname(base, metric, expected):
    assert selected_models_dirname(base, metric) == expected


@pytest.mark.parametrize("base, match", [
    pytest.param("all-selected-models_sel-mrr", r"_sel-mrr.*user_wise_auc",
                 id="raises_on_slug_mismatch_with_known_metric"),
    pytest.param("all-selected-models_sel-foo-bar", r"_sel-foo-bar",
                 id="raises_on_slug_mismatch_with_unknown_existing"),
])
def test_selected_models_dirname_refuses_another_metric(base, match):
    with pytest.raises(ValueError, match=match):
        selected_models_dirname(base, "user_wise_auc")


def test_results_of_the_tag_read_their_training_pairs_key():
    """Result files written before the unified code name the pairs train_eval_points_path; they match the new
    ones (train_pairs) by basename."""
    old = {"class_name": "SupervisedTabularClassifier", "scoring_function": "interaction_mlp",
           "train_eval_points_path": "/old/val_pairs_random_5x_profile-only.pkl"}
    new = {"class_name": "SupervisedTabularClassifier", "scoring_function": "interaction_mlp",
           "train_pairs": "/new/val_pairs_random_5x_profile-only.pkl"}
    assert get_config_fingerprint(old) == get_config_fingerprint(new)
    assert _supervised_tabular_cross_split_fp(old, set()) == _supervised_tabular_cross_split_fp(new, set())


def test_a_selection_lists_its_links(tmp_path):
    """SUMMARY.md names each selected run folder by its link, a stale-DB one with its suffix, so that a reader finds
    every run it lists (`selected_eval_stats`, which leaves the stale ones out)."""
    row = _make_output_row("Collaborative Filtering")
    for split, key in ((V, "val_result"), (T, "test_result")):
        (tmp_path / split / "cf").mkdir(parents=True)
        result = _make_eval_stats(CF, split, 0.5)
        result["_file_path"] = str(tmp_path / split / "cf" / "x_eval_stats.json")
        Path(result["_file_path"]).write_text(json.dumps(result))
        row[key] = result
    row.update(val_stale_db_hash=None, test_stale_db_hash="old")
    update_symlinks([row], tmp_path, symlinks_dir="sel")
    assert [path.parent.name for path in selected_eval_stats(tmp_path / V / "sel")] == ["cf"]
    assert selected_eval_stats(tmp_path / T / "sel") == [] and (tmp_path / T / "sel" / "cf_STALE-DB-old").is_dir()
