"""Tests for scripts/results/summarize_best_results.py."""
from __future__ import annotations

import json

import pytest

from summarize_best_results import (
    _apply_config_filters,
    _coerce_cli_value,
    _is_deprecated_suptab_v1,
    _parse_json_filter_value,
    _resolve_dotted_field,
    _values_match,
    check_data_consistency,
    detect_eval_split,
    find_best_results,
    get_model_type_key,
    parse_config_filters,
)


# ---------------------------------------------------------------------------
# _resolve_dotted_field
# ---------------------------------------------------------------------------

class TestResolveDottedField:
    def test_top_level(self):
        assert _resolve_dotted_field({"alpha": 1.0}, "alpha") == (True, 1.0)

    def test_nested(self):
        d = {"model_kwargs": {"alpha": 1.0, "factors": 64}}
        assert _resolve_dotted_field(d, "model_kwargs.alpha") == (True, 1.0)

    def test_deeply_nested(self):
        d = {"a": {"b": {"c": 42}}}
        assert _resolve_dotted_field(d, "a.b.c") == (True, 42)

    def test_missing_key(self):
        assert _resolve_dotted_field({"a": 1}, "b") == (False, None)

    def test_missing_nested_key(self):
        assert _resolve_dotted_field({"a": {"b": 1}}, "a.c") == (False, None)

    def test_none_value(self):
        assert _resolve_dotted_field({"a": None}, "a") == (True, None)

    def test_non_dict_intermediate(self):
        assert _resolve_dotted_field({"a": 42}, "a.b") == (False, None)

    def test_empty_dict(self):
        assert _resolve_dotted_field({}, "a") == (False, None)


# ---------------------------------------------------------------------------
# _coerce_cli_value
# ---------------------------------------------------------------------------

class TestCoerceCliValue:
    def test_float(self):
        assert _coerce_cli_value("1.0") == 1.0
        assert isinstance(_coerce_cli_value("1.0"), float)

    def test_int(self):
        assert _coerce_cli_value("64") == 64
        assert isinstance(_coerce_cli_value("64"), int)

    def test_bool_true(self):
        assert _coerce_cli_value("true") is True

    def test_bool_false(self):
        assert _coerce_cli_value("false") is False

    def test_null(self):
        assert _coerce_cli_value("null") is None

    def test_plain_string(self):
        assert _coerce_cli_value("bilinear") == "bilinear"
        assert isinstance(_coerce_cli_value("bilinear"), str)

    def test_quoted_string(self):
        assert _coerce_cli_value('"bilinear"') == "bilinear"

    def test_string_with_spaces(self):
        assert _coerce_cli_value("hello world") == "hello world"


# ---------------------------------------------------------------------------
# _values_match
# ---------------------------------------------------------------------------

class TestValuesMatch:
    def test_int_float_equivalence(self):
        assert _values_match(1, 1.0) is True
        assert _values_match(1.0, 1) is True

    def test_float_float(self):
        assert _values_match(1.5, 1.5) is True
        assert _values_match(1.5, 2.5) is False

    def test_string_match(self):
        assert _values_match("bilinear", "bilinear") is True
        assert _values_match("bilinear", "diagonal") is False

    def test_type_mismatch(self):
        assert _values_match("1", 1) is False
        assert _values_match(1, "1") is False

    def test_bool_match(self):
        assert _values_match(True, True) is True
        assert _values_match(True, False) is False

    def test_none_values(self):
        assert _values_match(None, None) is True
        assert _values_match(None, 1) is False


# ---------------------------------------------------------------------------
# _parse_json_filter_value
# ---------------------------------------------------------------------------

class TestParseJsonFilterValue:
    def test_plain_value(self):
        assert _parse_json_filter_value(1.0) == ("=", 1.0)

    def test_plain_string(self):
        assert _parse_json_filter_value("bilinear") == ("=", "bilinear")

    def test_not_equal_dict(self):
        assert _parse_json_filter_value({"!=": 1.0}) == ("!=", 1.0)

    def test_equal_dict(self):
        assert _parse_json_filter_value({"=": "bilinear"}) == ("=", "bilinear")

    def test_non_operator_dict_treated_as_plain(self):
        """A dict without a recognized operator is treated as a plain value."""
        val = {"some_key": "some_val"}
        assert _parse_json_filter_value(val) == ("=", val)

    def test_multi_key_dict_treated_as_plain(self):
        val = {"!=": 1, "extra": 2}
        assert _parse_json_filter_value(val) == ("=", val)


# ---------------------------------------------------------------------------
# parse_config_filters
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# _apply_config_filters
# ---------------------------------------------------------------------------

def _make_annotated_entry(class_name, extra_cd=None, split="validation", metric_value=0.8):
    """Helper to create a minimal annotated entry dict."""
    cd = {"class_name": class_name}
    if extra_cd:
        cd.update(extra_cd)
    return {
        "result": {
            "classifier_details": cd,
            "eval_metrics": {"user_wise_auc": metric_value},
            "results_file_prefix": "2026-01-01",
            "_file_mtime": 0,
            "_file_path": "/fake/path",
            "_predictions_path": None,
        },
        "eval_split": split,
        "model_type_key": f"Mock ({class_name})",
        "config_fingerprint": (class_name,),
        "config_description": "-",
        "metric_value": metric_value,
        "timestamp": "2026-01-01",
        "file_mtime": 0,
    }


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


# ---------------------------------------------------------------------------
# Integration: find_best_results with config_filters
# ---------------------------------------------------------------------------

def _make_eval_stats(class_name, split, auc, extra_cd=None, prefix="2026-01-01"):
    """Build a minimal eval_stats dict for find_best_results."""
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


# ---------------------------------------------------------------------------
# Val→test matching and fallback logic
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# detect_eval_split
# ---------------------------------------------------------------------------

class TestDetectEvalSplit:
    def test_explicit_field(self):
        assert detect_eval_split({"eval_split": "validation"}) == "validation"
        assert detect_eval_split({"eval_split": "test"}) == "test"

    def test_results_file_prefix(self):
        r = {"results_file_prefix": "2026-01-01_cf_validation_eval_stats"}
        assert detect_eval_split(r) == "validation"
        r = {"results_file_prefix": "2026-01-01_cf_test_eval_stats"}
        assert detect_eval_split(r) == "test"

    def test_file_path_fallback(self):
        r = {"_file_path": "/results/dataset/validation/run/eval_stats.json"}
        assert detect_eval_split(r) == "validation"
        r = {"_file_path": "/results/dataset/test/run/eval_stats.json"}
        assert detect_eval_split(r) == "test"

    def test_unknown_fallback(self):
        assert detect_eval_split({}) == "unknown"
        assert detect_eval_split({"_file_path": "/other/path"}) == "unknown"

    def test_explicit_overrides_prefix(self):
        r = {"eval_split": "test",
             "results_file_prefix": "2026-01-01_cf_validation"}
        assert detect_eval_split(r) == "test"


# ---------------------------------------------------------------------------
# get_model_type_key
# ---------------------------------------------------------------------------

class TestGetModelTypeKey:
    def test_llm_with_slash(self):
        cd = {"class_name": "UserItemInteractionLLMClassifier",
              "model_name": "azure/gpt-5"}
        assert get_model_type_key(cd) == "LLM (gpt-5)"

    def test_llm_without_slash(self):
        cd = {"class_name": "UserItemInteractionLLMClassifier",
              "model_name": "gpt-5-nano"}
        assert get_model_type_key(cd) == "LLM (gpt-5-nano)"

    def test_popularity(self):
        cd = {"class_name": "PopularityClassifier",
              "popularity_type": "count", "oracle": False}
        assert get_model_type_key(cd) == "Popularity (count)"

    def test_popularity_oracle(self):
        cd = {"class_name": "PopularityClassifier",
              "popularity_type": "count", "oracle": True}
        assert get_model_type_key(cd) == "Popularity (count, oracle)"

    def test_supervised_tabular_v2(self):
        cd = {"class_name": "SupervisedTabularClassifier",
              "scoring_function": "diagonal"}
        assert get_model_type_key(cd) == "Supervised Tabular (diagonal)"

    def test_supervised_tabular_v1(self):
        cd = {"class_name": "SupervisedTabularClassifier",
              "model_type": "logistic_regression"}
        assert get_model_type_key(cd) == "Supervised Tabular (logistic_regression)"

    def test_simple_names(self):
        assert get_model_type_key({"class_name": "RandomClassifier"}) == "Random"
        assert get_model_type_key({"class_name": "CollaborativeFilteringClassifier"}) == "Collaborative Filtering"
        assert get_model_type_key({"class_name": "TabularClassifier"}) == "Tabular"


# ---------------------------------------------------------------------------
# _is_deprecated_suptab_v1
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# check_data_consistency
# ---------------------------------------------------------------------------

def _make_result_with_db(split, db_hash, auc=0.70, class_name="RandomClassifier",
                         prefix="2026-03-01", n_samples=100):
    """Build a minimal result dict with a specific db_hash."""
    return {
        "classifier_details": {"class_name": class_name},
        "eval_metrics": {"user_wise_auc": auc},
        "eval_split": split,
        "results_file_prefix": prefix,
        "_file_path": f"/fake/{split}/{prefix}/eval_stats.json",
        "_file_mtime": 0,
        "_predictions_path": None,
        "data_details": {
            "db_hash": db_hash,
            "user_ids_hash": "users123",
            "n_eval_samples": n_samples,
        },
    }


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
