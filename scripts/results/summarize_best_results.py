#!/usr/bin/env python
"""Select the best configuration of each model type on validation and report its validation and test metrics.

Scans --results-dir for *eval_stats.json, keeps per split the results of one evaluation data set (db_hash, users,
eval points), groups them by model type, picks the best configuration on validation, matches it on test and prints a
markdown (or CSV) table; --update-symlinks links the selected run folders and writes SUMMARY.md.

    python scripts/results/summarize_best_results.py --results-dir results/goodreads_mystery-thriller-crime_gpt-5/
    python scripts/results/summarize_best_results.py --results-dir results/amazon_Toys_Games_gpt-5/ --show-config
"""

import argparse
import csv
import io
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from llms_for_md.utils import user_wise_metrics
from llms_for_md.utils.user_wise_metrics import (
    SUPPORTED_METRICS,
    SeveralRuns,
    find_predictions_csv,
    load_aggregate_metric,
    run_eval_stats,
    selected_models_dirname,
)

# ── Config fingerprint fields ────────────────────────────────────────────────
# Per-classifier hyperparameters for matching configs across val/test splits.

CF_MODEL_KWARGS_KEYS = {"factors", "regularization", "alpha", "iterations"}

SUPERVISED_TABULAR_FINGERPRINT_FIELDS = [
    "scoring_function", "bilinear_rank", "regularization_C", "vocabulary_size", "hidden_layer_sizes",
    "learning_rate_init", "alpha", "max_iter", "train_pairs", "feature_encoding", "use_idf_weighting",
    "normalize_features", "standardize_features",
]

TABULAR_FINGERPRINT_FIELDS = ["vocabulary_size", "top_k", "distance_metric"]
# Train caps of CF ablation runs: data_details keys, mirrored onto classifier_details (_annotate_results)
CAP_KEYS = ("n_train_users", "n_train_interactions")
# classifier_details key of the MLP's training pairs: train_pairs, or train_eval_points_path in results written
# before the unified code (tag paper-reproduction)
TRAIN_PAIRS_KEYS = ("train_pairs", "train_eval_points_path")


def _train_pairs_name(cd):
    """Basename of the MLP's training-pairs file (either key of TRAIN_PAIRS_KEYS), or None."""
    path = next((cd[key] for key in TRAIN_PAIRS_KEYS if cd.get(key)), None)
    return Path(path).name if path else None


# Columns shown in the output table: (eval_stats key, display label)
METRIC_COLUMNS = [
    ("user_wise_auc", "AUC"),
    ("user_wise_precision_at_10", "P@10"),
    ("user_wise_mrr", "MRR"),
    ("user_wise_ndcg_at_10", "NDCG@10"),
    ("stratified_auc", "Strat. AUC (k<80)"),
]

# Metrics not in eval_stats.json, computed after deduplication (_fill_csv_metric_values, with a progress bar): MRR and
# NDCG@10 through the `<prefix>_user_wise_extras.json` sidecar (computed from the predictions CSV on its first read),
# the stratified AUC from the predictions CSV (display only: --metric takes SUPPORTED_METRICS).
DEFERRED_METRICS = {"user_wise_mrr", "user_wise_ndcg_at_10", "stratified_auc"}

# Maximum num_profile_interactions (exclusive) for stratified AUC.
MAX_PROFILE_INTERACTIONS = 80


# ── Discovery ────────────────────────────────────────────────────────────────

class Unselectable(ValueError):
    """Results that a selection cannot rank: unreadable, or competing configurations without validation scores."""


def discover_results(results_dir, verbose=False):
    """The parsed *eval_stats.json files under `results_dir` (links followed, selection folders skipped), with
    ``_file_path``, ``_file_mtime`` and ``_predictions_path``. Unselectable for a folder or file it cannot read: a
    result left out would look like an experiment that was not run."""
    results, failed = [], []
    for dirpath, dirnames, filenames in os.walk(results_dir, followlinks=True, onerror=failed.append):
        # Skip symlink directories created by --update-symlinks to avoid
        # discovering the same results via symlinked paths.
        dirnames[:] = [
            d for d in dirnames if not d.startswith("all-selected-models")]
        for fname in filenames:
            if not fname.endswith("eval_stats.json"):
                continue
            fpath = Path(dirpath) / fname
            try:
                with fpath.open() as f:
                    data = json.load(f)
                data["_file_path"] = str(fpath)
                data["_file_mtime"] = fpath.stat().st_mtime
                predictions = find_predictions_csv(fpath)
                data["_predictions_path"] = str(predictions) if predictions is not None else None
                results.append(data)
            except (ValueError, OSError, TypeError) as exc:  # TypeError: JSON that is no object
                failed.append(f"{fpath}: {exc}")
    if failed:
        raise Unselectable(f"cannot read {len(failed)} results ({failed[0]}{', ...' if len(failed) > 1 else ''}): "
                           "make them readable, or move them out of the results folder")
    return results


def drop_other_candidate_sets(all_results):
    """The results of the paper's candidate set (``data_details.candidate_set`` P or absent); others never mix in."""
    kept = [r for r in all_results if (r.get("data_details") or {}).get("candidate_set", "P") == "P"]
    if len(kept) < len(all_results):
        print(f"  NOTE: skipping {len(all_results) - len(kept)} results of other candidate sets", file=sys.stderr)
    return kept


# ── Data consistency ─────────────────────────────────────────────────────────

def get_data_fingerprint(result):
    """(db_hash, user_ids_hash, n_eval_samples) of ``data_details``: results that share it are comparable."""
    dd = result.get("data_details", {})
    return (dd.get("db_hash", "unknown"), dd.get("user_ids_hash", "unknown"), dd.get("n_eval_samples", "unknown"))


def _fingerprint_label(fp):
    return f"db={fp[0]}, users={fp[1]}, n_samples={fp[2]}"


def _has_any_hash(fp):
    """True if the fingerprint has at least one known hash value."""
    db_hash, user_hash = fp[0], fp[1]
    return db_hash != "unknown" or user_hash != "unknown"


def _oldest_timestamp(results):
    """The oldest results_file_prefix of `results`: when the data group's first run started."""
    return min(
        (r.get("results_file_prefix", "") for r in results),
        default="",
    )


def _warn_stale_groups(split, n_groups, n_primary, stale_groups,
                       include_stale):
    """Print warnings about stale data groups being dropped or included."""
    stale_model_types = set()
    for _, results in stale_groups:
        for r in results:
            cd = r.get("classifier_details")
            if cd and "class_name" in cd:
                stale_model_types.add(get_model_type_key(cd))
    action = "keeping" if not include_stale else "including all"
    print(f"  WARNING: {split} split has {n_groups} "
          f"distinct data groups; {action} "
          f"({n_primary} primary results)",
          file=sys.stderr)
    for fp, results in stale_groups:
        example = results[0].get("_file_path", "?")
        label = "included (stale)" if include_stale else "dropped"
        print(f"    {label} {len(results)} results "
              f"({_fingerprint_label(fp)}) "
              f"e.g. {example}",
              file=sys.stderr)
    if stale_model_types:
        label = "Stale" if include_stale else "Dropped"
        print(f"    {label} model types: "
              f"{', '.join(sorted(stale_model_types))}",
              file=sys.stderr)


def check_data_consistency(all_results, verbose=False, include_stale=False):
    """(the results of one data group per split, {split: its db_hash}): of several data fingerprints of a split, the
    group whose oldest run is the most recent (the latest batch), with a warning; `include_stale` keeps all groups.
    Results without hashes are always kept, with a warning."""
    # Group by (split, data_fingerprint)
    groups = defaultdict(list)
    for r in all_results:
        split = detect_eval_split(r)
        fp = get_data_fingerprint(r)
        groups[(split, fp)].append(r)

    # For each split, pick the best data group
    by_split = defaultdict(list)  # split -> list of (fp, results)
    for (split, fp), results in groups.items():
        by_split[split].append((fp, results))

    kept = []
    primary_db_hashes = {}
    for split in sorted(by_split):
        split_kept, primary_hash = _pick_data_group(
            split, by_split[split], verbose, include_stale)
        kept.extend(split_kept)
        if primary_hash is not None:
            primary_db_hashes[split] = primary_hash
    return kept, primary_db_hashes


def _pick_data_group(split, candidates, verbose, include_stale):
    """(kept results, db_hash of the primary group or None without hashed results) of one split."""
    kept = []
    with_hashes = [(fp, r) for fp, r in candidates if _has_any_hash(fp)]
    without_hashes = [(fp, r) for fp, r in candidates
                      if not _has_any_hash(fp)]

    # Always keep results where no hash can be inferred
    n_missing = sum(len(r) for _, r in without_hashes)
    if n_missing > 0:
        print(f"  WARNING: {split}: {n_missing} results have no "
              f"data hashes (older eval_stats); included but "
              f"data consistency is unverified",
              file=sys.stderr)
        for _, results in without_hashes:
            kept.extend(results)

    if not with_hashes:
        return kept, None

    # Pick the group whose oldest run is most recent
    # (results_file_prefix is ISO datetime; lexicographic = chronological)
    with_hashes.sort(key=lambda x: _oldest_timestamp(x[1]), reverse=True)
    best_fp, best_results = with_hashes[0]
    db_hash = best_fp[0]

    if verbose or len(with_hashes) > 1:
        print(f"  {split}: {len(best_results)} results "
              f"({_fingerprint_label(best_fp)})",
              file=sys.stderr)

    if len(with_hashes) > 1:
        stale_groups = with_hashes[1:]
        _warn_stale_groups(
            split, len(with_hashes), len(best_results),
            stale_groups, include_stale,
        )
        if include_stale:
            for _, results in stale_groups:
                kept.extend(results)

    kept.extend(best_results)
    return kept, db_hash


# ── Eval split detection ─────────────────────────────────────────────────────

def detect_eval_split(result):
    """Determine 'validation', 'test', or 'unknown' for a result dict."""
    # Tier 1: explicit top-level field
    if "eval_split" in result:
        return result["eval_split"]

    # Tier 2: from results_file_prefix
    prefix = result.get("results_file_prefix", "")
    if "_validation" in prefix:
        return "validation"
    if "_test" in prefix:
        return "test"

    # Tier 3: from file path
    file_path = result.get("_file_path", "").lower()
    if "validation" in file_path:
        return "validation"
    if "/test/" in file_path or "_test/" in file_path:
        return "test"

    return "unknown"


# ── Model type key (determines table rows) ───────────────────────────────────

def get_model_type_key(cd):
    """Return a human-readable model-type label used to group table rows.

    PopularityClassifier is split by (popularity_type, oracle),
    SupervisedTabularClassifier is split by model_type, and LLM classifiers
    are grouped by model name and scoring target when specified.
    """
    class_name = cd.get("class_name", "Unknown")

    if "LLM" in class_name:
        model_name = cd.get("model_name", "unknown")
        if "/" in model_name:
            model_name = model_name.split("/", 1)[1]
        scoring_target = cd.get("scoring_target")
        if scoring_target and scoring_target != "engagement":
            return f"LLM ({model_name}, {scoring_target}-prompt)"
        return f"LLM ({model_name})"

    if class_name == "PopularityClassifier":
        pop_type = cd.get("popularity_type", "unknown")
        oracle = cd.get("oracle", False)
        label = f"Popularity ({pop_type}"
        if oracle:
            label += ", oracle"
        return label + ")"

    if class_name == "SupervisedTabularClassifier":
        # v2 uses scoring_function; v1 (deprecated) used model_type
        model_type = cd.get("scoring_function") or cd.get("model_type", "unknown")
        return f"Supervised Tabular ({model_type})"

    simple_names = {
        "RandomClassifier": "Random",
        "CollaborativeFilteringClassifier": "Collaborative Filtering",
        "TabularClassifier": "Tabular",
    }
    return simple_names.get(class_name, class_name)


# ── Config fingerprint (for matching val↔test) ──────────────────────────────

def _normalize_value(val):
    """Convert mutable types to hashable equivalents."""
    if isinstance(val, list):
        return tuple(_normalize_value(v) for v in val)
    if isinstance(val, dict):
        return tuple(sorted((k, _normalize_value(v)) for k, v in val.items()))
    return val


def get_config_fingerprint(cd):
    """Return a hashable tuple that uniquely identifies this hyperparameter
    configuration, ignoring data-derived fields.
    """
    class_name = cd.get("class_name", "")

    if class_name in ("RandomClassifier", "PopularityClassifier"):
        return ()  # sub-type already captured in model_type_key

    if class_name == "CollaborativeFilteringClassifier":
        mk = cd.get("model_kwargs", {})
        parts = [(k, mk[k]) for k in sorted(CF_MODEL_KWARGS_KEYS) if k in mk]
        parts += [(k, cd[k]) for k in CAP_KEYS if cd.get(k) is not None]  # none: the uncapped pool
        return tuple(sorted(parts))

    if class_name == "TabularClassifier":
        return tuple(
            (f, _normalize_value(cd.get(f)))
            for f in sorted(TABULAR_FINGERPRINT_FIELDS)
        )

    if class_name == "SupervisedTabularClassifier":
        parts = []
        for f in sorted(SUPERVISED_TABULAR_FINGERPRINT_FIELDS):
            # basename only for portability
            val = _train_pairs_name(cd) if f == "train_pairs" else cd.get(f)
            parts.append((f, _normalize_value(val)))
        return tuple(parts)

    if "LLM" in class_name:
        return ()  # model_name already in model_type_key

    # Generic fallback: all fields except known derived ones
    derived = {
        "class_name", "n_users", "n_items", "n_books", "seed",
        "interactions_matrix_shape", "item_features_shape",
        "user_features_shape", "book_features_shape",
        "is_trained", "training_stats",
    }
    return tuple(sorted(
        (k, _normalize_value(v)) for k, v in cd.items() if k not in derived
    ))


def _supervised_tabular_cross_split_fp(cd, unclustered_vocabs):
    """Like ``get_config_fingerprint`` for SupervisedTabularClassifier, but
    normalized for cross-split (val↔test) matching.

    Three normalizations:
    - ``vocabulary_size``: unclustered configs produce different vocab sizes
      per split (different user populations → different tag counts).  Vocab
      sizes in *unclustered_vocabs* are replaced with ``"unclustered"``.
    - ``train_pairs``: validation may use ``_profile-only`` training
      pairs while test uses the full version; the suffix is stripped.
    - ``train_pairs``: test configs trained on val+test profiles
      (``val_test_pairs_``) are normalized to the val-only prefix
      (``val_pairs_``) so both test variants share the same fingerprint.
    """
    parts = []
    for f in sorted(SUPERVISED_TABULAR_FINGERPRINT_FIELDS):
        val = _train_pairs_name(cd) if f == "train_pairs" else cd.get(f)
        if f == "train_pairs" and val:
            val = val.replace("_profile-only", "")
            val = val.replace("val_test_pairs_", "val_pairs_")
        elif f == "vocabulary_size" and val in unclustered_vocabs:
            val = "unclustered"
        parts.append((f, _normalize_value(val)))
    return tuple(parts)


# ── Config description (human-readable) ──────────────────────────────────────

def _set_values(cd, names):
    """'label=value' of each (key, label) of `names` whose value in `cd` is not None."""
    return [f"{label}={cd[key]}" for key, label in names if cd.get(key) is not None]


def _describe_cf(cd):
    mk = cd.get("model_kwargs", {})
    names = (("factors", "factors"), ("regularization", "reg"), ("alpha", "alpha"))
    return [f"{label}={mk[key]}" for key, label in names if key in mk] + _set_values(
        cd, zip(CAP_KEYS, ("train", "train_inter")))


def _describe_tabular(cd):
    parts = _set_values(cd, (("vocabulary_size", "vocab"), ("top_k", "top_k")))
    if cd.get("distance_metric"):
        parts.append(f"dist={cd['distance_metric']}")
    return parts


def _describe_supervised_tabular(cd):
    scoring = cd.get("scoring_function")
    parts = [f"scoring={scoring}"] if scoring else []
    if scoring == "bilinear" and cd.get("bilinear_rank") is not None:
        parts.append(f"rank={cd['bilinear_rank']}")
    parts += _set_values(cd, (("vocabulary_size", "vocab"), ("regularization_C", "C"),
                              ("hidden_layer_sizes", "hidden")))
    encoding = cd.get("feature_encoding")
    if encoding and encoding != "binary":
        parts.append(f"enc={encoding}")
    if cd.get("use_idf_weighting"):
        parts.append("idf")
    return parts


_CONFIG_DESCRIBERS = {
    "CollaborativeFilteringClassifier": _describe_cf,
    "TabularClassifier": _describe_tabular,
    "SupervisedTabularClassifier": _describe_supervised_tabular,
}


def get_config_description(cd):
    """A short human-readable description of the config."""
    describe = _CONFIG_DESCRIBERS.get(cd.get("class_name", ""))
    return ", ".join(describe(cd) if describe else []) or "-"


# ── Stratified AUC ─────────────────────────────────────────────────────────

def _user_auc(labels, scores):
    """ROC AUC of one user (Mann-Whitney U, average ranks for ties); None when undefined (one class)."""
    auc = user_wise_metrics.user_metric("auc", np.asarray(labels), scores)
    return None if np.isnan(auc) else float(auc)


def _collect_user_aucs(df, score_col):
    """Compute per-user AUC and interaction count from a predictions DataFrame.

    Returns parallel arrays ``(aucs, interactions)`` with users that have
    undefined AUC (single-class labels) excluded.
    """
    aucs = []
    interactions = []
    for _uid, group in df.groupby("user_id"):
        labels = group["label"].to_numpy().astype(float)
        scores = group[score_col].to_numpy().astype(float)
        auc = _user_auc(labels, scores)
        if auc is not None:
            aucs.append(auc)
            interactions.append(int(group["num_profile_interactions"].iloc[0]))
    return np.array(aucs), np.array(interactions)


def _binned_mean(values, strata, n_bins):
    """Return the unweighted mean of per-bin means.

    Uses ``pd.qcut`` for equal-frequency bins with ``duplicates='drop'``
    to handle many users sharing the same interaction count.
    """
    try:
        bins = pd.qcut(strata, n_bins, duplicates="drop")
    except ValueError:
        # All strata identical — single bin
        return float(np.mean(values))
    bin_means = pd.Series(values).groupby(bins, observed=True).mean()
    return float(bin_means.mean())


def compute_stratified_auc(predictions_path, n_bins=10, verbose=False):
    """Mean over `n_bins` equal-frequency bins of ``num_profile_interactions`` of the mean per-user AUC, so that
    each stratum weighs the same (low-interaction users far outnumber the others); users with
    MAX_PROFILE_INTERACTIONS or more are left out (noisy strata). None without predictions or their columns."""
    if not predictions_path or not Path(predictions_path).exists():
        return None
    try:
        df = pd.read_csv(predictions_path)
        score_col = "score" if "score" in df.columns else "class1_score"
        required = {score_col, "label", "user_id", "num_profile_interactions"}
        if not required.issubset(df.columns):
            if verbose:
                missing = required - set(df.columns)
                print(f"  WARNING: stratified AUC: missing columns "
                      f"{missing} in {predictions_path}", file=sys.stderr)
            return None

        aucs, interactions = _collect_user_aucs(df, score_col)
        # Exclude users with too many profile interactions.
        keep = interactions < MAX_PROFILE_INTERACTIONS
        aucs, interactions = aucs[keep], interactions[keep]
        if len(aucs) == 0:
            return None
        return _binned_mean(aucs, interactions, n_bins)
    except Exception as exc:
        if verbose:
            print(f"  WARNING: stratified AUC failed for "
                  f"{predictions_path}: {exc}", file=sys.stderr)
        return None


# ── Metric collection ────────────────────────────────────────────────────────

def _resolve_metric_value(result, metric, verbose=False):
    """`metric` of a result: from eval_metrics, the sidecar (`load_aggregate_metric`) or the predictions CSV."""
    if metric == "stratified_auc":
        return compute_stratified_auc(result.get("_predictions_path"), verbose=verbose)
    if metric not in DEFERRED_METRICS:
        return result.get("eval_metrics", {}).get(metric)
    es_path = result.get("_file_path")
    return None if es_path is None else load_aggregate_metric(Path(es_path), result, metric)


def collect_metrics(result, verbose=False):
    """The table's metrics of a result; a sidecar or CSV that cannot be read shows as missing."""
    def value(metric):
        try:
            return _resolve_metric_value(result, metric, verbose)
        except (OSError, ValueError) as exc:
            if verbose:
                print(f"  WARNING: {metric} failed for {result.get('_file_path')}: {exc}", file=sys.stderr)
            return None
    return {metric: value(metric) for metric, _ in METRIC_COLUMNS}


# ── Config filtering ────────────────────────────────────────────────────────

def _resolve_dotted_field(d, dotted_key):
    """(found, value) of the dot-separated path `dotted_key` in `d`."""
    parts = dotted_key.split(".")
    current = d
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return (False, None)
        current = current[part]
    return (True, current)


def _coerce_cli_value(s):
    """`s` as JSON (1.0, true), else the string itself."""
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return s


def _values_match(actual, expected):
    """Equality check with int/float tolerance (``1 == 1.0``)."""
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return float(actual) == float(expected)
    return actual == expected


def parse_config_filters(cli_filters=None, filter_file=None):
    """{class_name: {field: (operator, value)}} of the ``--config-filter`` strings (``CLASS:field=value`` keeps,
    ``CLASS:field!=value`` excludes; they win over the file) and a JSON file (``{"Class": {"field": value}}``, or
    ``{"field": {"!=": value}}``). ValueError for a malformed filter."""
    filters = {}

    # Load from JSON file first (lower priority for overlapping keys)
    if filter_file is not None:
        path = Path(filter_file)
        with path.open() as f:
            file_data = json.load(f)
        if not isinstance(file_data, dict):
            raise ValueError(f"Filter file must be a JSON object, got {type(file_data).__name__}")
        for class_name, field_dict in file_data.items():
            if not isinstance(field_dict, dict):
                raise ValueError(
                    f"Filter file: value for '{class_name}' must be an object, "
                    f"got {type(field_dict).__name__}"
                )
            for field, val in field_dict.items():
                op, coerced = _parse_json_filter_value(val)
                filters.setdefault(class_name, {})[field] = (op, coerced)

    # Layer CLI filters on top (override file on conflict)
    for spec in (cli_filters or []):
        if ":" not in spec:
            raise ValueError(
                f"Invalid --config-filter '{spec}': expected CLASS_NAME:field=value"
            )
        class_part, kv_part = spec.split(":", 1)
        if "=" not in kv_part:
            raise ValueError(
                f"Invalid --config-filter '{spec}': expected field=value after ':'"
            )
        # Detect != before splitting on =
        if "!=" in kv_part:
            field, raw_value = kv_part.split("!=", 1)
            op = "!="
        else:
            field, raw_value = kv_part.split("=", 1)
            op = "="
        filters.setdefault(class_part, {})[field] = (op, _coerce_cli_value(raw_value))

    return filters


def _parse_json_filter_value(val):
    """Interpret a JSON filter value as ``(operator, value)``.

    Plain values become ``("=", value)``.  A dict ``{"!=": value}`` becomes
    ``("!=", value)``.
    """
    if isinstance(val, dict) and len(val) == 1:
        op = next(iter(val))
        if op in ("=", "!="):
            return op, val[op]
    return "=", val


#: Sentinel filter value matching on field *absence* rather than equality.
#: ``field=__absent__`` keeps only entries where the field is missing (or None);
#: ``field!=__absent__`` keeps only entries where the field is present. The
#: canonical use case is selecting full-train CF runs: ``n_train_interactions``
#: is mirrored onto ``classifier_details`` only for capped ablation runs, so
#: full-train runs are exactly those where it is absent.
ABSENT_SENTINEL = "__absent__"


def _cd_matches_constraints(cd, field_constraints):
    """True if *cd* satisfies all ``(operator, value)`` constraints."""
    for field, (op, expected) in field_constraints.items():
        found, actual = _resolve_dotted_field(cd, field)
        if expected == ABSENT_SENTINEL:
            present = found and actual is not None
            if op == "!=":  # keep only when the field is present
                if not present:
                    return False
            else:  # "=" -> keep only when the field is absent
                if present:
                    return False
            continue
        if op == "!=":
            if found and _values_match(actual, expected):
                return False
        else:  # "="
            if not found or not _values_match(actual, expected):
                return False
    return True


def _apply_config_filters(annotated, filters, verbose=False):
    """The annotated results whose classifier_details match all constraints of their class in `filters`; classes
    not named pass through."""
    if not filters:
        return annotated

    kept = []
    dropped_counts = defaultdict(int)  # class_name -> count

    for entry in annotated:
        cd = entry["result"].get("classifier_details", {})
        class_name = cd.get("class_name", "")

        if class_name not in filters:
            kept.append(entry)
            continue

        match = _cd_matches_constraints(cd, filters[class_name])

        if match:
            kept.append(entry)
        else:
            dropped_counts[class_name] += 1

    if verbose or dropped_counts:
        total_dropped = sum(dropped_counts.values())
        if total_dropped:
            print(f"  Config filters: dropped {total_dropped} results "
                  f"({', '.join(f'{c}: {n}' for c, n in sorted(dropped_counts.items()))})",
                  file=sys.stderr)
        if not kept:
            print("  WARNING: config filters removed ALL results", file=sys.stderr)

    return kept


# ── Best config selection ────────────────────────────────────────────────────

def _is_deprecated_suptab_v1(cd):
    """A deprecated SupervisedTabularClassifier v1 result: ``model_type`` (logistic_regression, mlp, xgboost) and no
    v2 ``scoring_function`` (diagonal, bilinear, interaction_mlp)."""
    return (cd.get("class_name") == "SupervisedTabularClassifier"
            and bool(cd.get("model_type")) and not cd.get("scoring_function"))


def _annotate_results(all_results, metric, verbose=False):
    """Each result with its model type, fingerprint, split and metric (None for DEFERRED_METRICS, which
    _fill_csv_metric_values computes after deduplication); v1 SupervisedTabular results are skipped."""
    is_deferred = metric in DEFERRED_METRICS
    annotated = []
    n_v1_skipped = 0
    for r in all_results:
        cd = r.get("classifier_details")
        if not cd or "class_name" not in cd:
            continue
        if _is_deprecated_suptab_v1(cd):
            n_v1_skipped += 1
            continue
        # The train caps of CF runs are data_details (split settings): on cd, fingerprints, descriptions and
        # --config-filter see them
        if cd.get("class_name") == "CollaborativeFilteringClassifier":
            dd = r.get("data_details", {})
            cd.update({k: dd[k] for k in CAP_KEYS if dd.get(k) is not None})
        if is_deferred:
            metric_value = None  # deferred to _fill_csv_metric_values
        else:
            metric_value = r.get("eval_metrics", {}).get(metric)
        annotated.append({
            "result": r,
            "eval_split": detect_eval_split(r),
            "model_type_key": get_model_type_key(cd),
            "config_fingerprint": get_config_fingerprint(cd),
            "config_description": get_config_description(cd),
            "metric_value": metric_value,
            "timestamp": r.get("results_file_prefix", ""),
            "file_mtime": r.get("_file_mtime", 0),
        })
    if n_v1_skipped:
        print(f"  Skipped {n_v1_skipped} deprecated SupervisedTabular v1 results (never selected)", file=sys.stderr)
    return annotated


def _fill_csv_metric_values(model_groups, metric, verbose=False):
    """Fill ``metric_value`` of a deferred metric in the deduplicated `model_groups` (one progress bar); a failure
    to read a sidecar or predictions CSV is raised."""
    if metric not in DEFERRED_METRICS:
        return
    all_entries = [
        (mtk, split_name, fp, entry)
        for mtk in model_groups
        for split_name in ("validation", "test", "unknown")
        for fp, entry in model_groups[mtk][split_name].items()
    ]
    n_computed = 0
    for _mtk, _split, _fp, entry in tqdm(
        all_entries, desc=f"  {metric}", unit="cfg", file=sys.stderr,
    ):
        val = _resolve_metric_value(entry["result"], metric)
        entry["metric_value"] = val
        if val is not None:
            n_computed += 1
    n_total = len(all_entries)
    n_missing = n_total - n_computed
    source = "predictions CSV" if metric == "stratified_auc" else "sidecar/CSV"
    print(f"  {metric}: computed for {n_computed}/{n_total} "
          f"deduplicated configs ({n_missing} missing {source})",
          file=sys.stderr)


def _dedup_and_group(annotated):
    """Dedup by (model_type_key, fingerprint, split), group by model_type."""
    by_key = defaultdict(list)
    for entry in annotated:
        key = (entry["model_type_key"], entry["config_fingerprint"],
               entry["eval_split"])
        by_key[key].append(entry)

    model_groups = defaultdict(lambda: {"validation": {}, "test": {}, "unknown": {}})
    for (mtk, fp, split), entries in by_key.items():
        best = max(entries, key=lambda e: (e["timestamp"], e["file_mtime"]))
        model_groups[mtk][split][fp] = best
    return model_groups


def _best_from_split(configs, metric, mtk, split_name, verbose):
    """Pick the config with the highest metric value from *configs*; Unselectable if one of several lacks it, and for
    several test configs (of a model without validation results: test scores never choose)."""
    if split_name == "test" and len(configs) > 1:
        raise Unselectable(f"{mtk} has {len(configs)} test configurations and no validation results: evaluate them "
                           "on validation, or filter all but one out")
    valid = {fp: e for fp, e in configs.items() if e["metric_value"] is not None}
    if len(configs) > 1 and len(valid) < len(configs):
        raise Unselectable(f"{len(configs) - len(valid)} of the {len(configs)} {split_name} configurations of {mtk} "
                           f"have no {metric} (no predictions CSV) to rank them by")
    if not valid:
        print(f"  WARNING: {mtk}: its {split_name} config lacks {metric}", file=sys.stderr)
        return None, None
    best_fp = max(valid, key=lambda fp: valid[fp]["metric_value"])
    return best_fp, valid[best_fp]


def _is_val_test_pairs(entry):
    """Return True if *entry* was trained on val+test profiles."""
    name = _train_pairs_name(entry["result"].get("classifier_details", {}))
    return "val_test_pairs_" in name if name else False


def _vocabulary_sizes(configs):
    return {vs for entry in configs.values()
            if (vs := entry["result"].get("classifier_details", {}).get("vocabulary_size")) is not None}


def _build_cross_split_test_index(model_groups):
    """{SupervisedTabular model type: (vocab sizes of one split only (unclustered), {cross-split fingerprint: test
    entry}, the fingerprints with both training-pair variants)}; of a val_pairs_ and a val_test_pairs_ test entry
    of one fingerprint, the val_test_pairs_ one (more training data)."""
    index = {}
    for mtk, splits in model_groups.items():
        if not mtk.startswith("Supervised Tabular"):
            continue
        val_configs = splits["validation"]
        test_configs = splits["test"]
        if not val_configs or not test_configs:
            continue

        val_vocabs, test_vocabs = (_vocabulary_sizes(configs) for configs in (val_configs, test_configs))
        unclustered = val_vocabs ^ test_vocabs  # vocab sizes of one split only
        test_index = {}
        multi_variant_fps = set()
        for entry in test_configs.values():
            cd = entry["result"].get("classifier_details", {})
            cfp = _supervised_tabular_cross_split_fp(cd, unclustered)
            existing = test_index.get(cfp)
            if existing is None:
                test_index[cfp] = entry
            else:
                multi_variant_fps.add(cfp)
                if _is_val_test_pairs(entry) and not _is_val_test_pairs(existing):
                    test_index[cfp] = entry
        index[mtk] = (unclustered, test_index, multi_variant_fps)
    return index


def _find_test_match(val_fp, val_entry, test_configs, cross_split_index, mtk):
    """(the test entry of the exact, else the cross-split fingerprint, whether it was chosen of two training-pair
    variants)."""
    match = test_configs.get(val_fp)
    if match is not None:
        return match, False
    if mtk in cross_split_index:
        unclustered, test_index, multi_variant_fps = cross_split_index[mtk]
        cd = val_entry["result"].get("classifier_details", {})
        cfp = _supervised_tabular_cross_split_fp(cd, unclustered)
        match = test_index.get(cfp)
        return match, (cfp in multi_variant_fps and match is not None)
    return None, False


def _fallback_next_best(val_configs, test_configs, cross_split_index,
                        mtk, metric, skip_fp):
    """Iterate val configs by descending metric, return the first that matches test."""
    ranked = sorted(
        ((fp, e) for fp, e in val_configs.items()
         if fp != skip_fp and e["metric_value"] is not None),
        key=lambda x: x[1]["metric_value"],
        reverse=True,
    )
    for fp, entry in ranked:
        match, had_variant = _find_test_match(
            fp, entry, test_configs, cross_split_index, mtk)
        if match is not None:
            return fp, entry, match, had_variant
    return None, None, None, False


def _stale_db_hash(result, split_name, primary_db_hashes):
    """Return the result's db_hash if it differs from the primary, else None."""
    if not primary_db_hashes or not result:
        return None
    primary = primary_db_hashes.get(split_name)
    if primary is None:
        return None
    db_hash = result.get("data_details", {}).get("db_hash")
    if db_hash is None or db_hash == "unknown" or db_hash == primary:
        return None
    return db_hash


def _output_row(mtk, val, test, n_configs, primary_db_hashes, verbose):
    """A row of `find_best_results` of the selected validation entry and its test match, or of a test entry alone
    (selected on test)."""
    val_result, test_result = (val or {}).get("result"), (test or {}).get("result")
    return {"model_type_key": mtk, "config_description": (val or test)["config_description"],
            "val_metrics": collect_metrics(val_result, verbose=verbose) if val else {},
            "test_metrics": collect_metrics(test_result, verbose=verbose) if test else {},
            "n_configs": n_configs, "selected_on": "validation" if val else "test",
            "val_result": val_result, "test_result": test_result,
            "val_stale_db_hash": _stale_db_hash(val_result, "validation", primary_db_hashes),
            "test_stale_db_hash": _stale_db_hash(test_result, "test", primary_db_hashes)}


def find_best_results(all_results, metric, verbose=False, config_filters=None,
                      primary_db_hashes=None):
    """One row per model type: its best validation config (`metric`; the next best when it has no test match) and
    the matching test config, or the best test config without validation results. `config_filters`: of
    `parse_config_filters`; `primary_db_hashes`: of `check_data_consistency` (marks stale-DB results)."""
    annotated = _annotate_results(all_results, metric, verbose=verbose)
    if config_filters:
        annotated = _apply_config_filters(annotated, config_filters, verbose=verbose)
    model_groups = _dedup_and_group(annotated)
    _fill_csv_metric_values(model_groups, metric, verbose=verbose)
    cross_split_index = _build_cross_split_test_index(model_groups)

    output_rows = []
    for mtk in sorted(model_groups):
        splits = model_groups[mtk]
        val_configs = splits["validation"]
        test_configs = splits["test"]
        all_fps = set(val_configs) | set(test_configs) | set(splits["unknown"])
        n_configs = len(all_fps)

        if val_configs:
            best_fp, best_val = _best_from_split(
                val_configs, metric, mtk, "val", verbose)
            if best_val is None:
                continue
            best_test, had_train_variant = _find_test_match(
                best_fp, best_val, test_configs, cross_split_index, mtk)
            if best_test is None and test_configs:  # the next-best val config that matches test
                _, matched_val, matched_test, had_train_variant = _fallback_next_best(
                    val_configs, test_configs, cross_split_index, mtk, metric, best_fp)
                warning = (f"  WARNING: {mtk}: best val config ({best_val['config_description']}, "
                           f"{metric}={best_val['metric_value']:.4f}) has no matching test config")
                if matched_val is None:
                    print(f"{warning} and no fallback found", file=sys.stderr)
                else:
                    best_val, best_test = matched_val, matched_test
                    print(f"{warning}; falling back to next-best matchable config ({best_val['config_description']}, "
                          f"{metric}={best_val['metric_value']:.4f})", file=sys.stderr)
            # Log when test match was chosen from multiple training variants
            if best_test is not None and had_train_variant:
                chosen = _train_pairs_name(best_test["result"].get("classifier_details", {})) or "?"
                print(f"  NOTE: {mtk}: test config matched with two training-data variants; using {chosen} "
                      "(val+test profiles)", file=sys.stderr)
            output_rows.append(_output_row(mtk, best_val, best_test, n_configs, primary_db_hashes, verbose))

        elif test_configs:
            _, best_test = _best_from_split(
                test_configs, metric, mtk, "test", verbose)
            if best_test is None:
                continue
            output_rows.append(_output_row(mtk, None, best_test, n_configs, primary_db_hashes, verbose))

        elif verbose:
            print(f"  WARNING: {mtk}: no validation or test results",
                  file=sys.stderr)

    return output_rows


# ── Symlink management ─────────────────────────────────────────────────────

def _get_run_dir(result):
    """The run folder of a result (None for no result or one without ``_file_path``)."""
    fp = (result or {}).get("_file_path")
    return Path(fp).parent if fp else None


def _resolve_split_dir(split_name, results_dir):
    """Return the split directory (e.g. ``validation/``) inside results_dir.

    Anchors on the user-passed ``--results-dir`` so the asm_dir lands in
    the dataset being summarized, even when individual run dirs are
    symlinked from a deprecated archive or sibling dataset.
    """
    candidate = Path(results_dir) / split_name
    return candidate if candidate.is_dir() else None


class NameClash(ValueError):
    """Two selected run folders of one split have the same name, which a selection gives their links."""


def _collect_desired_symlinks(rows, result_key, stale_key, asm_dir,
                              split_name, summary, verbose):
    """Build ``{link_name: (link_target, model_type_key)}`` for one split; NameClash if two selected run folders
    would get one link name, also one that differs only in case (one model would be dropped)."""
    desired = {}
    targets = {}  # casefolded link name -> its target: a case-insensitive file system (macOS) has one link for both
    for row in rows:
        result = row.get(result_key)
        if not result:
            continue
        run_dir = _get_run_dir(result)
        if run_dir is None or not run_dir.is_dir():
            if verbose:
                print(f"  WARNING: run dir not found for "
                      f"{row['model_type_key']} ({split_name})",
                      file=sys.stderr)
            summary["errors"] += 1
            continue
        stale_hash = row.get(stale_key)
        link_name = run_dir.name
        if stale_hash:
            link_name += f"_STALE-DB-{stale_hash}"
        link_target = os.path.relpath(run_dir, asm_dir)
        other = targets.setdefault(link_name.casefold(), link_target)
        if other != link_target:
            raise NameClash(f"the selected {split_name} run folders {other} and {link_target} have the same name "
                            f"{link_name} (case aside), which a selection gives their links: rename one")
        desired[link_name] = (link_target, row["model_type_key"])
    return desired


def _read_existing_symlinks(asm_dir):
    """Return ``{name: target}`` for all symlinks in *asm_dir*."""
    existing = {}
    if asm_dir.is_dir():
        for entry in asm_dir.iterdir():
            if entry.is_symlink():
                existing[entry.name] = os.readlink(str(entry))
    return existing


def _sync_symlinks(desired, existing, asm_dir, split_name, dry_run,
                   verbose, summary):
    """Remove stale symlinks and create/update desired ones."""
    # Remove symlinks not in desired set
    for name in sorted(existing):
        if name not in desired:
            action = "would remove" if dry_run else "removing"
            print(f"  {action}: {split_name}/{asm_dir.name}/{name}",
                  file=sys.stderr)
            if not dry_run:
                (asm_dir / name).unlink()
            summary["removed"] += 1

    # Create/update desired symlinks
    for name in sorted(desired):
        target, mtk = desired[name]
        if name in existing and existing[name] == target:
            if verbose:
                print(f"  unchanged: {split_name}/{asm_dir.name}/"
                      f"{name}  [{mtk}]", file=sys.stderr)
            summary["unchanged"] += 1
            continue
        if name in existing:
            if not dry_run:
                (asm_dir / name).unlink()
            summary["removed"] += 1
        action = "would create" if dry_run else "creating"
        print(f"  {action}: {split_name}/{asm_dir.name}/"
              f"{name} -> {target}  [{mtk}]", file=sys.stderr)
        if not dry_run:
            os.symlink(target, str(asm_dir / name))
        summary["created"] += 1


def _write_summary_file(asm_dir, rows, metric, results_dir, symlinks_dir, config_filters_desc=None):
    """SUMMARY.md of a selection folder: what was selected how, the summary table and the selected run folders."""
    table = format_markdown(rows, metric, show_config=True, sort_by="val")

    lines = []
    lines.append(f"# Best Model Selection: {symlinks_dir}")
    lines.append("")
    lines.append(f"**Source**: `{results_dir}`  ")
    lines.append(f"**Selection metric**: `{metric}`  ")
    if config_filters_desc:
        lines.append(f"**Config filters**: `{config_filters_desc}`  ")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"**Generated**: {ts}")
    lines.append("")
    lines.append(table)
    lines.append("")

    # Run directory listing
    lines.append("## Run Directories")
    lines.append("")
    lines.append("| Model | Validation | Test |")
    lines.append("| ----- | ---------- | ---- |")
    for row in _sorted(rows, metric, "val"):  # the names of the links (`_collect_desired_symlinks`)
        cells = [f"`{run.name}{f'_STALE-DB-{stale}' if (stale := row.get(stale_key)) else ''}`"
                 if (run := _get_run_dir(row.get(key))) and run.name else "-"
                 for key, stale_key in (("val_result", "val_stale_db_hash"), ("test_result", "test_stale_db_hash"))]
        lines.append(f"| {_model_label(row)} | {cells[0]} | {cells[1]} |")
    lines.append("")

    summary_path = asm_dir / "SUMMARY.md"
    summary_path.write_text("\n".join(lines))


def update_symlinks(rows, results_dir, dry_run=False, verbose=False,
                    symlinks_dir="all-selected-models",
                    metric="user_wise_auc", config_filters_desc=None):
    """Link each selected run folder of `rows` (`find_best_results`) in ``<split>/<symlinks_dir>/`` of
    `results_dir` (a ``_STALE-DB-<hash>`` suffix for another database hash) and write SUMMARY.md there; returns the
    counts created, removed, unchanged and errors. SeveralRuns or NameClash before any change."""
    summary = {"created": 0, "removed": 0, "unchanged": 0, "errors": 0}
    for row in rows:  # SeveralRuns before any change: a link to such a folder would not name the selected run
        for result in (row.get("val_result"), row.get("test_result")):
            if result and (run_dir := _get_run_dir(result)) is not None and run_dir.is_dir():
                run_eval_stats(run_dir)

    plans = []  # both splits' links before any change (NameClash)
    for split_name, result_key, stale_key in [
        ("validation", "val_result", "val_stale_db_hash"),
        ("test", "test_result", "test_stale_db_hash"),
    ]:
        split_dir = _resolve_split_dir(split_name, results_dir)
        if split_dir is None:
            continue
        asm_dir = split_dir / symlinks_dir
        desired = _collect_desired_symlinks(
            rows, result_key, stale_key, asm_dir, split_name,
            summary, verbose)
        if desired:
            plans.append((split_name, asm_dir, desired))

    for split_name, asm_dir, desired in plans:
        if not dry_run:
            asm_dir.mkdir(parents=True, exist_ok=True)

        existing = _read_existing_symlinks(asm_dir)
        _sync_symlinks(desired, existing, asm_dir, split_name,
                       dry_run, verbose, summary)

        if not dry_run:
            _write_summary_file(
                asm_dir, rows, metric, results_dir, symlinks_dir,
                config_filters_desc=config_filters_desc)

    return summary


# ── Output formatting ────────────────────────────────────────────────────────

def _fmt(val, missing="-"):
    """Format a metric value for display."""
    return f"{val:.4f}" if val is not None else missing


def _sorted(rows, metric, sort_by):
    """`rows` by `metric` on validation (`sort_by` "val") or test, best first, missing values last."""
    side = "val_metrics" if sort_by == "val" else "test_metrics"
    return sorted(rows, key=lambda r: r.get(side, {}).get(metric) or -999, reverse=True)


def _table(rows, show_config, missing):
    """Headers and cells of the summary table but its Model column."""
    headers = ((["Config"] if show_config else []) + [f"{side} {label}" for side in ("Val", "Test")
                                                      for _, label in METRIC_COLUMNS] + ["# Configs"])
    cells = [(([row["config_description"] or "-"] if show_config else [])
              + [_fmt(row.get(side, {}).get(key), missing) for side in ("val_metrics", "test_metrics")
                 for key, _ in METRIC_COLUMNS]
              + [str(row["n_configs"])]) for row in rows]
    return headers, cells


def format_markdown(rows, metric, show_config, sort_by):
    """Render *rows* as a GitHub-flavoured markdown table."""
    rows = _sorted(rows, metric, sort_by)
    headers, cells = _table(rows, show_config, "-")
    headers = ["Model", *headers]
    cells = [[_model_label(row), *row_cells] for row, row_cells in zip(rows, cells)]
    widths = [max(map(len, column)) for column in zip(headers, *cells)]
    n_left = 1 + bool(show_config)  # Model and Config are left-aligned, the numbers right-aligned

    def line(values):
        return "| " + " | ".join(v.ljust(w) if i < n_left else v.rjust(w)
                                 for i, (v, w) in enumerate(zip(values, widths))) + " |"

    separator = "| " + " | ".join("-" * w if i < n_left else "-" * (w - 1) + ":" for i, w in enumerate(widths)) + " |"
    lines = [line(headers), separator, *map(line, cells)]
    if any(r["selected_on"] == "test" for r in rows):
        lines += ["", "*\\* Best config selected on test (no validation results available)*"]
    return "\n".join(lines)


def _model_label(row):
    """Model name with ``*`` suffix when selected on test instead of val."""
    label = row["model_type_key"]
    if row["selected_on"] == "test":
        label += " *"
    return label


def format_csv(rows, metric, show_config, sort_by):
    """Render *rows* as CSV."""
    rows = _sorted(rows, metric, sort_by)
    headers, cells = _table(rows, show_config, "")
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Model", *headers, "Selected On"])
    for row, row_cells in zip(rows, cells):
        writer.writerow([row["model_type_key"], *row_cells, row["selected_on"]])
    return output.getvalue()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Find best ML config per model on validation, "
                    "report validation + test performance.",
    )
    parser.add_argument(
        "--results-dir", type=Path, required=True,
        help="Root directory to search for *eval_stats.json files",
    )
    parser.add_argument(
        "--metric", "--selection-metric", type=str, dest="metric",
        default="user_wise_ndcg_at_10", choices=SUPPORTED_METRICS,
        help="Metric for best-config selection (default: user_wise_ndcg_at_10). "
             "Only user-wise metrics are accepted: user_wise_auc, "
             "user_wise_mrr, user_wise_ndcg_at_10. The chosen metric is "
             "stamped onto --symlinks-dir as `_sel-<slug>`.",
    )
    parser.add_argument(
        "--show-config", action="store_true",
        help="Show hyperparameter details for each best config",
    )
    parser.add_argument(
        "--sort-by", choices=["val", "test"], default="val",
        help="Sort table by validation or test metric (default: val)",
    )
    parser.add_argument(
        "--output-format", choices=["markdown", "csv"], default="markdown",
        help="Output format (default: markdown)",
    )
    parser.add_argument(
        "--config-filter", action="append", default=None, dest="config_filters",
        help="Pre-selection config filter: CLASS_NAME:field=value (keep) or "
             "CLASS_NAME:field!=value (exclude). Use dot notation for nested "
             "fields. Repeatable; multiple filters for the same class are AND'd "
             "(one constraint per field; repeating a field overrides). The "
             "special value __absent__ matches on field presence: "
             "field=__absent__ keeps only entries missing the field, "
             "field!=__absent__ keeps only entries that have it. E.g. "
             "CollaborativeFilteringClassifier:n_train_interactions=__absent__ "
             "selects full-train (uncapped) CF runs.",
    )
    parser.add_argument(
        "--config-filter-file", type=Path, default=None,
        help="JSON file with config filters: {class_name: {field: value}}",
    )
    parser.add_argument(
        "--include-stale-db", action="store_true",
        help="Keep results from older DB hashes instead of dropping them. "
             "Useful for including expensive LLM results across DB versions.",
    )
    parser.add_argument(
        "--update-symlinks", action="store_true",
        help="Create/update symlinks in all-selected-models/ directories "
             "for the best run per model type.",
    )
    parser.add_argument(
        "--symlinks-dir", type=str, default="all-selected-models",
        help="Base directory name for symlinks inside each split dir "
             "(default: all-selected-models). The selection metric is "
             "appended as `_sel-<slug>` (e.g. `..._sel-auc`, `..._sel-mrr`) "
             "so MRR/NDCG/AUC variants coexist as siblings. Pass the bare "
             "base name (e.g. `all-selected-models-cf-train-interactions-1M`) "
             "and the suffix is added automatically. Already-stamped names "
             "are accepted idempotently.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="With --update-symlinks: show what would be done without "
             "creating or removing symlinks.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print warnings and diagnostics to stderr",
    )
    args = parser.parse_args()

    # Stamp the selection metric onto --symlinks-dir so MRR / NDCG / AUC variants coexist (idempotent)
    args.symlinks_dir = selected_models_dirname(args.symlinks_dir, args.metric)

    if not args.results_dir.is_dir():
        print(f"Error: {args.results_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    try:
        _summarize(args)
    except Unselectable as error:
        print(f"error: {error}; no link was changed", file=sys.stderr)
        sys.exit(1)


def _summarize(args):
    print(f"Scanning {args.results_dir} ...", file=sys.stderr)
    all_results = discover_results(args.results_dir, verbose=args.verbose)
    if not all_results:
        print("No *eval_stats.json files found.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(all_results)} eval_stats files", file=sys.stderr)

    all_results = drop_other_candidate_sets(all_results)

    # Data consistency check
    print("Checking data consistency across splits ...", file=sys.stderr)
    all_results, primary_db_hashes = check_data_consistency(
        all_results, verbose=args.verbose,
        include_stale=args.include_stale_db,
    )
    print(f"Using {len(all_results)} results after consistency check",
          file=sys.stderr)

    # Parse config filters
    config_filters = None
    if args.config_filters or args.config_filter_file:
        config_filters = parse_config_filters(
            cli_filters=args.config_filters,
            filter_file=args.config_filter_file,
        )
        if args.verbose and config_filters:
            print(f"  Config filters: {config_filters}", file=sys.stderr)

    # Find best configs
    print("Selecting best configs and computing metrics ...", file=sys.stderr)
    rows = find_best_results(
        all_results, metric=args.metric, verbose=args.verbose,
        config_filters=config_filters,
        primary_db_hashes=primary_db_hashes,
    )
    if not rows:
        print("No valid results to display.", file=sys.stderr)
        sys.exit(1)

    # Format and print
    if args.output_format == "markdown":
        output = format_markdown(rows, args.metric, args.show_config, args.sort_by)
    else:
        output = format_csv(rows, args.metric, args.show_config, args.sort_by)

    print(output)

    if args.update_symlinks:
        _update_symlinks_or_exit(rows, args)


def _update_symlinks_or_exit(rows, args):
    """`update_symlinks` for the command line: its counts on stderr; exit 1, with no link changed, for a selected
    run folder with several runs (`run_eval_stats`) or two selected run folders of one name (`NameClash`)."""
    print(f"\nUpdating {args.symlinks_dir}/ symlinks ...", file=sys.stderr)
    # A human-readable config filter description for SUMMARY.md
    filters_desc = "; ".join(args.config_filters) if args.config_filters else None
    try:
        summary = update_symlinks(
            rows, args.results_dir,
            dry_run=args.dry_run,
            verbose=args.verbose,
            symlinks_dir=args.symlinks_dir,
            metric=args.metric,
            config_filters_desc=filters_desc,
        )
    except (SeveralRuns, NameClash) as error:
        print(f"error: {error}; no link was changed", file=sys.stderr)
        sys.exit(1)
    label = "Dry-run summary" if args.dry_run else "Symlink summary"
    print(f"{label}: {summary['created']} created, "
          f"{summary['removed']} removed, "
          f"{summary['unchanged']} unchanged, "
          f"{summary['errors']} errors",
          file=sys.stderr)


if __name__ == "__main__":
    main()
