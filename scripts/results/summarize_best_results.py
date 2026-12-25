#!/usr/bin/env python
"""Summarize best ML model results per model type.

Recursively scans a directory for *eval_stats.json files, checks that all
results within each data split use the same eval data (db_hash, user split,
eval_points), groups results by model type, selects the best hyperparameter
configuration on validation data, and outputs a markdown (or CSV) table with
validation and test performance.

Usage:
    python scripts/results/summarize_best_results.py --results-dir results/goodreads_mystery-thriller-crime_gpt-5/
    python scripts/results/summarize_best_results.py --results-dir results/amazon_Toys_Games_gpt-5/ --show-config
    python scripts/results/summarize_best_results.py --results-dir results/amazon_Toys_Games_gpt-5/ --sort-by test
"""

import argparse
import csv
import io
import json
import os
import re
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
    # v2 scoring params
    "scoring_function", "bilinear_rank",
    # Shared params
    "regularization_C", "vocabulary_size",
    "hidden_layer_sizes", "learning_rate_init", "alpha", "max_iter",
    "train_pairs",
    "feature_encoding", "use_idf_weighting", "normalize_features",
    "standardize_features",
    # v1 (deprecated) params — kept for backward compatibility
    "feature_combination", "append_interaction_features",
    "n_estimators", "xgb_max_depth", "xgb_learning_rate",
    "xgb_min_child_weight", "xgb_subsample", "xgb_colsample_bytree",
    "xgb_reg_alpha", "xgb_reg_lambda", "class_weight_ratio",
]

TABULAR_FINGERPRINT_FIELDS = ["vocabulary_size", "top_k", "distance_metric"]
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

# Metrics that require predictions CSV computation (not in eval_stats JSON).
# Display-only — `stratified_auc` is shown in SUMMARY.md but cannot be a
# selection metric (argparse `choices` restricts --metric to SUPPORTED_METRICS,
# i.e. user-wise metrics only).
CSV_COMPUTED_METRICS = {"stratified_auc"}

# Metrics cached in a `<prefix>_user_wise_extras.json` sidecar next to each
# eval_stats.json. The first lookup computes from predictions CSV (slow) and
# writes the sidecar; subsequent lookups are O(1). Resolved via
# llms_for_md.utils.user_wise_metrics.load_aggregate_metric.
SIDECAR_METRICS = {"user_wise_mrr", "user_wise_ndcg_at_10"}

# Metrics whose computation is deferred from _annotate_results to
# _fill_csv_metric_values so the slow first pass can show a tqdm bar.
DEFERRED_METRICS = CSV_COMPUTED_METRICS | SIDECAR_METRICS

# Maximum num_profile_interactions (exclusive) for stratified AUC.
MAX_PROFILE_INTERACTIONS = 80


# ── Discovery ────────────────────────────────────────────────────────────────

def discover_results(results_dir, verbose=False):
    """Recursively find and parse all *eval_stats.json files.

    Parameters
    ----------
    results_dir : Path
        Root directory to search.
    verbose : bool
        Print warnings to stderr.

    Returns
    -------
    list[dict]
        Parsed eval_stats dicts with ``_file_path``, ``_file_mtime``, and
        ``_predictions_path`` metadata attached.
    """
    results = []
    for dirpath, dirnames, filenames in os.walk(results_dir, followlinks=True):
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
                data["_predictions_path"] = _find_predictions_csv(fpath)
                results.append(data)
            except (json.JSONDecodeError, OSError, KeyError) as exc:
                if verbose:
                    print(f"  WARNING: Skipping {fpath}: {exc}", file=sys.stderr)
    return results


def _find_predictions_csv(eval_stats_path):
    """Return the ``*_predictions.csv`` of an eval_stats file, or None.

    Match by filename prefix before looking for a single CSV in the same folder.
    """
    path = find_predictions_csv(Path(eval_stats_path))
    return str(path) if path is not None else None


# ── Candidate sets ───────────────────────────────────────────────────────────

PAPER_CANDIDATE_SET = "P"


def get_candidate_set(result):
    """``data_details.candidate_set`` of a result; ``P`` (the paper's set) when absent."""
    return (result.get("data_details") or {}).get("candidate_set", PAPER_CANDIDATE_SET)


def filter_candidate_set(all_results, candidate_set, verbose=False):
    """Keep only the results of one candidate set.

    Results without ``data_details.candidate_set`` are the paper's set ``P``,
    so on trees without other sets the default (``P``) keeps everything.
    """
    kept = [r for r in all_results if get_candidate_set(r) == candidate_set]
    skipped = defaultdict(int)
    for r in all_results:
        if get_candidate_set(r) != candidate_set:
            skipped[get_candidate_set(r)] += 1
    if skipped:
        others = ", ".join(f"{n} of set {s}" for s, n in sorted(skipped.items()))
        print(f"  NOTE: candidate set {candidate_set}: skipping {others} "
              f"(--candidate-set selects the set)", file=sys.stderr)
    return kept


_SEL_STAMP_RE = re.compile(r"_sel-[A-Za-z0-9._-]+$")


def _candidate_set_arg(value):
    """argparse type of ``--candidate-set``: an alphanumeric label."""
    if not re.fullmatch(r"[A-Za-z0-9]+", value):
        raise argparse.ArgumentTypeError("must be alphanumeric")
    return value


def candidate_set_dirname(base, candidate_set):
    """Stamp ``_cset-<set>`` onto a symlinks-dir base name (before any ``_sel-<slug>``).

    The paper's default keeps the original directory name.
    """
    if candidate_set == PAPER_CANDIDATE_SET:
        return base
    match = _SEL_STAMP_RE.search(base)
    core, sel = (base[:match.start()], match.group(0)) if match else (base, "")
    stamp = f"_cset-{candidate_set}"
    if not core.endswith(stamp):
        core += stamp
    return core + sel


# ── Data consistency ─────────────────────────────────────────────────────────

def get_data_fingerprint(result):
    """Return a hashable key identifying the evaluation data for this result.

    Uses (db_hash, user_ids_hash, n_eval_samples) from ``data_details``, plus,
    for a candidate set other than the paper's, ``data_details.candidate_set``
    as a fourth element: the candidate sets of one run share the first three
    (same users, 50 items each), so without it their stats would form one data
    group. Paper results (no ``candidate_set``) keep the 3-tuple.
    Results evaluated on the same users with the same candidate items will
    share the same fingerprint and are therefore comparable.
    """
    dd = result.get("data_details", {})
    fp = (
        dd.get("db_hash", "unknown"),
        dd.get("user_ids_hash", "unknown"),
        dd.get("n_eval_samples", "unknown"),
    )
    cset = dd.get("candidate_set", PAPER_CANDIDATE_SET)
    return fp if cset == PAPER_CANDIDATE_SET else (*fp, cset)


def _fingerprint_label(fp):
    """``db=..., users=..., n_samples=...`` (plus ``cset=...`` for a non-paper set)."""
    label = f"db={fp[0]}, users={fp[1]}, n_samples={fp[2]}"
    return label if len(fp) == 3 else f"{label}, cset={fp[3]}"


def _has_any_hash(fp):
    """True if the fingerprint has at least one known hash value."""
    db_hash, user_hash = fp[0], fp[1]
    return db_hash != "unknown" or user_hash != "unknown"


def _oldest_timestamp(results):
    """Return the oldest results_file_prefix among *results*.

    This identifies when the first run in a data group was created.
    A higher value means the group was started more recently.
    """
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
    """Verify that results within each eval split use the same data.

    Groups results by ``(eval_split, data_fingerprint)``.  If multiple data
    fingerprints exist for one split, keeps the group whose oldest run is
    most recent (i.e. the most recently started batch) and warns about
    dropped results.  Results where no hash can be inferred are always
    kept with a warning.

    Parameters
    ----------
    all_results : list[dict]
        Discovered eval_stats dicts.
    verbose : bool
        Print detailed info about data groups to stderr.
    include_stale : bool
        If True, keep all results regardless of data fingerprint
        (still prints warnings about mismatched groups).

    Returns
    -------
    list[dict]
        Filtered results (only the dominant data group per split, plus
        any results with no hash data).
    """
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
    """Select the primary data group for *split*, warn about stale ones.

    Returns
    -------
    tuple[list[dict], str | None]
        (kept_results, primary_db_hash).  ``primary_db_hash`` is the
        db_hash of the dominant (most recent) data group, or ``None``
        when no hashed results exist.
    """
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
        # n_train_users / n_train_interactions are data-split ablation knobs
        # mirrored onto cd by _annotate_results; when both absent, treat as
        # "full-train" (the training pool without a cap). The
        # two are mutually exclusive at construction time.
        n_train = cd.get("n_train_users")
        if n_train is not None:
            parts.append(("n_train_users", n_train))
        n_train_inter = cd.get("n_train_interactions")
        if n_train_inter is not None:
            parts.append(("n_train_interactions", n_train_inter))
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

def _describe_cf(cd):
    mk = cd.get("model_kwargs", {})
    parts = []
    if "factors" in mk:
        parts.append(f"factors={mk['factors']}")
    if "regularization" in mk:
        parts.append(f"reg={mk['regularization']}")
    if "alpha" in mk:
        parts.append(f"alpha={mk['alpha']}")
    n_train = cd.get("n_train_users")
    if n_train is not None:
        parts.append(f"train={n_train}")
    n_train_inter = cd.get("n_train_interactions")
    if n_train_inter is not None:
        parts.append(f"train_inter={n_train_inter}")
    return ", ".join(parts) or "-"


def _describe_tabular(cd):
    parts = []
    vs = cd.get("vocabulary_size")
    if vs is not None:
        parts.append(f"vocab={vs}")
    tk = cd.get("top_k")
    if tk is not None:
        parts.append(f"top_k={tk}")
    dm = cd.get("distance_metric")
    if dm:
        parts.append(f"dist={dm}")
    return ", ".join(parts) or "-"


def _describe_supervised_tabular(cd):
    parts = []
    # v2 scoring function
    sf = cd.get("scoring_function")
    if sf:
        parts.append(f"scoring={sf}")
        br = cd.get("bilinear_rank")
        if br is not None and sf == "bilinear":
            parts.append(f"rank={br}")
    # v1 (deprecated) feature combination
    fc = cd.get("feature_combination")
    if fc and not sf:
        parts.append(f"feat={fc}")
    vs = cd.get("vocabulary_size")
    if vs is not None:
        parts.append(f"vocab={vs}")
    rc = cd.get("regularization_C")
    if rc is not None:
        parts.append(f"C={rc}")
    hls = cd.get("hidden_layer_sizes")
    if hls is not None:
        parts.append(f"hidden={hls}")
    fe = cd.get("feature_encoding")
    if fe and fe != "binary":
        parts.append(f"enc={fe}")
    if cd.get("use_idf_weighting"):
        parts.append("idf")
    return ", ".join(parts) or "-"


_CONFIG_DESCRIBERS = {
    "CollaborativeFilteringClassifier": _describe_cf,
    "TabularClassifier": _describe_tabular,
    "SupervisedTabularClassifier": _describe_supervised_tabular,
}


def get_config_description(cd):
    """Return a short human-readable string describing the config."""
    class_name = cd.get("class_name", "")
    describer = _CONFIG_DESCRIBERS.get(class_name)
    if describer:
        return describer(cd)
    return "-"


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
    """Compute interaction-stratified user-wise ROC AUC.

    Groups users into *n_bins* equal-frequency bins by their
    ``num_profile_interactions``, computes mean per-user AUC within each
    bin, and returns the unweighted mean across bins.  This gives equal
    weight to each interaction stratum, counteracting the imbalance
    where low-interaction users vastly outnumber high-interaction ones.

    Users with ``num_profile_interactions >= MAX_PROFILE_INTERACTIONS``
    (80) are excluded before binning to avoid noisy high-*k* strata.

    Parameters
    ----------
    predictions_path : str or None
        Path to a ``*_predictions.csv`` file.
    n_bins : int, default=10
        Number of quantile bins for stratification.
    verbose : bool
        Print diagnostics to stderr.

    Returns
    -------
    float or None
        Stratified AUC, or None if predictions are unavailable or
        the required columns are missing.
    """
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

def _resolve_metric_value(result, metric):
    """Get the value of *metric* for a result.

    Three resolution paths:
    - ``user_wise_auc`` / ``user_wise_precision_at_10``: read from
      ``eval_metrics`` in the JSON (eager).
    - ``user_wise_mrr`` / ``user_wise_ndcg_at_10``: read from the sidecar
      JSON next to the eval_stats; on miss, compute from predictions CSV
      and write the sidecar.
    - ``stratified_auc``: compute from predictions CSV (display-only;
      cannot be a selection metric — argparse ``choices`` rejects it).
    """
    if metric in SIDECAR_METRICS:
        es_path = result.get("_file_path")
        if es_path is None:
            return None
        return load_aggregate_metric(Path(es_path), result, metric)
    if metric not in CSV_COMPUTED_METRICS:
        return result.get("eval_metrics", {}).get(metric)
    if metric == "stratified_auc":
        return compute_stratified_auc(result.get("_predictions_path"))
    return None


def _load_sidecar_metric(result, metric, verbose=False):
    """Read a sidecar metric for *result*, returning None on any failure."""
    es_path = result.get("_file_path")
    if es_path is None:
        return None
    try:
        return load_aggregate_metric(Path(es_path), result, metric)
    except (OSError, ValueError) as exc:
        if verbose:
            print(f"  WARNING: {metric} failed for {es_path}: {exc}",
                  file=sys.stderr)
        return None


def collect_metrics(result, verbose=False):
    """Extract metrics from eval_stats, sidecar JSON, and predictions CSV.

    Returns
    -------
    dict[str, float | None]
    """
    em = result.get("eval_metrics", {})
    predictions_path = result.get("_predictions_path")
    return {
        "user_wise_auc": em.get("user_wise_auc"),
        "user_wise_precision_at_10": em.get("user_wise_precision_at_10"),
        "user_wise_mrr": _load_sidecar_metric(
            result, "user_wise_mrr", verbose=verbose),
        "user_wise_ndcg_at_10": _load_sidecar_metric(
            result, "user_wise_ndcg_at_10", verbose=verbose),
        "stratified_auc": compute_stratified_auc(
            predictions_path, verbose=verbose),
    }


# ── Config filtering ────────────────────────────────────────────────────────

def _resolve_dotted_field(d, dotted_key):
    """Traverse *d* by dot-separated path, return ``(found, value)``.

    >>> _resolve_dotted_field({"a": {"b": 1}}, "a.b")
    (True, 1)
    >>> _resolve_dotted_field({"a": 1}, "a.b")
    (False, None)
    """
    parts = dotted_key.split(".")
    current = d
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return (False, None)
        current = current[part]
    return (True, current)


def _coerce_cli_value(s):
    """Parse a CLI string via ``json.loads``; fall back to raw string.

    >>> _coerce_cli_value("1.0")
    1.0
    >>> _coerce_cli_value("true")
    True
    >>> _coerce_cli_value("bilinear")
    'bilinear'
    """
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
    """Merge CLI ``--config-filter`` args and a JSON filter file.

    Each constraint is stored as ``(operator, value)`` where *operator* is
    ``"="`` (positive / keep-matching) or ``"!="`` (negative / exclude-matching).

    CLI syntax::

        CLASS_NAME:field=value      # positive
        CLASS_NAME:field!=value     # negative

    JSON file syntax::

        {"ClassName": {"field": value}}             # positive
        {"ClassName": {"field": {"!=": value}}}     # negative

    Parameters
    ----------
    cli_filters : list[str] | None
        Each string has the form ``CLASS_NAME:dotted.field[!]=value``.
    filter_file : str | Path | None
        Path to a JSON file with ``{class_name: {field: value | {"!=": value}}}``.

    Returns
    -------
    dict[str, dict[str, tuple[str, object]]]
        ``{class_name: {field: (operator, coerced_value), ...}, ...}``

    Raises
    ------
    ValueError
        On malformed CLI filter strings.
    """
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
    """Remove annotated results whose classifier_details do not match *filters*.

    Model types (``class_name``) not mentioned in *filters* pass through
    unchanged.  For mentioned classes, **all** field constraints must match
    (AND semantics).  Each constraint is ``(operator, value)`` where
    operator is ``"="`` or ``"!="``.

    Parameters
    ----------
    annotated : list[dict]
        Output of ``_annotate_results``.
    filters : dict[str, dict[str, tuple[str, object]]]
        ``{class_name: {field: (operator, expected_value)}}``.
    verbose : bool
        Print filtering summary to stderr.

    Returns
    -------
    list[dict]
        Filtered annotated results.
    """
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
    """True if *cd* is a deprecated SupervisedTabularClassifier v1 result.

    V1 used ``model_type`` (logistic_regression, mlp, xgboost);
    v2 uses ``scoring_function`` (diagonal, bilinear, interaction_mlp).
    """
    return (cd.get("class_name") == "SupervisedTabularClassifier"
            and bool(cd.get("model_type")) and not cd.get("scoring_function"))


def _annotate_results(all_results, metric, verbose=False):
    """Attach model_type_key, fingerprint, split, and metric to each result.

    For deferred metrics (``stratified_auc``, ``user_wise_mrr``,
    ``user_wise_ndcg_at_10``), ``metric_value`` is left as None here.
    Use ``_fill_csv_metric_values`` after deduplication so the slow
    first pass (CSV → sidecar) only runs over the deduped set and
    shows a tqdm bar.
    """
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
        # For CF ablation runs, n_train_users / n_train_interactions live in
        # data_details (split-level knobs, not model hyperparameters). Mirror
        # the configured target onto cd so fingerprinting, description, and
        # --config-filter can all see it uniformly. When both are absent, the
        # run used the full train set.
        if cd.get("class_name") == "CollaborativeFilteringClassifier":
            dd = r.get("data_details", {})
            n_train = dd.get("n_train_users")
            if n_train is not None:
                cd["n_train_users"] = n_train
            n_train_inter = dd.get("n_train_interactions")
            if n_train_inter is not None:
                cd["n_train_interactions"] = n_train_inter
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
    if n_v1_skipped and (verbose or n_v1_skipped > 0):
        print(f"  Skipped {n_v1_skipped} deprecated SupervisedTabular v1 "
              f"results (use --config-filter to include specific v1 models)",
              file=sys.stderr)
    return annotated


def _fill_csv_metric_values(model_groups, metric, verbose=False):
    """Compute a deferred metric for all entries after deduplication.

    Iterates the deduplicated ``model_groups`` and fills
    ``metric_value`` in-place by reading each result's predictions CSV
    (or sidecar JSON for sidecar-cached metrics). This is much faster
    than computing during annotation (before dedup) because duplicate
    results have already been eliminated.

    No-op for metrics already stored in eval_stats JSON.
    """
    if metric not in DEFERRED_METRICS:
        return
    # Collect all (mtk, split, fp) entries for a single progress bar.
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
    source = "sidecar/CSV" if metric in SIDECAR_METRICS else "predictions CSV"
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
    """Pick the config with the highest metric value from *configs*."""
    valid = {fp: e for fp, e in configs.items() if e["metric_value"] is not None}
    if not valid:
        if verbose:
            print(f"  WARNING: {mtk}: {len(configs)} {split_name} configs "
                  f"all lack {metric}", file=sys.stderr)
        return None, None
    best_fp = max(valid, key=lambda fp: valid[fp]["metric_value"])
    return best_fp, valid[best_fp]


def _is_val_test_pairs(entry):
    """Return True if *entry* was trained on val+test profiles."""
    name = _train_pairs_name(entry["result"].get("classifier_details", {}))
    return "val_test_pairs_" in name if name else False


def _build_cross_split_test_index(model_groups):
    """Build cross-split fingerprint lookup for SupervisedTabular test configs.

    For each SupervisedTabular model type, identifies vocab sizes that appear
    in only one split (unclustered) and builds a test index keyed by
    normalized cross-split fingerprints.

    When both ``val_pairs_`` and ``val_test_pairs_`` test variants share the
    same fingerprint (after normalization), the ``val_test_pairs_`` entry is
    preferred (trained on more data).

    Returns
    -------
    dict[str, tuple]
        ``model_type_key → (unclustered_vocabs, test_index, multi_variant_fps)``
        where *test_index* maps cross-split fingerprints to the preferred test
        entry, and *multi_variant_fps* is the set of fingerprints for which
        both training-data variants existed.
    """
    index = {}
    for mtk, splits in model_groups.items():
        if not mtk.startswith("Supervised Tabular"):
            continue
        val_configs = splits["validation"]
        test_configs = splits["test"]
        if not val_configs or not test_configs:
            continue

        # Collect vocab sizes per split
        val_vocabs = set()
        test_vocabs = set()
        for entry in val_configs.values():
            cd = entry["result"].get("classifier_details", {})
            vs = cd.get("vocabulary_size")
            if vs is not None:
                val_vocabs.add(vs)
        for entry in test_configs.values():
            cd = entry["result"].get("classifier_details", {})
            vs = cd.get("vocabulary_size")
            if vs is not None:
                test_vocabs.add(vs)

        # Vocab sizes unique to one split are unclustered
        unclustered = (val_vocabs - test_vocabs) | (test_vocabs - val_vocabs)

        # Build test index keyed by cross-split fingerprint.
        # When two entries collide (val_pairs vs val_test_pairs), prefer
        # val_test_pairs (more training data).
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
                # Prefer val_test_pairs over val_pairs
                if _is_val_test_pairs(entry) and not _is_val_test_pairs(existing):
                    test_index[cfp] = entry
        index[mtk] = (unclustered, test_index, multi_variant_fps)
    return index


def _find_test_match(val_fp, val_entry, test_configs, cross_split_index, mtk):
    """Try exact then cross-split matching to find a test config.

    Returns
    -------
    tuple[entry | None, bool]
        ``(match, had_train_variant)`` — *had_train_variant* is True when the
        match was chosen from multiple training-data variants (val_test_pairs
        preferred over val_pairs).
    """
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


def find_best_results(all_results, metric, verbose=False, config_filters=None,
                      primary_db_hashes=None):
    """Group by model type, pick best validation config, match test.

    Parameters
    ----------
    all_results : list[dict]
        Discovered eval_stats dicts.
    metric : str
        Metric key used for best-config selection.
    verbose : bool
        Print diagnostics to stderr.
    config_filters : dict[str, dict[str, object]] | None
        Pre-selection filters from ``parse_config_filters``.  Keyed by
        ``class_name``; only results matching **all** field constraints
        for their class are retained.  Classes not mentioned pass through.
    primary_db_hashes : dict[str, str] | None
        Mapping of split name to primary db_hash (from
        ``check_data_consistency``).  Used to detect stale-DB results
        when ``--update-symlinks`` is active.

    Returns
    -------
    list[dict]
        One entry per model type with keys: ``model_type_key``,
        ``config_description``, ``val_metrics``, ``test_metrics``,
        ``n_configs``, ``selected_on``, ``val_result``, ``test_result``,
        ``val_stale_db_hash``, ``test_stale_db_hash``.
    """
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
            # Fallback: try next-best val configs until one matches test
            if best_test is None and test_configs:
                original_val = best_val
                matched_fp, matched_val, matched_test, had_train_variant = (
                    _fallback_next_best(
                        val_configs, test_configs, cross_split_index,
                        mtk, metric, best_fp))
                if matched_val is not None:
                    best_val = matched_val
                    best_test = matched_test
                    print(
                        f"  WARNING: {mtk}: best val config "
                        f"({original_val['config_description']}, "
                        f"{metric}="
                        f"{original_val['metric_value']:.4f}) has no "
                        f"matching test config; falling back to next-"
                        f"best matchable config "
                        f"({best_val['config_description']}, "
                        f"{metric}={best_val['metric_value']:.4f})",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"  WARNING: {mtk}: best val config "
                        f"({original_val['config_description']}, "
                        f"{metric}="
                        f"{original_val['metric_value']:.4f}) has no "
                        f"matching test config and no fallback found",
                        file=sys.stderr,
                    )
                    best_val = original_val
            # Log when test match was chosen from multiple training variants
            if best_test is not None and had_train_variant:
                chosen = _train_pairs_name(
                    best_test["result"].get("classifier_details", {})) or "?"
                print(
                    f"  NOTE: {mtk}: test config matched with "
                    f"two training-data variants; using "
                    f"{chosen} (val+test profiles)",
                    file=sys.stderr,
                )
            output_rows.append({
                "model_type_key": mtk,
                "config_description": best_val["config_description"],
                "val_metrics": collect_metrics(
                    best_val["result"], verbose=verbose),
                "test_metrics": (
                    collect_metrics(best_test["result"], verbose=verbose)
                    if best_test else {}),
                "n_configs": n_configs,
                "selected_on": "validation",
                "val_result": best_val["result"],
                "test_result": best_test["result"] if best_test else None,
                "val_stale_db_hash": _stale_db_hash(
                    best_val["result"], "validation",
                    primary_db_hashes),
                "test_stale_db_hash": _stale_db_hash(
                    best_test["result"] if best_test else None, "test",
                    primary_db_hashes),
            })

        elif test_configs:
            _, best_test = _best_from_split(
                test_configs, metric, mtk, "test", verbose)
            if best_test is None:
                continue
            output_rows.append({
                "model_type_key": mtk,
                "config_description": best_test["config_description"],
                "val_metrics": {},
                "test_metrics": collect_metrics(best_test["result"],
                                                verbose=verbose),
                "n_configs": n_configs,
                "selected_on": "test",
                "val_result": None,
                "test_result": best_test["result"],
                "val_stale_db_hash": None,
                "test_stale_db_hash": _stale_db_hash(
                    best_test["result"], "test", primary_db_hashes),
            })

        elif verbose:
            print(f"  WARNING: {mtk}: no validation or test results",
                  file=sys.stderr)

    return output_rows


# ── Symlink management ─────────────────────────────────────────────────────

def _get_run_dir(result):
    """Return the run directory Path from a result dict's ``_file_path``."""
    fp = result.get("_file_path")
    if not fp:
        return None
    return Path(fp).parent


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


def _run_dir_name(result):
    """Extract the run directory basename from a result's ``_file_path``."""
    if not result:
        return None
    fp = result.get("_file_path")
    if not fp:
        return None
    return Path(fp).parent.name


def _write_summary_file(asm_dir, rows, metric, results_dir, symlinks_dir,
                        config_filters_desc=None, candidate_set=PAPER_CANDIDATE_SET):
    """Write a SUMMARY.md file into the all-selected-models directory.

    Contains the markdown summary table, a run-directory listing, and
    metadata about when the selection was made and what filters were applied.
    """
    table = format_markdown(rows, metric, show_config=True, sort_by="val")

    lines = []
    lines.append(f"# Best Model Selection: {symlinks_dir}")
    lines.append("")
    lines.append(f"**Source**: `{results_dir}`  ")
    lines.append(f"**Selection metric**: `{metric}`  ")
    if candidate_set != PAPER_CANDIDATE_SET:
        lines.append(f"**Candidate set**: `{candidate_set}` (files `*_cset-{candidate_set}_*` of each run dir)  ")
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
    sorted_rows = sorted(
        rows,
        key=lambda r: r.get("val_metrics", {}).get(metric) or -999,
        reverse=True,
    )
    for row in sorted_rows:
        label = _model_label(row)
        val_dir = _run_dir_name(row.get("val_result")) or "-"
        test_dir = _run_dir_name(row.get("test_result")) or "-"
        val_cell = f"`{val_dir}`" if val_dir != "-" else "-"
        test_cell = f"`{test_dir}`" if test_dir != "-" else "-"
        lines.append(f"| {label} | {val_cell} | {test_cell} |")
    lines.append("")

    summary_path = asm_dir / "SUMMARY.md"
    summary_path.write_text("\n".join(lines))


def update_symlinks(rows, results_dir, dry_run=False, verbose=False,
                    symlinks_dir="all-selected-models",
                    metric="user_wise_auc", config_filters_desc=None,
                    candidate_set=PAPER_CANDIDATE_SET):
    """Create/update symlinks in a named subdirectory of each split.

    For each best-selected result, creates a relative symlink from
    ``{split}/{symlinks_dir}/{run_dir_name}`` pointing to the run
    directory.  Results from stale DB hashes get a ``_STALE-DB-<hash>``
    suffix on the symlink name.  Also writes a ``SUMMARY.md`` file with
    the best-config selection table.

    Parameters
    ----------
    rows : list[dict]
        Output of ``find_best_results`` (must include ``val_result`` /
        ``test_result`` keys).
    results_dir : Path
        Root results directory (e.g. ``results/goodreads_mystery/``).
    dry_run : bool
        Preview actions without creating/removing symlinks.
    verbose : bool
        Print details for unchanged symlinks.
    symlinks_dir : str
        Name of the symlinks directory inside each split dir
        (default: ``all-selected-models``).
    metric : str
        Selection metric name (for SUMMARY.md metadata).
    config_filters_desc : str or None
        Human-readable description of config filters (for SUMMARY.md).
    candidate_set : str
        Candidate set of the selection (for SUMMARY.md; default ``P``).

    Returns
    -------
    dict
        Summary counts: ``created``, ``removed``, ``unchanged``, ``errors``.
    """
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
                config_filters_desc=config_filters_desc,
                candidate_set=candidate_set)

    return summary


# ── Output formatting ────────────────────────────────────────────────────────

def _fmt(val):
    """Format a metric value for display."""
    return f"{val:.4f}" if val is not None else "-"


def format_markdown(rows, metric, show_config, sort_by):
    """Render *rows* as a GitHub-flavoured markdown table."""
    sort_key = "val_metrics" if sort_by == "val" else "test_metrics"
    rows = sorted(
        rows,
        key=lambda r: r.get(sort_key, {}).get(metric) or -999,
        reverse=True,
    )

    # Build column specs: (header, alignment, extract_fn)
    cols = [("Model", "left", lambda r: _model_label(r))]
    if show_config:
        cols.append(("Config", "left", lambda r: r["config_description"] or "-"))
    for key, label in METRIC_COLUMNS:
        cols.append(
            (f"Val {label}", "right",
             lambda r, k=key: _fmt(r.get("val_metrics", {}).get(k))))
    for key, label in METRIC_COLUMNS:
        cols.append(
            (f"Test {label}", "right",
             lambda r, k=key: _fmt(r.get("test_metrics", {}).get(k))))
    cols.append(("# Configs", "right", lambda r: str(r["n_configs"])))

    # Compute cell values and column widths
    headers = [c[0] for c in cols]
    cell_rows = [[c[2](r) for c in cols] for r in rows]
    widths = [len(h) for h in headers]
    for cells in cell_rows:
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))

    def _pad(text, idx):
        return text.ljust(widths[idx]) if cols[idx][1] == "left" else text.rjust(widths[idx])

    def _sep(idx):
        w = widths[idx]
        if cols[idx][1] == "right":
            return "-" * (w - 1) + ":"
        return "-" * w

    header_line = "| " + " | ".join(_pad(h, i) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join(_sep(i) for i in range(len(cols))) + " |"
    data_lines = [
        "| " + " | ".join(_pad(cell, i) for i, cell in enumerate(cells)) + " |"
        for cells in cell_rows
    ]

    lines = [header_line, sep_line] + data_lines

    # Footnote for test-selected models
    test_selected = [r for r in rows if r["selected_on"] == "test"]
    if test_selected:
        lines.append("")
        lines.append("*\\* Best config selected on test (no validation results available)*")

    return "\n".join(lines)


def _model_label(row):
    """Model name with ``*`` suffix when selected on test instead of val."""
    label = row["model_type_key"]
    if row["selected_on"] == "test":
        label += " *"
    return label


def format_csv(rows, metric, show_config, sort_by):
    """Render *rows* as CSV."""
    sort_key = "val_metrics" if sort_by == "val" else "test_metrics"
    rows = sorted(
        rows,
        key=lambda r: r.get(sort_key, {}).get(metric) or -999,
        reverse=True,
    )

    output = io.StringIO()
    writer = csv.writer(output)

    header = ["Model"]
    if show_config:
        header.append("Config")
    for key, label in METRIC_COLUMNS:
        header.append(f"Val {label}")
    for key, label in METRIC_COLUMNS:
        header.append(f"Test {label}")
    header.extend(["# Configs", "Selected On"])
    writer.writerow(header)

    for row in rows:
        vals = [row["model_type_key"]]
        if show_config:
            vals.append(row["config_description"] or "-")
        for key, _label in METRIC_COLUMNS:
            v = row.get("val_metrics", {}).get(key)
            vals.append(f"{v:.4f}" if v is not None else "")
        for key, _label in METRIC_COLUMNS:
            v = row.get("test_metrics", {}).get(key)
            vals.append(f"{v:.4f}" if v is not None else "")
        vals.append(str(row["n_configs"]))
        vals.append(row["selected_on"])
        writer.writerow(vals)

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
    parser.add_argument(
        "--candidate-set", type=_candidate_set_arg, default=PAPER_CANDIDATE_SET,
        help="Only summarize results for this candidate set (default: P).",
    )
    args = parser.parse_args()

    # Stamp the selection metric onto --symlinks-dir so MRR / NDCG / AUC
    # variants coexist as siblings. Idempotent: already-stamped names pass
    # through unchanged. A non-paper candidate set first gets _cset-<set>.
    args.symlinks_dir = selected_models_dirname(
        candidate_set_dirname(args.symlinks_dir, args.candidate_set), args.metric)

    if not args.results_dir.is_dir():
        print(f"Error: {args.results_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    # Discover
    print(f"Scanning {args.results_dir} ...", file=sys.stderr)
    all_results = discover_results(args.results_dir, verbose=args.verbose)
    if not all_results:
        print("No *eval_stats.json files found.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(all_results)} eval_stats files", file=sys.stderr)

    # One candidate set at a time (P by default: unchanged on trees without other sets)
    all_results = filter_candidate_set(all_results, args.candidate_set, verbose=args.verbose)
    if not all_results:
        print(f"No eval_stats of candidate set {args.candidate_set} found.", file=sys.stderr)
        sys.exit(1)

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
            candidate_set=args.candidate_set,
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
