"""Evaluate a paper model on a dataset directory and write its result files.

`evaluate` scores a split with `llms_for_md.experiments` and writes `<prefix>_eval_stats.json` and
`<prefix>_predictions.csv` (the layout of the paper's results/ folders): pooled and per-user metrics of the
probability pairs [1 - p, p] (`llms_for_md.metrics.compute_metrics`), the model's details, the data details, and one
CSV row per candidate. Users, and each user's candidates, keep the order of the candidates table.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from textprefbench import datasets, fileio, identity
from textprefbench.errors import InputError

from llms_for_md import experiments
from llms_for_md.metrics import compute_metrics
from llms_for_md.pipeline.commons import get_results_file_prefix
from llms_for_md.utils import hash_dict

if TYPE_CHECKING:
    from textprefbench.data import Benchmark

logger = logging.getLogger(__name__)
# The tables of a dataset directory that fix what an evaluation measures (`data_details.db_hash`).
EVAL_TABLES = (("candidates", "train"), ("candidates", "test"), ("history", "train"), ("history", "test"),
               ("interactions", "pool"))
USER_WISE = ("precision_at_10", "accuracy", "auc")  # the per-user means stored in eval_metrics
COUNTED = ("n_eval_samples", "n_invalid_eval_samples")  # data_details computed here, not passed in
WRITTEN = ("predictions_path", "eval_stats_path")       # eval-stats keys added when the files are written


def results_file_prefix(model_name: str, split: str) -> str:
    """`<timestamp>_<model>_<validation|test>`: the paper's file prefix (split train is its validation split)."""
    return f"{get_results_file_prefix(model_name)}_{experiments.PAPER_SPLITS[split]}"


def dataset_details(bench: Benchmark, dataset: str, split: str, candidates: pd.DataFrame) -> dict[str, Any]:
    """What identifies the evaluation data, independent of the Parquet writer: the dataset, the content digest
    (`textprefbench.identity.table_digest`) of the split's candidates, `db_hash` (8 hex digits of the digests of the
    protocol's tables, EVAL_TABLES) and `user_ids_hash` (of the evaluated users, sorted); then, as the paper's split
    recorded them, `n_test_users` and `n_validation_users` (the users of the test and train candidates) and, when
    the directory holds the pool, `n_users` (pool users plus both) and `n_pool_users`. The CF scaling figures take
    the pool size as n_users - n_test_users - n_validation_users."""
    digests = {}
    for table, part in EVAL_TABLES:
        rel = datasets.table_path(dataset, table, part)
        if rel in bench.manifest["files"]:
            digests[rel] = identity.table_digest(bench.file(rel))  # the file is checked against MANIFEST.json
    users = sorted(map(str, pd.unique(candidates.user_id.to_numpy(dtype=object))))
    details = {"dataset": dataset, "candidates_digest": digests[datasets.table_path(dataset, "candidates", split)],
               "db_hash": hash_dict(digests), "user_ids_hash": hash_dict({"users": users})}
    counts = {name: _n_users(bench, digests, datasets.table_path(dataset, table, part))
              for name, table, part in (("n_test_users", "candidates", "test"),
                                        ("n_validation_users", "candidates", "train"),
                                        ("n_pool_users", "interactions", "pool"))}
    if None not in counts.values():
        details["n_users"] = sum(counts.values())
    return details | {name: value for name, value in counts.items() if value is not None}


def _n_users(bench: Benchmark, digests: Mapping[str, str], rel: str) -> int | None:
    """The number of distinct users of table `rel` (checked, it is in `digests`), or None if the directory lacks
    it."""
    import pyarrow.compute as pc

    if rel not in digests:
        return None
    return int(pc.count_distinct(datasets.read_parquet(bench.file(rel), columns=["user_id"]).column(0)).as_py())


def _pairs(values: np.ndarray) -> np.ndarray:
    """[1 - p, p] per value, in the dtype of `values`."""
    return np.stack([1 - values, values], axis=1)


def save_user_interactions_eval_artifacts(*, candidates: pd.DataFrame, scores: np.ndarray,
                                          num_profile_interactions: Mapping[str, int], classifier_details: dict,
                                          data_details: dict, results_dir: Path, results_file_prefix: str,
                                          eval_split: str, dataset_dir: Path | None = None,
                                          extra_eval_stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute the metrics of `scores` (one per row of `candidates`: user_id, item_id, label) and write
    `<prefix>_predictions.csv` and `<prefix>_eval_stats.json` under `results_dir`; returns the eval stats.

    Rows with a NaN score are left out of the metrics and the CSV (counted as n_invalid_eval_samples).
    `num_profile_interactions`: user_id -> number of profile interactions. `data_details` must not hold the
    counts computed here (COUNTED). `extra_eval_stats`: more top-level keys (they must not collide with the
    standard ones, WRITTEN included). Both files are written atomically and 0600 (`fileio.write_private`: a failed
    write is `errors.unwritable`), the eval stats last."""
    if clash := [key for key in COUNTED if key in data_details]:
        raise InputError(f"data_details key {clash[0]!r} is computed from the scores: leave it out")
    scores = np.asarray(scores)
    if scores.ndim != 1 or len(scores) != len(candidates):
        raise InputError(f"scores must hold one value per candidate row ({len(candidates)}), not shape "
                         f"{scores.shape}")
    labels = candidates.label.to_numpy(dtype=np.int64)
    users = candidates.user_id.to_numpy(dtype=object)
    codes, order = pd.factorize(users)
    rows_of = experiments.user_rows(users)
    flat_labels, flat_preds = _pairs(labels), _pairs(scores)
    valid = ~np.isnan(flat_preds).any(axis=1)
    n_invalid = int((~valid).sum())
    if n_invalid:
        logger.error("Filtered out %d sample(s) with NaN predictions", n_invalid)
    eval_metrics = compute_metrics(y_true=flat_labels[valid], y_pred=flat_preds[valid])
    user_wise = [compute_metrics(y_true=flat_labels[rows], y_pred=flat_preds[rows], precision_at_k=10)
                 for rows in (rows[valid[rows]] for rows in rows_of)]
    for name in USER_WISE:
        eval_metrics[f"user_wise_{name}"] = float(np.mean([m[name] for m in user_wise]))
    profile_counts = [int(num_profile_interactions.get(user, 0)) for user in order]
    results_dir = Path(results_dir)
    eval_stats = {
        "eval_metrics": eval_metrics,
        "user_wise_metrics": user_wise,
        "user_num_profile_interactions": profile_counts,
        "classifier_details": classifier_details,
        "data_details": {"n_eval_samples": int(valid.sum()), "n_invalid_eval_samples": n_invalid, **data_details},
        "results_dir": results_dir.as_posix(),
        "results_file_prefix": results_file_prefix,
        "eval_split": eval_split,
        "dataset_dir": Path(dataset_dir).as_posix() if dataset_dir is not None else None,
    }
    for key, value in (extra_eval_stats or {}).items():
        if key in eval_stats or key in WRITTEN:
            raise InputError(f"extra_eval_stats key {key!r} collides with a standard eval-stats key")
        eval_stats[key] = value

    shown = flat_preds[valid]
    shown_labels = labels[valid]
    predictions = pd.DataFrame({
        "class_label": shown_labels,
        "class_pred": np.argmax(shown, axis=1),
        "score": shown[:, 1].astype(np.float64),
        "confidence": shown[np.arange(len(shown)), shown_labels].astype(np.float64),
        "user_id": users[valid],
        "num_profile_interactions": [profile_counts[k] for k in codes[valid]],
        "item_id": candidates.item_id.to_numpy(dtype=object)[valid],
        "label": shown_labels,
    })
    fileio.check_private(results_dir, "the results directory", "write it elsewhere")  # predictions name users
    preds_path = results_dir / f"{results_file_prefix}_predictions.csv"
    # through a temporary file: a job killed mid-write leaves no partial file (*eval_stats.json marks a finished run)
    fileio.write_private(preds_path, lambda path: predictions.to_csv(path, index=False), within=results_dir)
    eval_stats["predictions_path"] = preds_path.as_posix()
    stats_file = results_dir / f"{results_file_prefix}_eval_stats.json"
    eval_stats["eval_stats_path"] = stats_file.as_posix()
    fileio.write_private(stats_file, lambda path: path.write_text(json.dumps(eval_stats, indent=4), encoding="utf-8"),
                         within=results_dir)
    logger.info("Saved evaluation stats to `%s`", stats_file.as_posix())
    print(f"Saved evaluation stats to `{stats_file.as_posix()}`")
    return eval_stats


def evaluate(model_name: str, bench: Benchmark, dataset: str, split: str, params: Mapping | None = None, *,
             results_dir: Path, out: Path | None = None, data_details: Mapping[str, Any] | None = None,
             extra_eval_stats: dict[str, Any] | None = None, prefix: str | None = None,
             n_eval_users: int | None = None, eval_seed: int = experiments.PAPER_SEED,
             steal_lock: bool = False) -> dict[str, Any]:
    """Score `split` of `dataset` with `model_name` (`experiments.run`; `out`: the run folder of an API LLM) and
    write its result files under `results_dir` (prefix `results_file_prefix` unless given); returns the eval stats.

    `n_eval_users`, `eval_seed`: evaluate the paper's subsample of the split's users (`experiments.eval_candidates`;
    the job files' n_eval_users and seed). The scored rows, their users and `user_ids_hash` are the subsample's.
    `steal_lock`: as in `experiments.run`.

    data_details = n_eval_samples, n_invalid_eval_samples, `dataset_details`, then `data_details` (e.g. the train
    cap asked for, n_train_interactions), then what the model adds: n_train_interactions_actual and
    n_train_users_actual whenever `params["train_users"]` is given (the paper recorded them only for an
    n_train_interactions cap), n_eval_users and eval_users_seed with a subsample. The model's top-level additions
    (`api_stats` of an API LLM) join `extra_eval_stats`."""
    fileio.check_private(results_dir, "the results directory", "write it elsewhere")  # before any request
    scored = experiments.run(model_name, bench, dataset, split, params, out=out, n_eval_users=n_eval_users,
                             eval_seed=eval_seed, steal_lock=steal_lock)
    candidates = scored.candidates
    history = bench.history(dataset, split)
    counts = history.groupby("user_id", sort=False).size()
    details = {**dataset_details(bench, dataset, split, candidates), **dict(data_details or {}),
               **scored.data_details}
    extra = dict(extra_eval_stats or {})
    if clash := sorted(set(extra) & set(scored.stats)):
        raise InputError(f"extra_eval_stats key {clash[0]!r} is written by the model ({model_name})")
    return save_user_interactions_eval_artifacts(
        candidates=candidates, scores=scored.scores, num_profile_interactions=counts.to_dict(),
        classifier_details=scored.details, data_details=details, results_dir=results_dir,
        results_file_prefix=prefix or results_file_prefix(model_name, split),
        eval_split=experiments.PAPER_SPLITS[split], dataset_dir=bench.root,
        extra_eval_stats={**extra, **scored.stats})
