#!/usr/bin/env python3
"""Extract per-dataset pipeline statistics (interaction counts, API usage of the selected runs) from ``results/``.

Read only: walks ``results/<dataset>/{test,validation}/<symlinks-dir>_sel-<slug>/`` (written by
summarize_best_results.py) and the step-0 split-stats log (``scripts/print_split_stats.py``), and prints one italic
stat line per dataset.

| Quantity | Source |
|---|---|
| eval interactions (test, val) | ``data_details.n_eval_samples`` of a selected run |
| CF train interactions | pool plus profile rows of the selected CF run (below); none without one |
| SupTab train interactions | ``classifier_details.training_stats`` of the selected interaction_mlp test run |
| LLM usage (test, val) | ``api_stats``: ``total_cost``, or calls and tokens for runs of the package (no cost) |

CF pool: ``splits.train.interactions_total`` of the step-0 log, or with a train cap the run's
``n_train_interactions_actual``. Profile rows: its ``n_profile_interactions_actual``, or for older runs the log's
``splits.test.interactions_profile``, marked as an estimate (it counts users that step 1.1 removed).

Run folders named ``_STALE-DB-<hash>`` (another database hash) are skipped; a selected folder with several runs is
refused (``run_eval_stats``).

Usage
-----
    python scripts/results/extract_pipeline_stats.py --all
    python scripts/results/extract_pipeline_stats.py --dataset-dir results/amazon_Digital_Music_gpt-5
    python scripts/results/extract_pipeline_stats.py --all --selection-metric user_wise_ndcg_at_10 \
        --symlinks-dir all-selected-models-cf-train-interactions-1M
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from llms_for_md.utils.user_wise_metrics import (
    RUN_DIRECTORIES, SeveralRuns, run_eval_stats, selected_models_dirname, summary_rows)

DATASETS = [
    "goodreads_fantasy-and-paranormal_gpt-5",
    "goodreads_history-and-biography_gpt-5",
    "goodreads_mystery-thriller-crime_gpt-5",
    "amazon_Toys_Games_gpt-5",
    "amazon_Movies_TV_gpt-5",
    "amazon_Digital_Music_gpt-5",
]


def _parse_summary_md(summary_path: Path) -> dict[str, str]:
    """model -> run folder of a selection's SUMMARY.md Run Directories table, in its test or validation column (from
    the path); runs of another database hash (_STALE-DB-) and '-' left out."""
    column = "Test" if "test" in summary_path.parts else "Validation"
    return {row["Model"]: run for row in summary_rows(summary_path, RUN_DIRECTORIES)
            if (run := row.get(column)) and "STALE-DB" not in run}


def _find_step0_log(dataset_root: Path) -> Path | None:
    """The newest step-0 log (stdout with a JSON body naming the dataset) outside the test/ and validation/ runs."""
    candidates: list[Path] = []
    for p in dataset_root.rglob("log.*.0.out"):
        if any(part in p.parts for part in ("test", "validation")):
            continue
        try:
            with p.open("r") as f:
                head = f.read(1024)
        except OSError:
            continue
        if head.lstrip().startswith("{") and '"dataset"' in head:
            candidates.append(p)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def _cf_train_total(root: Path, runs: dict[str, str], train: dict, split: dict) -> tuple[int, bool] | None:
    """(the training interactions of the selected CF run, whether they are an estimate), or None (unknown): its pool
    (``train.interactions_total`` of the step-0 log for a run without a train cap, else its
    ``data_details.n_train_interactions_actual``) plus the split's profile-interaction rows it was given
    (``n_profile_interactions_actual``: rated or not, including items the model has no factors for; the fold-in uses
    only the rated rows of items with factors). A run that did not record the latter takes ``interactions_profile``
    of the step-0 log, an estimate: it counts the users without a profile that step 1.1 filtered out."""
    key = next((k for k in runs if k.startswith("Collaborative Filtering")), None)
    stats = None if key is None else run_eval_stats(root / runs[key])
    if stats is None:  # no CF run selected, or none in its folder
        return None
    details = _load_json(stats).get("data_details", {})
    capped = details.get("n_train_users") is not None or details.get("n_train_interactions") is not None
    pool = details.get("n_train_interactions_actual") if capped else train.get("interactions_total")
    profile = details.get("n_profile_interactions_actual")
    estimated = profile is None
    profile = split.get("interactions_profile") if estimated else profile
    return None if pool is None or profile is None else (pool + profile, estimated)


def _model_label(model_name: str) -> str:
    """Return the display label for a model name from the SUMMARY.md table."""
    match = re.search(r"\(([^)]+)\)", model_name)
    if match:
        return match.group(1)
    return model_name


def _first_eval_samples(root: Path, runs: dict[str, str]) -> int | None:
    """``n_eval_samples`` of the first selected run that records it."""
    for run in runs.values():
        if (stats := run_eval_stats(root / run)) is not None:
            if (n := _load_json(stats).get("data_details", {}).get("n_eval_samples")) is not None:
                return n
    return None


def _llm_usage_stats(root: Path, runs: dict[str, str], priority: list[str], key: str) -> dict[str, Any]:
    """The model and API usage of the first selected LLM run with eval stats, its models in `priority` first."""
    llms = sorted((k for k in runs if k.startswith("LLM")),
                  key=lambda k: next((i for i, p in enumerate(priority) if p in k), 99))
    for model in llms:
        if (stats := run_eval_stats(root / runs[model])) is not None:
            api = _load_json(stats).get("api_stats", {})
            return {f"llm_{key}_model": _model_label(model), f"llm_{key}_cost": api.get("total_cost"),
                    f"llm_{key}_num_api_calls": api.get("num_api_calls"),
                    f"llm_{key}_tokens": (api.get("total_prompt_tokens"), api.get("total_completion_tokens"))}
    return {}


def _extract_dataset(dataset_root: Path, selection_metric: str = "user_wise_auc",
                     symlinks_dir: str = "all-selected-models") -> dict[str, Any]:
    """Collect all stats for a single dataset and return a dict."""
    out: dict[str, Any] = {"dataset": dataset_root.name}

    variant = selected_models_dirname(symlinks_dir, selection_metric)
    test_root = dataset_root / "test" / variant
    if not test_root.is_dir():
        found = sorted(p.name for p in (dataset_root / "test").glob("all-selected-models*_sel-*") if p.is_dir())
        print(f"WARNING: {dataset_root.name}: no selection directory {variant}; found {', '.join(found) or 'none'} "
              "(pass --symlinks-dir and --selection-metric)", file=sys.stderr)
    val_root = dataset_root / "validation" / variant
    test_summary = test_root / "SUMMARY.md"
    val_summary = val_root / "SUMMARY.md"
    test_runs = _parse_summary_md(test_summary) if test_summary.exists() else {}
    val_runs = _parse_summary_md(val_summary) if val_summary.exists() else {}
    out["_test_runs"] = test_runs
    out["_val_runs"] = val_runs

    # -- SupTab (interaction_mlp): n_positive + n_eval_samples (test) ------------
    suptab_key = next((k for k in test_runs if "interaction_mlp" in k), None)
    if suptab_key:
        rd = test_root / test_runs[suptab_key]
        ef = run_eval_stats(rd)
        if ef is not None:
            data = _load_json(ef)
            ts = data.get("classifier_details", {}).get("training_stats", {})
            out["suptab_n_positive"] = ts.get("n_positive")
            out["suptab_n_negative"] = ts.get("n_negative")
            out["suptab_n_samples"] = ts.get("n_samples")
            out["suptab_scoring_function"] = ts.get("scoring_function")
            out["test_n_eval_samples"] = data.get("data_details", {}).get("n_eval_samples")

    for key, root, runs in (("test_n_eval_samples", test_root, test_runs), ("val_n_eval_samples", val_root, val_runs)):
        if out.get(key) is None and (n := _first_eval_samples(root, runs)) is not None:
            out[key] = n  # test: only when the SupTab run did not record it
    out |= _llm_usage_stats(test_root, test_runs, ["(gpt-5)", "(gpt-5-mini)"], "test")
    out |= _llm_usage_stats(val_root, val_runs, ["(gpt-5-mini)", "(gpt-5)"], "val")

    # -- CF train interactions: the selected CF run's, with the step-0 log JSON for what it did not record ---------
    log = _find_step0_log(dataset_root)
    data = None
    if log is not None:
        try:
            data = _load_json(log)
        except json.JSONDecodeError:
            pass
    splits = {} if data is None else data.get("eval_split", {}).get("splits", {})
    train, test, val = (splits.get(name, {}) for name in ("train", "test", "validation"))
    for key, split, root, runs in (("cf_train_test", test, test_root, test_runs),
                                   ("cf_train_val", val, val_root, val_runs)):
        if (total := _cf_train_total(root, runs, train, split)) is not None:
            out[key], out[f"{key}_estimated"] = total
    if data is not None:
        out["_val_total"] = val.get("interactions_total")
        out["_test_profile"] = test.get("interactions_profile")
        out["_step0_log"] = str(log.relative_to(dataset_root.parent))

    # -- Sanity check: SupTab n_positive should not EXCEED val_total + test_profile.
    # Downward deviations are legitimate (some configs use user_source=validation only,
    # which is a subset); upward deviations would indicate data leakage.
    if (
        out.get("suptab_n_positive") is not None
        and out.get("_val_total") is not None
        and out.get("_test_profile") is not None
    ):
        expected = out["_val_total"] + out["_test_profile"]
        actual = out["suptab_n_positive"]
        if actual > expected * 1.05:
            deviation = (actual - expected) / expected
            print(
                f"WARNING [{dataset_root.name}]: SupTab n_positive={actual} "
                f"exceeds expected val_total+test_profile={expected} "
                f"by {deviation:.1%} — possible data leak",
                file=sys.stderr,
            )

    return out


def _fmt_int(n: Any) -> str:
    if n is None:
        return "—"
    return f"{int(n):,}"


def _fmt_cost(c: Any) -> str:
    if c is None:
        return "—"
    return f"${float(c):,.2f}"


def _llm_usage(stats: dict[str, Any], key: str) -> str:
    """The cost of a finished LLM run; for runs of the package, which record no prices (total_cost null), its API
    calls and token totals."""
    cost = stats.get(f"llm_{key}_cost")
    if cost is not None:
        return _fmt_cost(cost) + (" (0 API calls, cached)" if cost == 0 else "")
    calls = stats.get(f"llm_{key}_num_api_calls")
    prompt, completion = stats.get(f"llm_{key}_tokens") or (None, None)
    if calls is None:
        return "cost not recorded"
    tokens = (f", {_fmt_int(prompt)} prompt and {_fmt_int(completion)} completion tokens"
              if prompt is not None and completion is not None else "")
    return f"{_fmt_int(calls)} API calls{tokens} (cost not recorded)"


def _render_line(stats: dict[str, Any]) -> str:
    """Render the per-dataset italic stats line."""
    parts: list[str] = []

    test_n = stats.get("test_n_eval_samples")
    val_n = stats.get("val_n_eval_samples")
    if test_n:
        parts.append(f"test eval interactions {_fmt_int(test_n)}")
    if val_n:
        parts.append(f"val eval interactions {_fmt_int(val_n)}")

    cf = stats.get("cf_train_test")
    if cf:
        estimate = " (estimate: may include users removed at step 1.1)" if stats.get("cf_train_test_estimated") else ""
        parts.append(f"CF train interactions {_fmt_int(cf)}{estimate}")

    n_pos = stats.get("suptab_n_positive")
    n_neg = stats.get("suptab_n_negative")
    if n_pos and n_neg:
        parts.append(
            f"SupTab (interaction_mlp) train interactions: "
            f"{_fmt_int(n_pos)} positive + {_fmt_int(n_neg)} negative"
        )
    elif n_pos:
        parts.append(f"SupTab (interaction_mlp) train interactions {_fmt_int(n_pos)}")

    llm_bits = [f"{key} LLM ({stats[f'llm_{key}_model']}) {_llm_usage(stats, key)}"
                for key in ("test", "val") if stats.get(f"llm_{key}_model")]
    if llm_bits:
        parts.append("; ".join(llm_bits))

    if not parts:
        return "*Pipeline stats: (no data available yet).*"

    return "*Pipeline stats: " + "; ".join(parts) + ".*"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Process all known datasets")
    group.add_argument("--dataset-dir", type=Path, help="Single dataset directory under results/")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--model-suffix", default="gpt-5",
        help="With --all, use this model suffix for each of the six datasets (default gpt-5).",
    )
    parser.add_argument(
        "--format",
        choices=("line", "json", "verbose"),
        default="line",
        help="Output format: 'line' (markdown stat line), 'json' (full dict), 'verbose' (both).",
    )
    parser.add_argument(
        "--selection-metric", default="user_wise_auc",
        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
        help=("Selection metric used to pick the on-disk SUMMARY.md "
              "(default: user_wise_auc). The variant dir name is auto-derived "
              "as `<symlinks-dir>_sel-<slug>` to match the convention "
              "written by summarize_best_results.py."),
    )
    parser.add_argument("--symlinks-dir", default="all-selected-models",
                        help="--symlinks-dir of summarize_best_results.py, e.g. "
                             "all-selected-models-cf-train-interactions-1M (default: all-selected-models)")
    args = parser.parse_args()

    if args.all:
        dataset_dirs = [
            args.results_root / (d.removesuffix("_gpt-5") + f"_{args.model_suffix}")
            for d in DATASETS
        ]
    else:
        dataset_dirs = [args.dataset_dir]

    results: list[dict[str, Any]] = []
    for d in dataset_dirs:
        if not d.exists():
            print(f"WARNING: dataset dir not found: {d}", file=sys.stderr)
            continue
        try:
            stats = _extract_dataset(d, args.selection_metric, args.symlinks_dir)
        except SeveralRuns as error:
            sys.exit(f"error: {error}")
        results.append(stats)

    if args.format == "json":
        # Drop underscore-prefixed internal fields
        clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
        print(json.dumps(clean, indent=2, default=str))
        return

    for stats in results:
        print(f"### {stats['dataset']}")
        print(_render_line(stats))
        if args.format == "verbose":
            print("```json")
            clean = {k: v for k, v in stats.items() if not k.startswith("_")}
            print(json.dumps(clean, indent=2, default=str))
            print("```")
        print()


if __name__ == "__main__":
    main()
