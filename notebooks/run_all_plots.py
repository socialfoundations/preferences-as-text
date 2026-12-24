#!/usr/bin/env python
"""Generate per-dataset plots for all active datasets and selection variants.

Usage:
    cd notebooks && python run_all_plots.py
    cd notebooks && python run_all_plots.py --variants all-selected-models-cf-train-interactions-100K
    cd notebooks && python run_all_plots.py --datasets goodreads_mystery-thriller-crime_gpt-5
    cd notebooks && python run_all_plots.py --model-suffix gpt-6 \
        --results-root <results dir> \
        --imgs-root <images dir> \
        --llm-model-names bifrost/gpt-6.1-sol bifrost/gpt-6-luna
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import main_paper_plots as mpp  # noqa: E402
from llms_for_md.figures import plotting  # noqa: E402

RESULTS_ROOT = Path(__file__).parent.parent / "results"

ACTIVE_DATASETS = [
    "goodreads_fantasy-and-paranormal_gpt-5",
    "goodreads_history-and-biography_gpt-5",
    "goodreads_mystery-thriller-crime_gpt-5",
    "amazon_Toys_Games_gpt-5",
    "amazon_Movies_TV_gpt-5",
    "amazon_Digital_Music_gpt-5",
]

SPLITS = ["validation", "test"]


METRICS = ["roc_auc", "ndcg_at_10", "precision_at_10", "mean_reciprocal_rank", "recall_at_10"]


def run_plots(bundle: plotting.ResultsBundle) -> None:
    """Generate standard plots for a single results bundle."""
    import matplotlib.pyplot as plt

    for metric in METRICS:
        for plot_fn, plot_kwargs in [
            (mpp.plot_metric_moving_average, dict(
                max_interactions=80, window_size=20, title=None)),
            (mpp.plot_metric_by_profile_groups, dict(ci=90)),
        ]:
            try:
                plot_fn(bundle, metric_name=metric, savefig=True, **plot_kwargs)
            except Exception as exc:
                print(f"    skip {plot_fn.__name__}({metric}): {exc}")
            plt.close("all")


def run_cf_variants_plots(
    bundle: plotting.ResultsBundle, results_dir: Path
) -> None:
    """Generate CF-variants sweeps (factors at fixed alpha, alpha at fixed factors)."""
    import matplotlib.pyplot as plt

    for sweep in ("factors", "alpha"):
        try:
            mpp.plot_cf_variants_moving_average(
                results_dir=results_dir,
                sweep=sweep,
                images_dir=bundle.images_dir,
                eval_split=bundle.eval_split,
                max_interactions=80,
                window_size=20,
                savefig=True,
            )
        except Exception as exc:
            print(f"    skip cf-variants {sweep}-sweep: {exc}")
        plt.close("all")


def default_datasets(model_suffix: str = "gpt-5") -> list[str]:
    """ACTIVE_DATASETS with the '_gpt-5' suffix swapped for '_<model_suffix>'."""
    return [
        ds.removesuffix("_gpt-5") + f"_{model_suffix}" if ds.endswith("_gpt-5") else ds
        for ds in ACTIVE_DATASETS
    ]


def plot_results_dir(results_dir: Path, *, omit_unsupervised_tabular: bool) -> None:
    """Load one ``<ds>/<split>/<variant>`` results dir and render its plots."""
    bundle = mpp.load_results_bundle(
        dataset_name=results_dir,
    )
    if not bundle.model_predictions:
        print("  WARNING: no model predictions loaded, skipping")
        return

    if omit_unsupervised_tabular:
        unsup_key = "TabularClassifier"
        if unsup_key in bundle.model_predictions:
            del bundle.model_predictions[unsup_key]
            if unsup_key in bundle.pretty_model_names:
                del bundle.pretty_model_names[unsup_key]

    print(f"  Models: {list(bundle.pretty_model_names.values())}")
    print(f"  Images: {bundle.images_dir}")
    run_plots(bundle)
    run_cf_variants_plots(bundle, results_dir)
    print("  Done.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Dataset directory names to plot (default: all active, with "
             "the '_gpt-5' ones renamed per --model-suffix)",
    )
    parser.add_argument(
        "--results-root", type=Path, default=RESULTS_ROOT,
        help="Root results/ directory (default: the repo's results/).",
    )
    parser.add_argument(
        "--imgs-root", type=Path, default=None,
        help="Root imgs/ directory; plots mirror <results-root>/<ds>/<split>/"
             "<variant> under it (default: the repo's imgs/).",
    )
    parser.add_argument(
        "--model-suffix", default="gpt-5",
        help="Suffix swapped in for '_gpt-5' in the default dataset list "
             "(default: gpt-5, i.e. unchanged). E.g. gpt-6.",
    )
    parser.add_argument(
        "--llm-model-names", nargs="+", default=None,
        help="Extra LLM model_name(s) whose 'Text (<model>)' label is shown "
             "as plain 'Text' (e.g. bifrost/gpt-6.1-sol bifrost/gpt-6-luna).",
    )
    parser.add_argument(
        "--variants", nargs="+",
        default=["all-selected-models-cf-train-interactions-1M"],
        help=(
            "Selection variant base name(s) (default: 1M interactions). "
            "The --selection-metric value is auto-appended as `_sel-<slug>` "
            "(default 'user_wise_ndcg_at_10' -> '_sel-ndcg-at-10'). Already-stamped names "
            "are accepted idempotently."
        ),
    )
    parser.add_argument(
        "--splits", nargs="+", default=SPLITS,
        help="Data splits to plot (default: validation test)",
    )
    parser.add_argument(
        "--omit-unsupervised-tabular",
        action="store_true",
        help="Omit the Unsupervised Tabular model from all rendered plots.",
    )
    parser.add_argument(
        "--discretize-scores",
        action="store_true",
        help=(
            "Round per-model 'score' columns to 11 bins (0.0, 0.1, ..., 1.0) "
            "at load time (num_thresholds=10). "
            "Off by default."
        ),
    )
    parser.add_argument(
        "--selection-metric",
        default="user_wise_ndcg_at_10",
        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
        help=(
            "Model-selection metric used when picking the val-best variant "
            "(default: user_wise_ndcg_at_10). Non-default values are stamped into "
            "the imgs/ subdirectory name as '_sel-<slug>'."
        ),
    )
    args = parser.parse_args()

    results_root = args.results_root
    args.datasets = args.datasets or default_datasets(args.model_suffix)
    plotting.configure_results_layout(
        results_root=results_root, imgs_root=args.imgs_root,
        model_suffix=args.model_suffix)
    mpp.register_text_llm_names(args.llm_model_names)

    mpp.DISCRETIZE_SCORES = args.discretize_scores
    mpp.SELECTION_METRIC_OVERRIDE = args.selection_metric
    # Stamp the selection metric onto each variant so the dir name matches
    # the on-disk symlinks dir written by summarize_best_results.py.
    args.variants = mpp._auto_suffix_variants(args.variants, args.selection_metric)

    for ds in args.datasets:
        for variant in args.variants:
            for split in args.splits:
                results_dir = results_root / ds / split / variant
                if not results_dir.is_dir():
                    print(f"SKIP (not found): {results_dir.relative_to(results_root)}")
                    continue

                label = f"{ds}/{split}/{variant}"
                print(f"\n{'=' * 60}")
                print(f"Plotting: {label}")
                print(f"{'=' * 60}")

                try:
                    plot_results_dir(
                        results_dir,
                        omit_unsupervised_tabular=args.omit_unsupervised_tabular)
                except Exception as exc:
                    print(f"  ERROR: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
