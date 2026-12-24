"""Build the main and supplementary results tables from selected predictions.

For the paper's two results tables and the ensembles-only summary, use

    python notebooks/build_ensemble_tables.py --cf-variants all \
        --results-root <results dir> --output-dir <table dir>

Each file contains the tabular environment. Captions and labels are in the manuscript.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import namedtuple
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

# Make `notebooks/` directory importable so `from main_paper_plots import ...` works whether the script is run
# from the repo root or from inside notebooks/.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from llms_for_md.figures import plotting  # noqa: E402
from llms_for_md.utils.user_wise_metrics import find_predictions_csv  # noqa: E402
from main_paper_plots import (  # noqa: E402
    _apply_variant,
    _auto_suffix_variants,
    _multi_dataset_images_dir,
)


# Two dataset groups, AZ on top (matches the paper's combined-table layout).
AZ_DATASETS: list[tuple[str, str]] = [
    ("amazon_toys_games", "AZ Toys\\&Games"),
    ("amazon_movies_tv", "AZ Movies\\&TV"),
    ("amazon_digital_music", "AZ Music"),
]
GR_DATASETS: list[tuple[str, str]] = [
    ("goodreads_history", "GR History"),
    ("goodreads_fantasy", "GR Fantasy"),
    ("goodreads_mystery", "GR Thriller"),
]
DATASET_GROUPS: list[list[tuple[str, str]]] = [AZ_DATASETS, GR_DATASETS]
ALL_DATASETS: list[tuple[str, str]] = AZ_DATASETS + GR_DATASETS

# (metric_fn_name, header_label) — short labels to fit the data columns.
# NOTE: Precision@10 is intentionally omitted: every eval user has exactly 10
# held-out positives in a 50-item candidate set,
# so per-user Precision@10 == Recall@10 exactly (same denominator, k=10).
# Reporting both would duplicate the column.
METRICS: list[tuple[str, str]] = [
    ("ndcg_at_10", "NDCG"),
    ("mean_reciprocal_rank", "MRR"),
    ("roc_auc", "AUC"),
    ("recall_at_10", "R@10"),
]

# Internal row keys (must match what ``augment_bundle_with_ensembles`` and
# the "Text (gpt-...)" -> "Text" relabel produce).
# Rows are listed top-to-bottom as they appear in the rendered tables: the
# order is inverted from the natural model-complexity order, so the richest
# model (3-way ensemble / Text) sits at the top and the Popularity baseline
# at the bottom.
BASE_ROWS: list[str] = [
    "Text",
    "Categorical",
    "Interactions",
    "Popularity",
]
ENSEMBLE_ROWS: list[str] = [
    "Text + Interactions + Categorical",
    "Interactions + Categorical",
    "Text + Categorical",
    "Text + Interactions",
    "Text",
]
# Combined table: ensembles on top, base models below (full reversal of the
# previous base-then-ensembles order).
COMBINED_ROWS: list[str] = [
    "Text + Interactions + Categorical",
    "Interactions + Categorical",
    "Text + Categorical",
    "Text + Interactions",
] + BASE_ROWS

# Single-CF runs use one label column. The paper separates models and settings.
COMBINED_ROW_LABELS = list(COMBINED_ROWS)
BASE_ROW_LABELS = list(BASE_ROWS)
ENSEMBLE_ROW_LABELS = list(ENSEMBLE_ROWS)


# ── CF (Interactions) variant expansion ──────────────────────────────────────
# With ``--cf-variants all`` the single "Interactions" row is replaced by four
# CF rows: {100K, 1M} train interactions x {tuned, default HP}. The TUNED rows
# are the val-best CF config (selected on the table's --selection-metric, i.e.
# validation NDCG@10 by default) loaded from the dedicated
# ``all-selected-models-cf-train-interactions-<cap>_sel-<slug>`` variant dirs.
# The DEFAULT-HP rows (out-of-the-box ALS: factors=100, reg=0.01, alpha=1.0,
# iters=15) have no validation side / selection dir, so they are located by
# scanning each dataset's test/ for the CF run whose recorded
# ``data_details.n_train_interactions`` equals the cap and whose model_kwargs
# match the ALS defaults.
CFVariant = namedtuple(
    "CFVariant", ["key", "label", "cap_str", "cap_int", "tuned"]
)
# Top-to-bottom order of the CF-variant rows: largest training size first
# (1M above 100K), and within a size the tuned row sits above the default-HP
# row.
CF_VARIANTS: list[CFVariant] = [
    CFVariant("__cf_1m_tuned__", "Interactions @1M (tuned)",
              "1M", 1_000_000, True),
    CFVariant("__cf_1m_default__", "Interactions @1M (default HP)",
              "1M", 1_000_000, False),
    CFVariant("__cf_100k_tuned__", "Interactions @100K (tuned)",
              "100K", 100_000, True),
    CFVariant("__cf_100k_default__", "Interactions @100K (default HP)",
              "100K", 100_000, False),
]
CF_VARIANT_BY_KEY: dict[str, CFVariant] = {v.key: v for v in CF_VARIANTS}

# Out-of-the-box ALS hyperparameters (https://benfred.github.io/implicit/).
DEFAULT_CF_HP: dict = {
    "factors": 100, "regularization": 0.01, "alpha": 1.0, "iterations": 15,
}

# Cache of loaded CF-variant bundles, keyed by (dataset_key, variant, metric).
_CF_BUNDLE_CACHE: dict = {}


def _load_dataset(
    dataset_key: str,
    *,
    variant: str,
    selection_metric: str,
) -> tuple[plotting.ResultsBundle, dict[str, str]]:
    """Load a results bundle (augmented with ensembles) for ``dataset_key``.

    Returns (bundle, pretty_to_key) where ``pretty_to_key`` maps the
    paper-facing labels (``Text``, ``Interactions``, ``Categorical``,
    ``Text + Interactions``, ...) to the internal model keys used in
    ``bundle.model_predictions``.
    """
    stamped = _auto_suffix_variants([variant], selection_metric)[0]
    results_path = _apply_variant(dataset_key, stamped)

    bundle = plotting.load_results_bundle(
        dataset_name=results_path,
        selection_metric=selection_metric,
        create_images_dir=False,
    )
    bundle = plotting.augment_bundle_with_ensembles(bundle)

    pretty_to_key: dict[str, str] = {}
    for key, pretty in bundle.pretty_model_names.items():
        # "Text (gpt-5)" -> "Text" (matches main_paper_plots label_overrides).
        if pretty.startswith("Text (") and pretty.endswith(")"):
            pretty_to_key.setdefault("Text", key)
        pretty_to_key.setdefault(pretty, key)
    return bundle, pretty_to_key


def _is_default_cf_hp(model_kwargs: Mapping) -> bool:
    """True iff ``model_kwargs`` are the out-of-the-box ALS defaults.

    Requiring ``iterations == 15`` is what distinguishes a default-HP sweep
    run from a grid-search run (which always uses ``iterations == 100``),
    even if the grid happened to also sweep ``alpha == 1.0``.
    """
    try:
        return (
            int(model_kwargs.get("factors")) == DEFAULT_CF_HP["factors"]
            and float(model_kwargs.get("regularization")) == DEFAULT_CF_HP["regularization"]
            and float(model_kwargs.get("alpha")) == DEFAULT_CF_HP["alpha"]
            and int(model_kwargs.get("iterations")) == DEFAULT_CF_HP["iterations"]
        )
    except (TypeError, ValueError):
        return False


def _find_default_cf_predictions(
    test_dir: Path, cap: int
) -> pd.DataFrame | None:
    """Find the default-HP CF run at ``n_train_interactions == cap`` under
    ``test_dir`` and return its predictions DataFrame (or None).

    Scans only direct child run dirs (``test/<run>/*eval_stats.json``); the
    ``all-selected-models*`` symlink dirs hold their eval_stats one level
    deeper so they are not matched here. Dedupes by realpath defensively.
    """
    pattern = str(test_dir / "*" / "*collaborative_filtering*eval_stats.json")
    seen: set[str] = set()
    for es in sorted(glob.glob(pattern), reverse=True):  # most recent first
        real = os.path.realpath(es)
        if real in seen:
            continue
        seen.add(real)
        try:
            data = json.loads(Path(es).read_text())
        except (OSError, ValueError):
            continue
        dd = data.get("data_details", {}) or {}
        mk = (data.get("classifier_details", {}) or {}).get("model_kwargs", {}) or {}
        if dd.get("n_train_interactions") != cap or not _is_default_cf_hp(mk):
            continue
        preds = find_predictions_csv(Path(es))
        return pd.read_csv(preds, index_col=False) if preds is not None else None
    return None


def _cf_bundle(
    dataset_key: str, cap_str: str, selection_metric: str
) -> tuple[plotting.ResultsBundle, dict[str, str]]:
    """Load (and cache) the CF-cap variant bundle for the tuned CF rows."""
    variant = f"all-selected-models-cf-train-interactions-{cap_str}"
    cache_key = (dataset_key, variant, selection_metric)
    if cache_key not in _CF_BUNDLE_CACHE:
        _CF_BUNDLE_CACHE[cache_key] = _load_dataset(
            dataset_key + "_test",
            variant=variant,
            selection_metric=selection_metric,
        )
    return _CF_BUNDLE_CACHE[cache_key]


def _load_cf_predictions(
    dataset_key: str, spec: CFVariant, *, selection_metric: str
) -> pd.DataFrame | None:
    """Return the per-user predictions DataFrame for one CF variant.

    Tuned rows come from the ``all-selected-models-cf-train-interactions-<cap>``
    variant dir (val-best on ``selection_metric``); default-HP rows are located
    by scanning the dataset's test/ directory.
    """
    if spec.tuned:
        bundle, pretty_to_key = _cf_bundle(
            dataset_key, spec.cap_str, selection_metric
        )
        key = pretty_to_key.get("Interactions")
        if key is None or key not in bundle.model_predictions:
            return None
        return bundle.model_predictions[key]

    res = _apply_variant(dataset_key + "_test", "__cf_probe__")
    if not isinstance(res, Path):
        return None
    return _find_default_cf_predictions(res.parent, spec.cap_int)


def _row_predictions(
    dataset_key: str,
    rows: Sequence[str],
    bundle: plotting.ResultsBundle,
    pretty_to_key: Mapping[str, str],
    *,
    selection_metric: str,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Map each requested row key to its predictions DataFrame.

    CF-variant rows (keys in ``CF_VARIANT_BY_KEY``) are sourced from their own
    cap/tuning-specific run; all other rows come from ``bundle`` via the
    pretty-name -> key mapping. Returns (row_to_pred, missing_rows).
    """
    row_to_pred: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for row in rows:
        if row in CF_VARIANT_BY_KEY:
            df = _load_cf_predictions(
                dataset_key, CF_VARIANT_BY_KEY[row],
                selection_metric=selection_metric,
            )
        else:
            key = pretty_to_key.get(row)
            df = bundle.model_predictions.get(key) if key is not None else None
        if df is None:
            missing.append(row)
            continue
        row_to_pred[row] = df
    return row_to_pred, missing


def _expand_cf_rows(
    rows: Sequence[str],
    row_labels: Sequence[str],
    *,
    cf_variants: bool,
) -> tuple[list[str], list[str]]:
    """Expand the single "Interactions" row into the four CF-variant rows.

    No-op when ``cf_variants`` is False or "Interactions" is absent (e.g. the
    ensembles-only table).
    """
    if not cf_variants or "Interactions" not in rows:
        return list(rows), list(row_labels)
    new_rows: list[str] = []
    new_labels: list[str] = []
    for row, label in zip(rows, row_labels):
        if row == "Interactions":
            for spec in CF_VARIANTS:
                new_rows.append(spec.key)
                new_labels.append(spec.label)
        else:
            new_rows.append(row)
            new_labels.append(label)
    return new_rows, new_labels


def _per_user_table(
    row_to_pred: Mapping[str, pd.DataFrame],
    rows: Sequence[str],
    metric_name: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a DataFrame of per-user metric scores: index=user_id, columns=rows.

    Consumes a precomputed ``{row_key: predictions_df}`` mapping (see
    ``_row_predictions``). Returns (per_user_df, missing_rows); rows absent
    from the mapping are skipped and reported.
    """
    columns: dict[str, pd.Series] = {}
    missing: list[str] = []
    for row in rows:
        df = row_to_pred.get(row)
        if df is None:
            missing.append(row)
            continue
        columns[row] = plotting.per_user_metric(df, metric_name)
    if not columns:
        return pd.DataFrame(), missing
    df = pd.concat(columns, axis=1)
    return df, missing


def _tied_with_anchor(
    aligned: pd.DataFrame,
    anchor_row: str,
    candidate_rows: Sequence[str],
    *,
    alpha: float,
) -> set[str]:
    """Return ``{anchor_row}`` plus any candidate whose paired-Wilcoxon
    p-value vs. the anchor is > ``alpha`` (tied with anchor)."""
    tied: set[str] = {anchor_row}
    anchor_vec = aligned[anchor_row].to_numpy()
    for row in candidate_rows:
        if row == anchor_row:
            continue
        cmp_vec = aligned[row].to_numpy()
        diff = anchor_vec - cmp_vec
        if not np.any(diff != 0):
            tied.add(row)
            continue
        try:
            _, p_value = stats.wilcoxon(anchor_vec, cmp_vec)
        except ValueError:
            tied.add(row)
            continue
        if p_value > alpha:
            tied.add(row)
    return tied


def _bold_set_for_column(
    per_user_df: pd.DataFrame, *, alpha: float
) -> tuple[set[str], dict[str, float]]:
    """Best-mean row + paired-Wilcoxon ties (p > alpha)."""
    aligned = per_user_df.dropna(how="any")
    if aligned.empty:
        return set(), {row: float("nan") for row in per_user_df.columns}
    means = aligned.mean(axis=0).to_dict()
    best_row = max(means, key=lambda r: means[r])
    bold = _tied_with_anchor(
        aligned, best_row, list(aligned.columns), alpha=alpha
    )
    return bold, means


def _bold_and_underline_for_column(
    per_user_df: pd.DataFrame,
    base_rows: Sequence[str],
    *,
    alpha: float,
) -> tuple[set[str], set[str], dict[str, float]]:
    """For the combined (base + ensemble) table.

    - ``bold_set`` = best-mean row overall + paired-Wilcoxon ties with it.
    - ``underline_set`` = best-mean *base* row + paired-Wilcoxon ties
      (restricted to the base rows), minus anything already bolded.
    """
    aligned = per_user_df.dropna(how="any")
    if aligned.empty:
        return set(), set(), {row: float("nan") for row in per_user_df.columns}

    means = aligned.mean(axis=0).to_dict()
    best_row = max(means, key=lambda r: means[r])
    bold = _tied_with_anchor(
        aligned, best_row, list(aligned.columns), alpha=alpha
    )

    base_present = [r for r in base_rows if r in aligned.columns]
    if not base_present:
        return bold, set(), means
    best_base_row = max(base_present, key=lambda r: means[r])
    underline_base = _tied_with_anchor(
        aligned, best_base_row, base_present, alpha=alpha
    )
    underline = underline_base - bold
    return bold, underline, means


def _fmt_cell(
    value: float, *, bold: bool, underline: bool = False, precision: int = 3
) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "--"
    txt = f"{value:.{precision}f}"
    if bold:
        return f"\\textbf{{{txt}}}"
    if underline:
        return f"\\underline{{{txt}}}"
    return txt


def _paper_label(row: str, combined: bool) -> str:
    """The model and setting columns used in the two published tables."""
    if row in CF_VARIANT_BY_KEY:
        cf = CF_VARIANT_BY_KEY[row]
        model = "Interactions (CF)" if cf == CF_VARIANTS[0] else ""
        setting = "tuned" if cf.tuned else "default"
        return rf"{model} & \textit{{{cf.cap_str}, {setting}}}"
    if row == "Text":
        return "Text (LLM) &" if combined else r"Text & \textit{free-form (ZS LLM)}"
    if row == "Categorical":
        return r"Categorical \textit{from Text} (MLP) &" if combined else r" & \textit{categorical (MLP)}"
    if row == "Popularity":
        return "Popularity &"
    return rf"\multicolumn{{2}}{{l}}{{{row}}}"


def _render_table(
    *,
    rows: Sequence[str],
    row_labels: Sequence[str],
    dataset_groups: Sequence[Sequence[tuple[str, str]]],
    metrics: Sequence[tuple[str, str]],
    cell_values: dict[tuple[str, str, str], float],
    bold_set: set[tuple[str, str, str]],
    underline_set: set[tuple[str, str, str]] | None,
    row_break_after: int | None,
    header_comment_lines: Sequence[str],
) -> str:
    """Render a multi-block booktabs ``tabular`` (no surrounding ``table*``).

    Layout: for each dataset group, emit a dataset-label header row +
    ``\\cmidrule`` + metric sub-header + ``\\midrule`` + one body row per
    ``rows`` entry. Groups are separated by ``\\midrule``; the table
    closes with ``\\bottomrule``.

    If ``row_break_after`` is given (1-indexed count of rows), a
    ``\\midrule`` is inserted after that many body rows in *each* block
    (used by the combined table to split base vs. ensemble rows).
    """
    n_metrics = len(metrics)
    sizes = {len(grp) for grp in dataset_groups}
    if len(sizes) != 1:
        raise ValueError(
            "All dataset groups must have the same number of datasets, "
            f"got sizes={sizes}"
        )
    n_datasets_per_group = sizes.pop()
    n_data_cols = n_metrics * n_datasets_per_group
    paper_layout = CF_VARIANTS[0].key in rows
    label_cols = 2 if paper_layout else 1
    col_spec = "l" * label_cols + "c" * n_data_cols

    underline_set = underline_set or set()

    lines: list[str] = []
    for comment in header_comment_lines:
        lines.append("% " + comment)
    lines.append("\\begin{tabular}{" + col_spec + "}")
    lines.append("\\toprule")

    for block_idx, datasets in enumerate(dataset_groups):
        # Dataset header row + cmidrules.
        title = r"\multicolumn{2}{l}{\multirow{2}{*}{Preference representation (model)}}"
        header_cells = [title if paper_layout else ""]
        cmid_parts: list[str] = []
        for d_idx, (_, pretty) in enumerate(datasets):
            first_col = label_cols + 1 + d_idx * n_metrics
            last_col = first_col + n_metrics - 1
            header_cells.append(
                f"\\multicolumn{{{n_metrics}}}{{c}}{{{pretty}}}"
            )
            cmid_parts.append(f"\\cmidrule(lr){{{first_col}-{last_col}}}")
        lines.append(" & ".join(header_cells) + " \\\\")
        lines.append(" ".join(cmid_parts))

        # Metric sub-header.
        metric_cells = [" &" if paper_layout else ""]
        for _ in datasets:
            for _, m_label in metrics:
                metric_cells.append(m_label)
        lines.append(" & ".join(metric_cells) + " \\\\")
        lines.append("\\midrule")

        # Body rows.
        for r_idx, (row_key, row_display) in enumerate(zip(rows, row_labels)):
            if paper_layout:
                if row_key in (CF_VARIANTS[0].key, "Popularity"):
                    lines.append(r"\addlinespace[2pt]")
                row_display = _paper_label(row_key, combined=row_break_after is not None)
            body_cells = [row_display]
            for dataset_key, _ in datasets:
                for metric_name, _ in metrics:
                    key = (row_key, dataset_key, metric_name)
                    value = cell_values.get(key, float("nan"))
                    bold = key in bold_set
                    underline = (not bold) and key in underline_set
                    body_cells.append(
                        _fmt_cell(value, bold=bold, underline=underline)
                    )
            lines.append(" & ".join(body_cells) + " \\\\")
            if (
                row_break_after is not None
                and r_idx == row_break_after - 1
                and r_idx < len(rows) - 1
            ):
                lines.append("\\midrule")

        if block_idx < len(dataset_groups) - 1:
            lines.append("\\midrule")
        else:
            lines.append("\\bottomrule")

    lines.append("\\end{tabular}")
    lines.append("")  # trailing newline
    return "\n".join(lines)


def _score_predictions(datasets, rows, variant, selection_metric):
    """Compute each user score once, then align users separately for each table."""
    scores = {}
    first_bundle = None
    for dataset_key, _ in datasets:
        print(f"Scoring {dataset_key}", flush=True)
        bundle, pretty_to_key = _load_dataset(
            dataset_key + "_test", variant=variant, selection_metric=selection_metric
        )
        if first_bundle is None:
            first_bundle = bundle
        predictions, missing = _row_predictions(
            dataset_key, rows, bundle, pretty_to_key, selection_metric=selection_metric
        )
        if missing:
            print(f"  [{dataset_key}] skipping missing rows: {missing}")
        for metric_name, _ in METRICS:
            scores[dataset_key, metric_name], _ = _per_user_table(predictions, rows, metric_name)
    if first_bundle is None:
        raise RuntimeError("Could not load any bundle.")
    return scores, first_bundle


def _summarize(scores, rows, alpha, base_rows=None):
    """Compute table-specific means and paired tests on the common users."""
    values, bold, underline = {}, set(), set()
    for (dataset, metric), frame in scores.items():
        subset = frame[[row for row in rows if row in frame]]
        if subset.empty:
            continue
        if base_rows is None:
            winners, means = _bold_set_for_column(subset, alpha=alpha)
            best_base = set()
        else:
            winners, best_base, means = _bold_and_underline_for_column(subset, base_rows, alpha=alpha)
        values.update({(row, dataset, metric): value for row, value in means.items()})
        bold.update((row, dataset, metric) for row in winners)
        underline.update((row, dataset, metric) for row in best_base)
    return values, bold, underline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate LaTeX tables for ensemble and base-model comparisons.",
    )
    parser.add_argument(
        "--results-only", action="store_true", help="Omit the additional ensembles-only summary."
    )
    parser.add_argument(
        "--variant",
        default="all-selected-models-cf-train-interactions-1M",
        help=(
            "Selection-variant subdirectory base name. The "
            "--selection-metric value is auto-appended as _sel-<slug>. "
            "Default fixes CF training at 1M interactions, matching the "
            "paper section."
        ),
    )
    parser.add_argument(
        "--selection-metric",
        default="user_wise_ndcg_at_10",
        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
        help=(
            "Model-selection metric used to pick the val-best variant. "
            "Default user_wise_ndcg_at_10 matches the paper section."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Paired-Wilcoxon significance threshold for tie detection.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory. Default mirrors the combined paper plots: "
            "imgs/amazon_and_goodreads_all/test/<variant>_sel-<slug>/"
        ),
    )
    parser.add_argument(
        "--cf-variants",
        choices=["single", "all"],
        default="single",
        help=(
            "How to render the Interactions (CF) row. 'single' (default) shows "
            "one CF row from --variant (backward-compatible). 'all' expands it "
            "into four rows -- {100K, 1M} train interactions x {tuned, default "
            "HP} -- in the base and combined tables. Tuned rows are val-best on "
            "--selection-metric; default-HP rows use out-of-the-box ALS "
            "(factors=100, reg=0.01, alpha=1.0, iters=15). Output filenames get "
            "a '_cf-variants' suffix so the standard tables are not overwritten."
        ),
    )
    parser.add_argument(
        "--results-root",
        default=None,
        help="Results base directory (default: the repo's results/).",
    )
    parser.add_argument(
        "--imgs-root",
        default=None,
        help=(
            "Images base directory used for the default --output-dir "
            "(default: the repo's imgs/)."
        ),
    )
    parser.add_argument(
        "--model-suffix",
        default="gpt-5",
        help=(
            "Dataset-dir suffix: datasets resolve to <dataset>_<suffix>/ "
            "(default: gpt-5). E.g. gpt-6 for the trees of another LLM."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        choices=[k for k, _ in ALL_DATASETS],
        help=(
            "Subset of dataset keys to tabulate (default: all six, AZ block "
            "over GR block). A subset is rendered as a single block."
        ),
    )
    args = parser.parse_args()

    plotting.configure_results_layout(
        results_root=args.results_root, imgs_root=args.imgs_root,
        model_suffix=args.model_suffix,
    )
    if args.datasets is None:
        datasets, dataset_groups = ALL_DATASETS, DATASET_GROUPS
    else:
        datasets = [d for d in ALL_DATASETS if d[0] in args.datasets]
        dataset_groups = [datasets]

    timestamp = datetime.now().isoformat(timespec="seconds")

    cf_mode = args.cf_variants == "all"

    print(
        f"[{timestamp}] Generating tables: variant={args.variant!r}, "
        f"selection_metric={args.selection_metric!r}, alpha={args.alpha}, "
        f"cf_variants={args.cf_variants!r}"
    )
    if cf_mode:
        print(
            "  CF-variant mode: 'Interactions' expanded into "
            + ", ".join(spec.label for spec in CF_VARIANTS)
        )

    base_rows_eff, base_labels_eff = _expand_cf_rows(
        BASE_ROWS, BASE_ROW_LABELS, cf_variants=cf_mode
    )
    combined_rows_eff, combined_labels_eff = _expand_cf_rows(
        COMBINED_ROWS, COMBINED_ROW_LABELS, cf_variants=cf_mode
    )
    scores, first_bundle = _score_predictions(
        datasets, combined_rows_eff, args.variant, args.selection_metric
    )
    base_values, base_bold, _ = _summarize(scores, base_rows_eff, args.alpha)
    all_values, all_bold, all_under = _summarize(
        scores, combined_rows_eff, args.alpha, base_rows=base_rows_eff
    )

    # Output directory. Default mirrors combined paper plots.
    if args.output_dir is None:
        out_dir = _multi_dataset_images_dir(
            first_bundle, "amazon_and_goodreads_all"
        )
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    provenance = (
        f"Generated by notebooks/build_ensemble_tables.py at {timestamp} "
        f"(variant={args.variant}, selection_metric={args.selection_metric}, "
        f"alpha={args.alpha}, test=paired_wilcoxon)."
    )
    if args.model_suffix != "gpt-5":
        provenance += f" Model suffix {args.model_suffix}."
    tabular_only_note = "The manuscript supplies the table environment, caption and label."

    suffix = "_cf-variants" if cf_mode else ""
    if not args.results_only:
        ens_values, ens_bold, _ = _summarize(scores, ENSEMBLE_ROWS, args.alpha)
        tex_ens = _render_table(
            rows=ENSEMBLE_ROWS,
            row_labels=ENSEMBLE_ROW_LABELS,
            dataset_groups=dataset_groups,
            metrics=METRICS,
            cell_values=ens_values,
            bold_set=ens_bold,
            underline_set=None,
            row_break_after=None,
            header_comment_lines=[provenance, tabular_only_note],
        )
        ens_path = out_dir / f"table_ensembles{suffix}.tex"
        ens_path.write_text(tex_ens)
        print(f"Wrote {ens_path}")

    comments = [] if cf_mode else [provenance, tabular_only_note]
    tex_base = _render_table(
        rows=base_rows_eff,
        row_labels=base_labels_eff,
        dataset_groups=dataset_groups,
        metrics=METRICS,
        cell_values=base_values,
        bold_set=base_bold,
        underline_set=None,
        row_break_after=None,
        header_comment_lines=comments,
    )

    tex_all = _render_table(
        rows=combined_rows_eff,
        row_labels=combined_labels_eff,
        dataset_groups=dataset_groups,
        metrics=METRICS,
        cell_values=all_values,
        bold_set=all_bold,
        underline_set=all_under,
        # Ensembles are rendered on top and base models below, so the
        # base/ensemble midrule falls after the ensemble rows.
        row_break_after=len(combined_rows_eff) - len(base_rows_eff),
        header_comment_lines=comments,
    )

    base_path = out_dir / f"table_base_models{suffix}.tex"
    all_path = out_dir / f"table_all_models{suffix}.tex"
    base_path.write_text(tex_base)
    all_path.write_text(tex_all)
    print(f"Wrote {base_path}")
    print(f"Wrote {all_path}")


if __name__ == "__main__":
    main()
