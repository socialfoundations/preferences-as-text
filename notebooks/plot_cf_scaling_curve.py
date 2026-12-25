#!/usr/bin/env python
"""Plot collaborative filtering performance against training size.

Select configurations by validation score at each size. If a configuration
was run more than once, use the latest run in each split. A missing test
result falls back to the validation score and is marked on the plot.

Outputs:
  - Per-dataset: imgs/<dataset>/<split>/cf_scaling_curve.<split>.{png,pdf}
  - Amazon combined:  imgs/amazon_all/<split>/cf_scaling_curve.<split>.{png,pdf}
  - Goodreads combined: imgs/goodreads_all/<split>/cf_scaling_curve.<split>.{png,pdf}
  - All combined: imgs/amazon_and_goodreads_all/<split>/cf_scaling_curve.<split>.{png,pdf}
"""
from __future__ import annotations

import argparse
import ast
import glob as _glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

from llms_for_md.utils.user_wise_metrics import (  # noqa: E402
    SUPPORTED_METRICS,
    candidate_digests,
    check_same_candidates,
    compute_per_user_metric_from_csv,
    find_predictions_csv,
    load_aggregate_metric,
    metric_display_label,
    metric_filename_slug,
    parse_summary_metric_value,
    run_predictions_csv,
    selected_models_dirname,
)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["axes.titleweight"] = "bold"

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "results"
IMGS_DIR = REPO_ROOT / "imgs"

AMAZON_DATASETS = [
    ("amazon_Digital_Music_gpt-5", "Digital Music"),
    ("amazon_Movies_TV_gpt-5", "Movies & TV"),
    ("amazon_Toys_Games_gpt-5", "Toys & Games"),
]
GOODREADS_DATASETS = [
    ("goodreads_mystery-thriller-crime_gpt-5", "Mystery"),
    ("goodreads_fantasy-and-paranormal_gpt-5", "Fantasy"),
    ("goodreads_history-and-biography_gpt-5", "History"),
]
ALL_DATASETS = AMAZON_DATASETS + GOODREADS_DATASETS

# Zero-shot LLM baselines (classifier_details.model_name). Overridable via
# ``configure_layout`` / CLI ``--llm-test-model`` / ``--llm-val-model``.
LLM_TEST_MODEL = "azure/gpt-5"
LLM_VAL_MODEL = "azure/gpt-5-mini"

# Config fingerprint for val→target matching. Matches
# scripts/results/summarize_best_results.py (CF_MODEL_KWARGS_KEYS), with the
# data-side `label_prevalence` appended (it's typically None in
# model_kwargs, but kept for symmetry across configs).
FINGERPRINT_KEYS = ("factors", "iterations", "regularization", "alpha",
                    "label_prevalence")

# Tolerance for snapping `n_train_interactions_actual` to its configured
# target. The sampler walks users one at a time until the cap is met or
# exceeded, so two runs both aiming at the same target land slightly
# above the cap by up to the largest user's interaction count. The drift
# grows with cap (audit on real runs: ~116 for cap=10K, up to ~375 for
# cap=100K, ~50 for cap=3M). A relative tolerance of 2% of the cap with
# a 100-interaction floor catches all observed drifts and stays well
# below the gap between adjacent log-spaced targets (worst case 1K→3K,
# gap=2K ≫ 2% × 3K = 60). Pool-exhausted runs (actual ≪ cap) stay
# unsnapped — their delta is orders of magnitude larger than tolerance.
INTERACTIONS_TOLERANCE_ABS = 100
INTERACTIONS_TOLERANCE_REL = 0.02

# Select CF configurations by validation score at each training size.
# The paper uses --selection-metric user_wise_ndcg_at_10.
_SELECTION_METRIC = "user_wise_ndcg_at_10"


def configure_layout(*, results_root: Path | None = None,
                     imgs_dir: Path | None = None,
                     model_suffix: str | None = None,
                     llm_test_model: str | None = None,
                     llm_val_model: str | None = None) -> None:
    """Retarget the module at another results tree (e.g. the tree of another LLM).

    ``None`` keeps the current value, so a bare call is a no-op. Dataset
    lists and ``DATASET_COLORS`` are rewritten **in place** (``_gpt-5`` ->
    ``_<model_suffix>``) so modules that hold references to them (e.g.
    ``scripts/analysis/compute_cf_llm_intersection_points.py``) follow.
    """
    global RESULTS_ROOT, IMGS_DIR, LLM_TEST_MODEL, LLM_VAL_MODEL
    if results_root is not None:
        RESULTS_ROOT = Path(results_root)
    if imgs_dir is not None:
        IMGS_DIR = Path(imgs_dir)
    if llm_test_model is not None:
        LLM_TEST_MODEL = llm_test_model
    if llm_val_model is not None:
        LLM_VAL_MODEL = llm_val_model
    if model_suffix is None or model_suffix == "gpt-5":
        return

    def _rename(ds: str) -> str:
        return (ds[: -len("_gpt-5")] + f"_{model_suffix}"
                if ds.endswith("_gpt-5") else ds)

    for lst in (AMAZON_DATASETS, GOODREADS_DATASETS, ALL_DATASETS):
        lst[:] = [(_rename(d), label) for d, label in lst]
    colors = {_rename(d): c for d, c in DATASET_COLORS.items()}
    DATASET_COLORS.clear()
    DATASET_COLORS.update(colors)


def _results_file_tag(model_name: str) -> str:
    """Model-name fragment used in eval_stats file names
    (``azure/gpt-5`` -> ``gpt_5``; ``bifrost/gpt-6.1-sol`` -> ``gpt_6_1_sol``)."""
    short = model_name.split("/", 1)[-1]
    return re.sub(r"[^a-z0-9]", "_", short.lower())


def _interactions_tolerance(configured: int) -> int:
    """Per-cap snap tolerance: max(absolute floor, relative fraction of cap)."""
    return max(INTERACTIONS_TOLERANCE_ABS, int(configured * INTERACTIONS_TOLERANCE_REL))


# Family palettes from seaborn. Amazon = blue family, Goodreads = orange
# family — two clearly distinct hues. Within each family the three per-
# dataset shades are similar to each other and to the bold aggregated
# family line (which is the darkest shade of the same hue).
_AMAZON_PALETTE = list(sns.color_palette("Blues", n_colors=9))
_GOODREADS_PALETTE = list(sns.color_palette("Oranges", n_colors=9))

DATASET_COLORS = {
    "amazon_Digital_Music_gpt-5": _AMAZON_PALETTE[4],
    "amazon_Movies_TV_gpt-5": _AMAZON_PALETTE[5],
    "amazon_Toys_Games_gpt-5": _AMAZON_PALETTE[6],
    "goodreads_mystery-thriller-crime_gpt-5": _GOODREADS_PALETTE[4],
    "goodreads_fantasy-and-paranormal_gpt-5": _GOODREADS_PALETTE[5],
    "goodreads_history-and-biography_gpt-5": _GOODREADS_PALETTE[6],
}

# Foreground colors for the paper-hero / aggregated family curves: the
# darkest end of each family palette so the bold line reads as the most
# saturated member of its hue group.
FAMILY_COLORS = {
    "amazon": _AMAZON_PALETTE[8],
    "goodreads": _GOODREADS_PALETTE[8],
}

# Canvas scale for the two page-width paper figures (hero, win-rate grid),
# both designed on a 17in-wide canvas. LaTeX scales each PDF to the page
# width, so a smaller canvas with the same font sizes makes the text larger
# on the page (~10% at 0.9) while the figure keeps its footprint. Margins
# that hold text are set in inches, so they don't shrink with it.
_PAGE_WIDTH_CANVAS_SCALE = 0.9


def _filename_metric_slug(metric: str) -> str:
    """Append the selection metric slug for non-AUC selection."""
    plotted = metric_filename_slug(metric)
    if _SELECTION_METRIC == "user_wise_auc":
        return plotted
    return f"{plotted}_sel-{metric_filename_slug(_SELECTION_METRIC)}"


def _format_n(n: int) -> str:
    if n >= 1_000_000:
        v = n / 1_000_000
        return f"{v:.1f}M" if v < 10 else f"{int(v)}M"
    if n >= 1_000:
        v = n / 1_000
        return f"{v:.1f}K" if v < 10 else f"{int(v)}K"
    return str(n)


def _fingerprint(model_kwargs: dict) -> tuple:
    return tuple(model_kwargs.get(k) for k in FINGERPRINT_KEYS)


def _compute_pool(dd: dict) -> int | None:
    """Train-pool size = n_users - n_test_users - n_validation_users.

    Amazon eval_stats.json records all three; Goodreads records only
    `n_users` (already the pool), so `.get() or 0` handles both shapes.
    The CF ablation clamps any configured `n_train_users` above this pool
    back down to it (llms_for_md/eval_data/eval_data_split.py:246-261)."""
    nu = dd.get("n_users")
    if nu is None:
        return None
    nt = dd.get("n_test_users") or 0
    nv = dd.get("n_validation_users") or 0
    return int(nu) - int(nt) - int(nv)


def _resolve_actual_n(dd: dict, axis: str) -> int | None:
    """Compute the `actual_n` (x-axis value) for a CF run, in the units of
    the requested axis.

    - `axis="users"`: bin by training-user count.
      Returns `min(configured_n_train_users, pool_users)`, or `pool_users`
      for full-train runs (no cap recorded). Excludes runs that have a
      `n_train_interactions` cap set but no `n_train_users` cap — those
      belong to the interactions-axis ablation and conflate axes if
      mixed in. Full-train runs (neither key) are kept on this axis.

    - `axis="interactions"`: bin by training-interaction count.
      Returns `n_train_interactions_actual` from the run's data_details,
      snapped to the configured `n_train_interactions` target when they
      agree within `INTERACTIONS_TOLERANCE`. Snapping ensures that two
      runs aiming at the same target (e.g. both 3M, landing at 2,999,973
      and 3,000,022) share a bucket. When `actual` is far below the
      configured cap (pool exhausted), `actual` is kept as-is so the
      point lands at the true train size. Excludes runs that don't have
      `n_train_interactions_actual` recorded."""
    if axis == "users":
        if dd.get("n_train_interactions") is not None:
            return None
        pool = _compute_pool(dd)
        if pool is None or pool <= 0:
            return None
        configured = dd.get("n_train_users")
        return int(min(int(configured), pool)) if configured is not None else pool
    if axis == "interactions":
        actual = dd.get("n_train_interactions_actual")
        if actual is None:
            return None
        configured = dd.get("n_train_interactions")
        if configured is not None:
            tol = _interactions_tolerance(int(configured))
            if abs(int(actual) - int(configured)) <= tol:
                return int(configured)
        return int(actual)
    raise ValueError(f"unknown axis: {axis!r}")


def _run_order(data, path):
    """Match the result summarizer's timestamp and modification-time order."""
    return data.get("results_file_prefix") or "", path.stat().st_mtime, str(path.resolve())


def _latest_cf_rows(rows):
    """Keep one run per training size and configuration, independent of scores."""
    latest = {}
    for row in rows:
        key = (row["actual_n"], row["fingerprint"])
        if key not in latest or row["run_order"] > latest[key]["run_order"]:
            latest[key] = row
    return latest


def _load_split(dataset: str, split: str, metric: str,
                axis: str = "users") -> list[dict]:
    """Return one row per CF eval_stats.json under results/<dataset>/<split>.

    Filtering and `actual_n` binning depend on `axis`:
      - `axis="users"`: include only runs without an `n_train_interactions`
        cap. `actual_n` =
        min(configured_n_train_users, pool) or pool for full-train.
      - `axis="interactions"`: include only runs that record
        `n_train_interactions_actual`. `actual_n` = that field directly.

    Keys per row:
      - `actual_n`: see above
      - `pool`: pool size for this run (should be equal across a dataset)
      - `select`: load_aggregate_metric(_SELECTION_METRIC) — for val-best ranking
      - `report`: load_aggregate_metric(metric) — for the plotted y-value
      - `fingerprint`: tuple of model_kwargs values (see FINGERPRINT_KEYS)

    Follow symlinked directories and deduplicate by resolved path.
    The selection criterion can differ from the metric plotted.

    Note on config-pool asymmetry with ``_load_full_train_cf_metric``:
    this function walks the *entire* results tree under
    ``<split_dir>`` and applies only the per-axis filter described above
    — it does NOT honour any ``--config-filter`` that the upstream
    summariser may have used. The dashed full-train CF reference line
    (parsed via ``_load_full_train_cf_metric`` from the summariser-
    emitted SUMMARY.md) DOES reflect that filter. If the summariser was
    invoked with e.g. ``--config-filter CollaborativeFilteringClassifier:
    n_train_interactions=1000000``, the reference line is filtered while
    the scaling-curve points are not, so the two visual elements draw
    from different config pools by design."""
    split_dir = RESULTS_ROOT / dataset / split
    if not split_dir.is_dir():
        return []
    rows = []
    pattern = str(split_dir / "**" / "*collaborative_filtering*eval_stats.json")
    seen: set[str] = set()
    for fp_str in _glob.glob(pattern, recursive=True):
        es_path = Path(fp_str)
        key = str(es_path.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            with open(fp_str) as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        dd = data.get("data_details", {})
        pool = _compute_pool(dd)
        if pool is None or pool <= 0:
            continue
        actual_n = _resolve_actual_n(dd, axis)
        if actual_n is None:
            continue
        report = load_aggregate_metric(es_path, data, metric)
        if report is None:
            continue
        select = (report if _SELECTION_METRIC == metric
                  else load_aggregate_metric(es_path, data, _SELECTION_METRIC))
        if select is None:
            continue
        model_kwargs = data.get("classifier_details", {}).get(
            "model_kwargs", {})
        rows.append({
            "actual_n": actual_n,
            "pool": pool,
            "select": float(select),
            "report": float(report),
            "fingerprint": _fingerprint(model_kwargs),
            "run_order": _run_order(data, es_path),
        })
    return rows


def _load_full_train_cf_metric(dataset: str, split: str,
                               metric: str) -> float | None:
    """Parse the Collaborative Filtering row's *metric* value from the
    SUMMARY.md in the selection-metric-stamped dir.

    Dir choice follows ``_SELECTION_METRIC`` (so the SUMMARY contains the
    selection-metric-best CF config), while the column read follows the
    plot's reporting *metric* (so the reference line is in the same units
    as the y-axis). Lookup is by header name to survive METRIC_COLUMNS
    changes in summarize_best_results.py.
    """
    variant_name = selected_models_dirname(
        "all-selected-models", _SELECTION_METRIC)
    summary_path = RESULTS_ROOT / dataset / split / variant_name / "SUMMARY.md"
    return parse_summary_metric_value(
        summary_path, "Collaborative Filtering", split, metric)


def _load_llm_test_auc(dataset: str, metric: str) -> float | None:
    """Return the latest matching test run's value for the requested metric."""
    split_dir = RESULTS_ROOT / dataset / "test"
    if not split_dir.is_dir():
        return None
    newest = None
    best_report: float | None = None
    seen_paths: set[str] = set()
    # Some datasets' LLM runs only exist via cross-dataset symlinks under
    # `all-selected-models*` subdirs.
    pattern = str(split_dir / "**"
                  / f"*{_results_file_tag(LLM_TEST_MODEL)}_test_eval_stats.json")
    for fp_str in _glob.glob(pattern, recursive=True):
        fp = Path(fp_str)
        key = str(fp.resolve())
        if key in seen_paths:
            continue
        seen_paths.add(key)
        try:
            with open(fp) as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("classifier_details", {}).get("model_name") != LLM_TEST_MODEL:
            continue
        report = load_aggregate_metric(fp, data, metric)
        if report is None:
            continue
        order = _run_order(data, fp)
        if newest is None or order > newest:
            newest = order
            best_report = report
    return best_report


def _best_by_val(dataset: str, metric: str, target_split: str,
                 axis: str = "users") -> dict[int, tuple[float, bool]]:
    """{actual_n: (report_value, is_fallback)}. `actual_n` is in the units
    of `axis`: training users or interactions. Configured caps ≥ the pool of that axis
    collapse to the same actual_n, and the best-by-val is chosen across
    all their configs. See `_resolve_actual_n` for the filtering rules
    that separate the two ablation result sets.

    Select by validation NDCG@10 by default and report the requested metric
    for the corresponding run on the target split."""
    val_rows = _load_split(dataset, "validation", metric, axis=axis)
    target_rows = (val_rows if target_split == "validation"
                   else _load_split(dataset, target_split, metric, axis=axis))

    target_lookup = _latest_cf_rows(target_rows)

    best_per_n: dict[int, dict] = {}
    for r in _latest_cf_rows(val_rows).values():
        n = r["actual_n"]
        cur = best_per_n.get(n)
        if cur is None or r["select"] > cur["select"]:
            best_per_n[n] = r

    out: dict[int, tuple[float, bool]] = {}
    for n, r in best_per_n.items():
        key = (n, r["fingerprint"])
        if key in target_lookup:
            out[n] = (target_lookup[key]["report"], False)
        else:
            # Fallback: val-best config's val report-metric (marked as
            # fallback). Less biased than max-over-completed-at-N, which
            # skews toward fast-finishing small-factor configs that score
            # low.
            out[n] = (r["report"], target_split != "validation")
    return out


def _interpolate_intersection(ns: list[int], aucs: list[float],
                              target_y: float
                              ) -> tuple[float, str] | None:
    """Return `(n_crossing, kind)` for the piecewise-linear-in-log-n CF
    curve meeting `target_y`. `kind` is `"interpolated"` when the crossing
    lies between observed points (or already reached at the smallest n),
    or `"extrapolated"` when the observed curve maxes below `target_y` and
    we project the last segment forward in log-n space.

    Returns None only when no meaningful projection exists — fewer than
    two points, or the last segment is flat / decreasing (so log-n
    extrapolation would be non-positive or undefined)."""
    pts = sorted(zip(ns, aucs))
    if not pts:
        return None
    if pts[0][1] >= target_y:
        return float(pts[0][0]), "interpolated"
    for (n0, a0), (n1, a1) in zip(pts, pts[1:]):
        if a0 < target_y <= a1:
            if a1 == a0:
                return float(n1), "interpolated"
            t = (target_y - a0) / (a1 - a0)
            log_n = np.log10(n0) + t * (np.log10(n1) - np.log10(n0))
            return float(10 ** log_n), "interpolated"
    # No interior crossing — curve maxes below `target_y`. Extrapolate by
    # extending the final segment (last two observed points) in log-n space.
    if len(pts) < 2:
        return None
    (n0, a0), (n1, a1) = pts[-2], pts[-1]
    if a1 <= a0:
        return None  # curve flat/decreasing at top — extrapolation undefined
    t = (target_y - a0) / (a1 - a0)
    log_n = np.log10(n0) + t * (np.log10(n1) - np.log10(n0))
    return float(10 ** log_n), "extrapolated"


def _intersection_point(data: dict[int, tuple[float, bool]],
                        llm_auc: float | None
                        ) -> tuple[float, float, str] | None:
    """Return `(x, y=llm_auc, kind)` for the CF↔LLM crossing of a single
    dataset, where `kind ∈ {"interpolated", "extrapolated"}`. None when no
    meaningful crossing exists (no data, no LLM AUC, fewer than 2 points,
    or last segment flat/decreasing)."""
    if not data or llm_auc is None:
        return None
    real = [(n, v) for n, (v, is_fb) in data.items() if not is_fb]
    items = real if real else [(n, v) for n, (v, _) in data.items()]
    items.sort()
    if not items:
        return None
    ns = [n for n, _ in items]
    aucs = [v for _, v in items]
    result = _interpolate_intersection(ns, aucs, llm_auc)
    if result is None:
        return None
    x, kind = result
    return x, llm_auc, kind


def _print_intersection_report(split: str, axis: str,
                               cache: dict[tuple[str, str],
                                           dict[int, tuple[float, bool]]],
                               llm_aucs: dict[str, float],
                               dataset_labels: dict[str, str]) -> None:
    """Per-dataset report of the actual_n at which the CF scaling curve
    meets the gpt-5 LLM, in units of `axis` ('users' or 'interactions').
    Interpolates when the curve crosses within the observed data range;
    otherwise extrapolates the last log-n segment. Excludes fallback
    (val-AUC) points from the fit."""
    units = ("training users" if axis == "users"
             else "training interactions")
    print(f"\n--- CF vs gpt-5 LLM intersection ({split}, x={units}) ---")
    for (dataset_dir, cache_axis), data in cache.items():
        if cache_axis != axis:
            continue
        label = dataset_labels.get(dataset_dir, dataset_dir)
        if not data:
            print(f"  {label}: no CF runs")
            continue
        llm = llm_aucs.get(dataset_dir)
        if llm is None:
            print(f"  {label}: no gpt-5 LLM AUC available")
            continue
        real = [(n, v) for n, (v, is_fb) in data.items() if not is_fb]
        pool = [(n, v) for n, (v, _) in data.items()]
        items = real if real else pool
        items.sort()
        ns = [n for n, _ in items]
        aucs = [v for _, v in items]
        cf_max = max(aucs)
        cf_max_n = ns[int(np.argmax(aucs))]
        result = _interpolate_intersection(ns, aucs, llm)
        if result is None:
            note = (f"CF max {cf_max:.4f} at n={_format_n(cf_max_n)} < "
                    f"LLM {llm:.4f}; last segment flat/decreasing → "
                    f"no extrapolation")
        else:
            xstar, kind = result
            verb = "reaches" if kind == "interpolated" else "would reach"
            note = (f"CF {verb} LLM {llm:.4f} at n ≈ "
                    f"{_format_n(int(round(xstar)))} "
                    f"({int(round(xstar)):,}, {kind}); CF max {cf_max:.4f} "
                    f"at n={_format_n(cf_max_n)}")
        print(f"  {label}: {note}")


# Per-metric y-axis floor. Random baselines for this eval design
# (50 candidates, 10 positives, binary labels): ROC AUC=0.50, NDCG@10=0.20
# (exact: E[DCG]=0.2·IDCG since gain=2^label-1), MRR≈0.40, Recall@10=0.20,
# Precision@10=0.20. Floors sit just below random so the random reference
# reads cleanly.
_METRIC_YLIM_FLOOR = {
    "user_wise_auc": 0.45,
    "user_wise_ndcg_at_10": 0.18,
    "user_wise_mrr": 0.35,
    "user_wise_recall_at_10": 0.15,
    "user_wise_precision_at_10": 0.15,
}


def _ylim_from(values: list[float], metric: str = "user_wise_auc"):
    finite = [v for v in values if v is not None and not np.isnan(v)]
    floor = _METRIC_YLIM_FLOOR.get(metric, 0.45)
    if not finite:
        return floor, 1.0
    return max(floor, min(finite) - 0.02), min(1.0, max(finite) + 0.05)


def _save(fig, out_base: Path, extra_artists=()) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=160,
                bbox_inches="tight", pad_inches=0.4,
                bbox_extra_artists=tuple(extra_artists))
    fig.savefig(out_base.with_suffix(".pdf"),
                bbox_inches="tight", pad_inches=0.4,
                bbox_extra_artists=tuple(extra_artists))
    print(f"Saved: {out_base.with_suffix('.png')}")


def _plot_line(ax, ns: list[int], values: list[float], fallbacks: list[bool],
               color: str, label: str) -> None:
    """Plot a dataset line with markers. Fallback points use hollow markers;
    the connecting segment touching a fallback is dashed."""
    xs = np.array(ns, dtype=float)
    ys = np.array(values, dtype=float)
    fbs = np.array(fallbacks, dtype=bool)
    mask = ~np.isnan(ys)
    if not mask.any():
        return
    order = np.argsort(xs[mask])
    xs = xs[mask][order]
    ys = ys[mask][order]
    fbs = fbs[mask][order]

    for i in range(len(xs) - 1):
        style = "--" if (fbs[i] or fbs[i + 1]) else "-"
        ax.plot(xs[i:i + 2], ys[i:i + 2], linestyle=style, color=color,
                linewidth=2.2, alpha=0.9, zorder=2)

    real = ~fbs
    if real.any():
        ax.scatter(xs[real], ys[real], s=70, color=color, edgecolor="white",
                   linewidth=1.2, zorder=3, label=label)
    if fbs.any():
        ax.scatter(xs[fbs], ys[fbs], s=70, facecolors="white",
                   edgecolors=color, linewidth=1.8, zorder=3,
                   label=(label if not real.any() else None))


def _style_xonly_grid(ax) -> None:
    """Hero-style background grid, shared by every log-x training-size
    line plot (hero, scaling curves, pairwise win-rate): vertical (x)
    gridlines only — they tie the curves back to the training-set sizes
    that drive the story; horizontal lines add noise. Both tones sit
    well below the data ink (the seaborn whitegrid default is too
    prominent and competes with the curves)."""
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", which="major", color="0.80", linewidth=0.5,
            alpha=0.6)
    ax.grid(True, axis="x", which="minor", color="0.85", linewidth=0.3,
            alpha=0.4)


def _configure_x_axis(ax, ns: list[float], x_axis_mode: str = "users") -> None:
    ax.set_xscale("log")
    ns = _apply_axis_bounds(ns)
    if ns:
        lo, hi = min(ns), max(ns)
        ax.set_xlim(lo * 0.7, hi * 1.4)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: _format_n(int(x)) if x >= 1 else ""))
    ax.set_xlabel(_x_axis_label(x_axis_mode))
    _style_xonly_grid(ax)


def _add_legends(ax, datasets_with_colors: list[tuple[str, str]],
                 show_llm: bool, show_cf_full: bool,
                 show_intersection: bool) -> list:
    """Two side-by-side legend boxes to the right of the axes. Returns the
    list of legend artists so the caller can pass them as
    `bbox_extra_artists` to savefig — otherwise `bbox_inches="tight"` can
    under-size the right-edge crop and clip the rightmost legend text.

    1. Dataset → color: one line-and-marker handle per dataset, in its
       plotted color.
    2. Style → semantics (grey): circle for CF, dashed for gpt-5 LLM,
       dotted for CF full-train, star for CF=LLM intersection.
       Only shown if at least one of those reference overlays is active.
       The legend's star marker stays grey (a generic style legend); the
       on-plot markers are dataset-colored."""
    legends: list = []
    ds_handles = [
        Line2D([0], [0], color=color, marker="o", linestyle="-",
               linewidth=2.0, markersize=7, label=label)
        for label, color in datasets_with_colors
    ]
    legend_ds = ax.legend(handles=ds_handles, loc="upper left",
                          bbox_to_anchor=(1.02, 1.0),
                          framealpha=0.9, fontsize=11, borderaxespad=0.)
    ax.add_artist(legend_ds)
    legends.append(legend_ds)

    if not (show_llm or show_cf_full or show_intersection):
        return legends
    style_handles = [
        Line2D([0], [0], color="grey", marker="o", linestyle="-",
               linewidth=2.0, markersize=7, label="Interactions"),
    ]
    if show_llm:
        style_handles.append(
            Line2D([0], [0], color="grey", linestyle="--",
                   linewidth=2.0, label="Text (zero-shot LLM)"))
    if show_cf_full:
        style_handles.append(
            Line2D([0], [0], color="grey", linestyle=":",
                   linewidth=2.0, label="Interactions full-train"))
    if show_intersection:
        style_handles.append(
            Line2D([0], [0], color="grey", marker="*", linestyle="",
                   markersize=14, markeredgecolor="white",
                   markeredgewidth=0.8, label="Crossover"))
    legend_style = ax.legend(handles=style_handles, loc="lower left",
                             bbox_to_anchor=(1.02, 0.0),
                             framealpha=0.9, fontsize=11, borderaxespad=0.)
    legends.append(legend_style)
    return legends


def plot_per_dataset(dataset_dir: str, label: str, metric: str, split: str,
                     out_base: Path, show_llm: bool, show_cf_full: bool,
                     show_intersection: bool, show_extrap_intersection: bool,
                     x_axis_mode: str = "users",
                     ) -> dict[int, tuple[float, bool]]:
    """X-axis can show either configured train users (`x_axis_mode='users'`,
    default) or training interactions (`'interactions'`). Each mode reads
    a disjoint set of CF runs (the `n_train_users`-cap ablation vs the
    `n_train_interactions`-cap ablation; see `_resolve_actual_n`). Returns
    empty dict if the dataset has no runs for the requested axis."""
    data = _best_by_val(dataset_dir, metric, split, axis=x_axis_mode)
    if not data:
        return data
    ns = sorted(data.keys())
    values = [data[n][0] for n in ns]
    fallbacks = [data[n][1] for n in ns]

    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    color = DATASET_COLORS.get(dataset_dir, "#5B7FA5")
    _plot_line(ax, ns, values, fallbacks, color, f"{label}")

    for n, v in zip(ns, values):
        if not np.isnan(v):
            ax.annotate(f"{v:.3f}", (n, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=10, color=color)

    y_values = list(values)
    extra_xs: list[float] = []
    needs_llm = show_llm or show_intersection or show_extrap_intersection
    llm_auc = _load_llm_test_auc(dataset_dir, metric) if needs_llm else None
    if show_llm and llm_auc is not None:
        ax.axhline(llm_auc, color=color, linestyle="--", linewidth=2.0,
                   alpha=0.9)
        y_values.append(llm_auc)
    if show_cf_full:
        cf_full_metric = _load_full_train_cf_metric(dataset_dir, split, metric)
        if cf_full_metric is not None:
            ax.axhline(cf_full_metric, color=color, linestyle=":",
                       linewidth=2.0, alpha=0.75)
            y_values.append(cf_full_metric)
    if show_intersection or show_extrap_intersection:
        result = _intersection_point(data, llm_auc)
        if result is not None:
            x, y, kind = result
            draw = ((kind == "interpolated" and show_intersection) or
                    (kind == "extrapolated" and show_extrap_intersection))
            if draw:
                ax.scatter([x], [y], marker="*", s=240, color=color,
                           edgecolor="white", linewidth=1.0, zorder=4)
                if kind == "extrapolated":
                    extra_xs.append(x)

    _configure_x_axis(ax, ns + extra_xs, x_axis_mode)
    ax.set_ylabel(_metric_ylabel(metric))
    ax.set_title(f"{label} — Interactions scaling curve (best config per N via validation)")
    ax.set_ylim(*_ylim_from(y_values, metric))
    legends = _add_legends(ax, [(label, color)], show_llm, show_cf_full,
                           show_intersection or show_extrap_intersection)
    _save(fig, out_base, extra_artists=legends)
    plt.close(fig)
    return data


def _draw_combined_panel(
        ax, datasets: list[tuple[str, str]], metric: str, split: str,
        per_dataset_cache: dict[tuple[str, str], dict[int, tuple[float, bool]]],
        show_llm: bool, show_cf_full: bool,
        show_intersection: bool, show_extrap_intersection: bool,
        x_axis_mode: str,
) -> tuple[list[float], list[float]]:
    """Draw the per-dataset CF curves (+ optional LLM hlines, CF-full
    hlines, and CF↔LLM intersection stars) for one combined panel.
    Returns `(all_values, all_ns)` so the caller can size axes."""
    all_values: list[float] = []
    all_ns: list[float] = []
    for dataset_dir, label in datasets:
        cache_key = (dataset_dir, x_axis_mode)
        data = per_dataset_cache.get(cache_key)
        if data is None:
            data = _best_by_val(dataset_dir, metric, split, axis=x_axis_mode)
            per_dataset_cache[cache_key] = data
        if not data:
            continue
        ns = sorted(data.keys())
        values = [data[n][0] for n in ns]
        fallbacks = [data[n][1] for n in ns]
        all_values.extend(values)
        all_ns.extend(ns)
        color = DATASET_COLORS.get(dataset_dir, "#888888")
        _plot_line(ax, ns, values, fallbacks, color, f"{label}")

        needs_llm = (show_llm or show_intersection
                     or show_extrap_intersection)
        llm_auc = (_load_llm_test_auc(dataset_dir, metric)
                   if needs_llm else None)
        if show_llm and llm_auc is not None:
            ax.axhline(llm_auc, color=color, linestyle="--",
                       linewidth=1.8, alpha=0.9)
            all_values.append(llm_auc)
        if show_cf_full:
            cf_full_metric = _load_full_train_cf_metric(
                dataset_dir, split, metric)
            if cf_full_metric is not None:
                ax.axhline(cf_full_metric, color=color, linestyle=":",
                           linewidth=1.6, alpha=0.65)
                all_values.append(cf_full_metric)
        if show_intersection or show_extrap_intersection:
            result = _intersection_point(data, llm_auc)
            if result is not None:
                x, y, kind = result
                draw = ((kind == "interpolated" and show_intersection) or
                        (kind == "extrapolated"
                         and show_extrap_intersection))
                if draw:
                    ax.scatter([x], [y], marker="*", s=220, color=color,
                               edgecolor="white", linewidth=1.0, zorder=4)
                    if kind == "extrapolated":
                        all_ns.append(x)
    return all_values, all_ns


def _add_inset_legend(ax, datasets_with_colors: list[tuple[str, str]],
                      show_llm: bool, show_cf_full: bool,
                      show_intersection: bool):
    """Single combined legend rendered INSIDE the axes (lower-right). Used
    by the side-by-side family-split layout where the per-axes legends
    can't sit outside the figure without colliding with the neighbor
    panel. One handle per dataset (colored) plus the shared style entries
    in grey."""
    handles = [
        Line2D([0], [0], color=color, marker="o", linestyle="-",
               linewidth=2.0, markersize=7, label=label)
        for label, color in datasets_with_colors
    ]
    if show_llm:
        handles.append(
            Line2D([0], [0], color="grey", linestyle="--",
                   linewidth=2.0, label="Text (zero-shot LLM)"))
    if show_cf_full:
        handles.append(
            Line2D([0], [0], color="grey", linestyle=":",
                   linewidth=2.0, label="Interactions full-train"))
    if show_intersection:
        handles.append(
            Line2D([0], [0], color="grey", marker="*", linestyle="",
                   markersize=14, markeredgecolor="white",
                   markeredgewidth=0.8, label="Crossover"))
    return ax.legend(handles=handles, loc="lower right",
                     fontsize=9, framealpha=0.92)


def plot_combined(datasets: list[tuple[str, str]], metric: str, split: str,
                  title: str, out_base: Path,
                  per_dataset_cache: dict[str, dict[int, tuple[float, bool]]],
                  show_llm: bool, show_cf_full: bool,
                  show_intersection: bool, show_extrap_intersection: bool,
                  x_axis_mode: str = "users",
                  ) -> None:
    """Same x-axis semantics as `plot_per_dataset` — each mode reads a
    disjoint set of CF runs (users-cap vs interactions-cap ablation).
    Datasets without runs for the requested axis are silently skipped.

    Layout: when `datasets` spans both Amazon and Goodreads families,
    render two side-by-side panels (sharey=True) with per-panel titles
    ("Amazon" / "Goodreads") and a single combined inset legend in each
    panel. Single-family calls keep the original one-panel layout with
    legends outside the axes."""
    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]
    ylabel = _metric_ylabel(metric)
    show_intersection_any = show_intersection or show_extrap_intersection

    if amazon and goodreads:
        fig, axes = plt.subplots(1, 2, figsize=(17.0, 4.0), sharey=True)
        panel_values: list[float] = []
        for ax_i, (family_name, family_ds) in zip(
                axes, [("Amazon", amazon), ("Goodreads", goodreads)]):
            values, ns = _draw_combined_panel(
                ax_i, family_ds, metric, split, per_dataset_cache,
                show_llm, show_cf_full, show_intersection,
                show_extrap_intersection, x_axis_mode)
            _configure_x_axis(ax_i, ns, x_axis_mode)
            ax_i.set_title(family_name)
            panel_values.extend(values)
        ylim = _ylim_from(panel_values, metric)
        axes[0].set_ylim(*ylim)
        axes[0].set_ylabel(ylabel)
        # Right panel inherits ylim via sharey; clear its ylabel.
        axes[1].set_ylabel("")
        fig.suptitle(title, y=1.02, fontweight="bold")
        legends = []
        for ax_i, family_ds in zip(axes, [amazon, goodreads]):
            ds_with_colors = [(label, DATASET_COLORS.get(dset, "#888888"))
                              for dset, label in family_ds]
            legends.append(_add_inset_legend(
                ax_i, ds_with_colors, show_llm, show_cf_full,
                show_intersection_any))
        _save(fig, out_base, extra_artists=tuple(legends))
        plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(7.3, 4.0))
    all_values, all_ns = _draw_combined_panel(
        ax, datasets, metric, split, per_dataset_cache,
        show_llm, show_cf_full, show_intersection,
        show_extrap_intersection, x_axis_mode)
    _configure_x_axis(ax, all_ns, x_axis_mode)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*_ylim_from(all_values, metric))
    ds_with_colors = [(label, DATASET_COLORS.get(dset, "#888888"))
                      for dset, label in datasets]
    legends = _add_legends(ax, ds_with_colors, show_llm, show_cf_full,
                           show_intersection_any)
    _save(fig, out_base, extra_artists=legends)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Paper-hero plot. Self-contained from here through `plot_paper_hero` — does
# not alter any of the per-dataset / combined plots above.
# ---------------------------------------------------------------------------

_INT_PER_USER_CACHE: dict[str, float] = {}

_SPLIT_STATS_TOKEN = "Split summary stats: "


def _parse_split_stats_ratio(fp_str: str) -> float | None:
    """Parse one CF eval.log; return train interactions per train user
    from its `Split summary stats: {...}` line, or None on any failure."""
    try:
        with open(fp_str) as fh:
            for line in fh:
                idx = line.find(_SPLIT_STATS_TOKEN)
                if idx < 0:
                    continue
                stats = ast.literal_eval(
                    line[idx + len(_SPLIT_STATS_TOKEN):].strip())
                es = stats["eval_split"]
                train_int = es["interactions"]["train"]["count"]
                train_usr = es["users"]["train"]["count"]
                if train_usr > 0:
                    return float(train_int) / float(train_usr)
    except (OSError, SyntaxError, ValueError, KeyError):
        pass
    return None


def _interactions_per_train_user_from_log(dataset: str) -> float | None:
    """Return train interactions per train user for `dataset` from
    `eval_data_split`'s `Split summary stats` log line.

    This is the right denominator: training excludes test/val users (whose
    per-user interaction counts are systematically inflated by
    `min_eval_nonreview_ratings` — for Mystery, this skews the naive
    global ratio by ~12%). Under uniform-random user subsampling
    (seed=123, `eval_data_split.py:_rng.choice`), the value here is the
    unbiased estimator of mean interactions per sampled train user with
    <1% sampling CV for K ≥ 10K train users.

    Some datasets (e.g. History) have results from two DB snapshots co-
    existing; the older snapshot has a different ratio. We pick the modal
    ratio across all parseable logs (rounded to 3 decimals) so the
    dominant snapshot wins — which is what the rest of the pipeline uses.
    Returns None if no log is parseable."""
    counts: dict[float, int] = {}
    for split in ("validation", "test"):
        split_dir = RESULTS_ROOT / dataset / split
        if not split_dir.is_dir():
            continue
        pattern = str(split_dir / "**" / "*collaborative_filtering*.log")
        for fp_str in _glob.glob(pattern, recursive=True):
            ratio = _parse_split_stats_ratio(fp_str)
            if ratio is None:
                continue
            key = round(ratio, 3)
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _interactions_per_user_from_eval_stats(dataset: str) -> float | None:
    """Fallback: `n_interactions / n_users` from any CF eval_stats.json.
    Over-counts because test/val users (with inflated review counts) are
    included; delta vs the log-based number is 0.5–12% depending on
    dataset. Used only if the log-based path fails."""
    for split in ("validation", "test"):
        split_dir = RESULTS_ROOT / dataset / split
        if not split_dir.is_dir():
            continue
        pattern = str(split_dir / "**"
                      / "*collaborative_filtering*eval_stats.json")
        for fp_str in _glob.glob(pattern, recursive=True):
            try:
                with open(fp_str) as fh:
                    data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
            dd = data.get("data_details", {})
            nu = dd.get("n_users")
            ni = dd.get("n_interactions")
            if nu and ni and nu > 0:
                return float(ni) / float(nu)
    return None


def _interactions_per_user(dataset: str) -> float | None:
    """Mean training interactions per training user for `dataset`. Used to
    convert configured `n_train_users` into expected `n_train_interactions`
    for the interactions-x-axis variant of the paper-hero plot.

    Primary path uses `_interactions_per_train_user_from_log` (parses the
    `Split summary stats` log line); falls back to
    `_interactions_per_user_from_eval_stats` (eval_stats.json ratio, ~2-12%
    inflated). Result is cached per dataset."""
    if dataset in _INT_PER_USER_CACHE:
        return _INT_PER_USER_CACHE[dataset]
    val = _interactions_per_train_user_from_log(dataset)
    if val is None:
        val = _interactions_per_user_from_eval_stats(dataset)
    if val is not None:
        _INT_PER_USER_CACHE[dataset] = val
    return val


def _curve_xy(data: dict[int, tuple[float, bool]],
              ) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (xs, ys) for the real (non-fallback) points only.
    Fallbacks are validation-AUCs and would mix metrics on a test plot.
    `xs` are taken directly from `data.keys()` — already in the units of
    whichever axis the loader was filtered on."""
    items = sorted((n, v) for n, v in data.items() if not v[1])
    if not items:
        return np.array([]), np.array([])
    xs = np.array([n for n, _ in items], dtype=float)
    ys = np.array([v[0] for _, v in items], dtype=float)
    return xs, ys


def _aggregate_curve(curves: list[tuple[np.ndarray, np.ndarray]],
                     n_points: int = 60
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the per-dataset curves on a common log-x grid. Only covers
    the x-range where every contributing dataset has data (no
    extrapolation); the aggregate is for visual storytelling, not for
    intersection inference."""
    valid = [(xs, ys) for xs, ys in curves if len(xs) >= 2]
    if len(valid) < 2:
        return np.array([]), np.array([])
    log_xs = [np.log10(xs) for xs, _ in valid]
    lo = max(lx.min() for lx in log_xs)
    hi = min(lx.max() for lx in log_xs)
    if hi <= lo:
        return np.array([]), np.array([])
    grid = np.linspace(lo, hi, n_points)
    interp = []
    for (xs, ys), lx in zip(valid, log_xs):
        order = np.argsort(lx)
        interp.append(np.interp(grid, lx[order], ys[order]))
    return 10 ** grid, np.mean(interp, axis=0)


def _x_axis_scale(dataset_dir: str, x_axis_mode: str) -> float | None:
    """No-op multiplier kept for plot-function signature symmetry. The
    actual axis switch happens upstream in the data loaders (`_load_split`
    / `_load_cf_runs_full` filter to `n_train_users`-axis or
    `n_train_interactions`-axis runs based on `axis=x_axis_mode`), so the
    x-values reaching the plot functions are already in the right units
    — no per-dataset conversion needed. Returns 1.0 unconditionally.
    `_interactions_per_user` is a public helper that the plotting
    pipeline does not use."""
    del dataset_dir, x_axis_mode  # unused; signature retained
    return 1.0


def _x_axis_label(x_axis_mode: str) -> str:
    return ("Train user-item interactions (log-scale)"
            if x_axis_mode == "interactions"
            else "Train users (log-scale)")


def _metric_ylabel(metric: str, *, long_mrr: bool = False) -> str:
    """Y-axis label for a metric panel. Just the metric display label;
    the data split is intentionally omitted (the caller puts it in the
    figure caption). `long_mrr=True` spells MRR out as 'Mean Reciprocal
    Rank' (the hero figure's choice); otherwise the short
    `metric_display_label` form ('MRR') is used."""
    if long_mrr and metric == "user_wise_mrr":
        return "Mean Reciprocal Rank"
    return metric_display_label(metric)


def _winrate_ylabel(metric: str) -> str:
    """Y-axis label for every win-rate plot: 'CF win-rate' / '(<Metric>)'
    split across two lines so it stays narrow next to the axis. Split
    omitted by design — callers add it to the caption."""
    return f"Win-rate vs Text ({metric_display_label(metric)})"


def _max_tie_rate(rates_iter) -> float:
    """Max tie fraction across one or more anchor_to_triple dicts
    (triple = (llm_frac, tie_frac, cf_frac)). Used to decide whether the
    Tie entry should appear in the legend at all — if no in-plot tie
    segment is wide enough to render its `[0-9]+%` label, the legend
    entry is uninformative and just adds clutter."""
    best = 0.0
    for d in rates_iter:
        for _, triple in d.items():
            t = float(triple[1])
            if t > best:
                best = t
    return best


def _stacked_bar_handles(include_tie: bool) -> list:
    """Legend handles for stacked-bar plots. Tie is conditionally
    included based on whether any panel's tie segment is wide enough to
    show its in-plot percentage label."""
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=_STACK_COLORS["cf"],
                      alpha=0.88, label="Interactions wins"),
    ]
    if include_tie:
        handles.append(plt.Rectangle((0, 0), 1, 1,
                                     color=_STACK_COLORS["tie"],
                                     alpha=0.88, label="Tie"))
    handles.append(plt.Rectangle((0, 0), 1, 1, color=_STACK_COLORS["llm"],
                                 alpha=0.88, label="Text wins"))
    return handles


def _draw_hero_dataset_layer(ax, dataset_dir: str, data: dict, color: str,
                             metric: str,
                             ) -> tuple[np.ndarray, np.ndarray, float | None,
                                        tuple[float, float] | None]:
    """Draw the faded per-dataset background layer (CF curve + LLM hline +
    extrapolated-crossing tail) for one dataset. Returns
    `(xs, ys, llm_auc, extrap_xy)` so the caller can extend axis ranges
    and collect family aggregates. `data` keys are already in the units
    of the requested axis (the loader was filtered upstream)."""
    xs, ys = _curve_xy(data)
    if len(xs) >= 2:
        ax.plot(xs, ys, "-", color=color, linewidth=1.4,
                alpha=0.40, zorder=2)
        ax.scatter(xs, ys, s=22, color=color, alpha=0.55,
                   edgecolor="white", linewidth=0.5, zorder=2)

    llm_auc = _load_llm_test_auc(dataset_dir, metric)
    if llm_auc is not None:
        ax.axhline(llm_auc, color=color, linestyle="--",
                   linewidth=1.0, alpha=0.42, zorder=1)

    extrap_xy: tuple[float, float] | None = None
    inter = _intersection_point(data, llm_auc)
    if inter is not None and len(xs) >= 1:
        ix, iy, kind = inter
        if kind == "extrapolated":
            x_last, y_last = float(xs[-1]), float(ys[-1])
            ax.plot([x_last, ix], [y_last, iy], "--", color=color,
                    linewidth=1.2, alpha=0.45, zorder=2)
            extrap_xy = (ix, iy)
        ax.scatter([ix], [iy], marker="*", s=90, color=color,
                   alpha=0.55, edgecolor="white", linewidth=0.6,
                   zorder=3)
    return xs, ys, llm_auc, extrap_xy


def _draw_hero_family_foreground(ax, family: str,
                                 family_curves: list[tuple[np.ndarray,
                                                           np.ndarray]],
                                 family_llms: list[float],
                                 ) -> tuple[np.ndarray, np.ndarray,
                                            float | None]:
    """Draw the bold aggregated CF curve + mean LLM line for one family.
    Returns the aggregated `(xs, ys, mean_llm)` so the caller can extend
    axis ranges. Either output may be empty / None if the family has too
    little data to aggregate."""
    fcolor = FAMILY_COLORS[family]

    agg_xs, agg_ys = np.array([]), np.array([])
    if family_curves:
        agg_xs, agg_ys = _aggregate_curve(family_curves)
        if len(agg_xs) >= 2:
            ax.plot(agg_xs, agg_ys, "-", color=fcolor, linewidth=3.6,
                    alpha=0.95, zorder=5)
            # No endpoint markers on the aggregated line: circle markers
            # are reserved for CF = LLM crossings (open = extrapolated)
            # in this figure's visual vocabulary. The curve's direct label
            # ("Interactions (CF)") is drawn later by
            # `_draw_hero_curve_label` — its slope-following rotation needs
            # the final axis limits, which aren't set yet at this point.

    mean_llm: float | None = None
    if family_llms:
        mean_llm = float(np.mean(family_llms))
        ax.axhline(mean_llm, color=fcolor, linestyle="--",
                   linewidth=2.4, alpha=0.85, zorder=4)
        # Label the dashed line directly on the plot, hugging the left
        # axis (x in axes-frac, y in data); the legend carries no
        # separate handle for this line.
        ax.text(0.012, mean_llm, "Text (zero-shot LLM)",
                transform=ax.get_yaxis_transform(),
                ha="left", va="bottom",
                color=fcolor, fontsize=12, fontweight="semibold",
                zorder=6)
    return agg_xs, agg_ys, mean_llm


def _hero_legend_handles_combined(active_families: list[str]) -> list:
    """Style legend for the direct-labeled hero figure: grey handles that
    spell out the visual vocabulary — solid = Interactions, dashed = Text,
    thick = family mean, thin/faded = per-dataset, star = crossover. Model
    naming in the legend is deliberately bare ("Interactions" / "Text");
    the method glosses live in the in-plot annotations ("Interactions
    (CF)" / "Text (zero-shot LLM)"). `active_families` is unused (kept
    for call-site stability)."""
    del active_families
    return [
        Line2D([0], [0], color="grey", linewidth=3.0,
               label="Interactions (mean)"),
        Line2D([0], [0], color="grey", linewidth=1.4, alpha=0.55,
               label="Interactions (per-dataset)"),
        Line2D([0], [0], color="grey", linestyle="--", linewidth=2.4,
               label="Text (mean)"),
        Line2D([0], [0], color="grey", linestyle="--", linewidth=1.0,
               alpha=0.55, label="Text (per-dataset)"),
        Line2D([0], [0], color="grey", marker="*", linestyle="",
               markersize=14, markeredgecolor="white", markeredgewidth=0.8,
               label="Crossover"),
    ]


def _draw_hero_avg_crossing_star(ax, agg_xs: np.ndarray, agg_ys: np.ndarray,
                                 mean_llm: float | None, fcolor: str
                                 ) -> tuple[float, float] | None:
    """Star marker where the bold aggregated CF curve crosses the bold
    aggregated LLM dashed line. Linear interp in log-n space via
    `_interpolate_intersection`. Returns (x, y) of the star, or None when
    aggregation didn't yield enough data or there's no LLM mean to chase."""
    if len(agg_xs) < 2 or mean_llm is None:
        return None
    inter = _interpolate_intersection(agg_xs.tolist(), agg_ys.tolist(),
                                      mean_llm)
    if inter is None:
        return None
    xstar, kind = inter
    if kind == "extrapolated":
        x_last, y_last = float(agg_xs[-1]), float(agg_ys[-1])
        ax.plot([x_last, xstar], [y_last, mean_llm], "--", color=fcolor,
                linewidth=3.0, alpha=0.85, zorder=5)
    ax.scatter([xstar], [mean_llm], marker="*", s=420, color=fcolor,
               edgecolor="white", linewidth=1.6, zorder=8)
    return float(xstar), float(mean_llm)


# Where along the bold aggregated curve the "Interactions (CF)" direct label
# anchors, as a fraction of the curve's log-x span — tuned per family so the
# label rides each curve's steep mid-rise (below the dashed Text line, clear
# of the crossover star). Amazon's climb starts later in its span than
# Goodreads', hence the larger fraction.
_HERO_CURVE_LABEL_FRAC = {"amazon": 0.64, "goodreads": 0.5}


def _draw_hero_curve_label(ax, agg_xs: np.ndarray, agg_ys: np.ndarray,
                           family: str) -> None:
    """Direct label for the bold aggregated CF curve: tilted to follow the
    curve's local slope and nestled just above the line at the mid-rise.

    MUST be called after the axes' final x/y limits are set — the rotation
    angle and the perpendicular offset are computed in display space (log
    x-scale + panel aspect ratio), so calling earlier would bake in wrong
    limits."""
    if len(agg_xs) < 2:
        return
    fcolor = FAMILY_COLORS[family]
    logx = np.log10(agg_xs)
    frac = _HERO_CURVE_LABEL_FRAC.get(family, 0.5)
    target = logx[0] + frac * (logx[-1] - logx[0])
    i = int(np.searchsorted(logx, target))
    i = max(1, min(i, len(agg_xs) - 2))
    # Local slope in display coords, from the anchor's neighbors.
    x0, y0 = ax.transData.transform((agg_xs[i - 1], agg_ys[i - 1]))
    x1, y1 = ax.transData.transform((agg_xs[i + 1], agg_ys[i + 1]))
    angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    # Offset the text perpendicular to the local slope (in points) so it
    # rides just above the line instead of sitting on it.
    rad = np.radians(angle)
    dist = 9.0
    ax.annotate("Interactions (CF)",
                xy=(float(agg_xs[i]), float(agg_ys[i])),
                xytext=(-dist * np.sin(rad), dist * np.cos(rad)),
                textcoords="offset points",
                ha="center", va="center",
                rotation=angle, rotation_mode="anchor",
                color=fcolor, fontsize=12, fontweight="semibold",
                zorder=6)


def _populate_hero_panel(
    ax, family: str, ds_list: list[tuple[str, str]], metric: str,
    split: str, x_axis_mode: str,
    cache: dict[tuple[str, str], dict[int, tuple[float, bool]]],
) -> tuple[list[float], list[float],
           list[tuple[np.ndarray, np.ndarray]], list[float],
           tuple[np.ndarray, np.ndarray]]:
    """Draw one family's worth of content on `ax` (per-dataset background +
    bold aggregated foreground + CF=LLM star). Returns
    `(all_xs, all_ys, family_curves, family_llms, (agg_xs, agg_ys))` so the
    caller can size axes, assemble legends, and direct-label the bold
    aggregated curve once the final axis limits are set."""
    all_xs: list[float] = []
    all_ys: list[float] = []
    family_curves: list[tuple[np.ndarray, np.ndarray]] = []
    family_llms: list[float] = []
    for dataset_dir, _label in ds_list:
        cache_key = (dataset_dir, x_axis_mode)
        data = cache.get(cache_key)
        if data is None:
            data = _best_by_val(dataset_dir, metric, split,
                                axis=x_axis_mode)
            cache[cache_key] = data
        if not data:
            print(f"  [paper-hero] skipping {dataset_dir}: "
                  f"no CF runs on axis={x_axis_mode}")
            continue
        color = DATASET_COLORS.get(dataset_dir, "#888888")
        xs, ys, llm_auc, extrap_xy = _draw_hero_dataset_layer(
            ax, dataset_dir, data, color, metric)
        if len(xs) >= 2:
            family_curves.append((xs, ys))
            all_xs.extend(xs.tolist())
            all_ys.extend(ys.tolist())
        if llm_auc is not None:
            family_llms.append(llm_auc)
            all_ys.append(llm_auc)
        # Note: per-dataset extrapolated CF=LLM crossings (`extrap_xy`) are
        # intentionally NOT used to extend the x-axis — those dashed tails
        # can stretch far beyond observed data and would crowd the plot.

    agg_xs, agg_ys, mean_llm = _draw_hero_family_foreground(
        ax, family, family_curves, family_llms)
    if len(agg_xs) >= 2:
        all_xs.extend(agg_xs.tolist())
        all_ys.extend(agg_ys.tolist())
    if mean_llm is not None:
        all_ys.append(mean_llm)
    fcolor = FAMILY_COLORS[family]
    star_xy = _draw_hero_avg_crossing_star(ax, agg_xs, agg_ys, mean_llm,
                                           fcolor)
    if star_xy is not None:
        all_xs.append(star_xy[0])
        all_ys.append(star_xy[1])
    return all_xs, all_ys, family_curves, family_llms, (agg_xs, agg_ys)


def _aligned_hero_ylims(
    per_panel_ys: list[list[float]],
    per_panel_llms: list[list[float]],
    metric: str,
) -> list[tuple[float, float]]:
    """Pick (ymin, ymax) per panel so every panel shares the same ymin
    while each panel's mean-LLM dashed line sits at *exactly* the same
    vertical fraction within its axes box. Alignment is exact by
    construction, not approximate.

    Mathematics: with natural data extent [d_lo_i, d_hi_i] (from
    `_ylim_from`) and family-mean LLM L_i per panel, set the shared
    `y0 = min_i d_lo_i` and pick a fraction `f` so that for every panel
        ymax_i = y0 + (L_i - y0) / f
    Constraints:
        ymax_i >= d_hi_i  ⇔  f <= (L_i - y0)/(d_hi_i - y0)        [data fit]
        ymax_i <= 1       ⇔  f >= (L_i - y0)/(1 - y0)             [matplotlib cap]
    So feasibility requires
        f_cap := max_i (L_i - y0)/(1 - y0)
              <= min_i (L_i - y0)/(d_hi_i - y0) =: f_top
    We pick `f = f_top` — minimum total stretch: one panel sits tight
    at the top (ymax_i == d_hi_i), the other has extra headroom. By
    construction (L_i - y0)/(ymax_i - y0) == f for every i, so the
    LLM dashed lines align across panels to floating-point precision.

    Falls back to per-panel `_ylim_from` if any panel lacks an LLM mean
    or if `y0 == d_hi_i` for some panel (degenerate)."""
    natural = [_ylim_from(ys, metric) for ys in per_panel_ys]
    means: list[float | None] = [
        float(np.mean(L)) if L else None for L in per_panel_llms
    ]
    if any(m is None for m in means):
        return natural

    y0 = min(lo for lo, _ in natural)
    cap = 1.0
    eps = 1e-12

    f_top_candidates = []
    f_cap_candidates = []
    for (_lo, hi), L in zip(natural, means):
        assert L is not None
        if hi - y0 <= eps or cap - y0 <= eps:
            return natural
        f_top_candidates.append((L - y0) / (hi - y0))
        f_cap_candidates.append((L - y0) / (cap - y0))
    f_top = min(f_top_candidates)
    f_cap = max(f_cap_candidates)
    if f_cap > f_top + eps or f_top <= 0:
        return natural

    f = f_top
    out: list[tuple[float, float]] = []
    for L in means:
        assert L is not None
        ymax_i = y0 + (L - y0) / f
        out.append((y0, ymax_i))
    return out


def _embolden_1m_tick(ax) -> None:
    """Bold the "1.0M" x-tick label — the headline number behind the paper
    title ("a description is worth a million clicks"). Weight alone carries
    the emphasis; the tick keeps the normal label color. Needs a canvas
    draw first so the auto LogLocator tick-label artists exist; the styling
    persists through savefig's redraw because xlim is already fixed (tick
    positions don't change).

    Resets every label to normal weight before bolding 1M so the call is
    idempotent: matplotlib reuses tick-label Text artists positionally
    across a relayout (e.g. a later ``subplots_adjust`` resizing the axes),
    which can otherwise leave a stale bold on whichever value now occupies
    the previously-bolded slot. Callers that resize axes after first
    drawing must therefore call this *after* the final layout."""
    ax.figure.canvas.draw()
    for tick_val, lbl in zip(ax.get_xticks(), ax.get_xticklabels()):
        is_1m = tick_val > 0 and abs(np.log10(tick_val) - 6.0) < 1e-6
        lbl.set_fontweight("bold" if is_1m else "normal")


def _configure_hero_axis(ax, all_xs: list[float], x_axis_mode: str) -> None:
    ax.set_xscale("log")
    xs_filt = _apply_axis_bounds(all_xs)
    if xs_filt:
        lo, hi = min(xs_filt), max(xs_filt)
        ax.set_xlim(lo * 0.7, hi * 1.5)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: _format_n(int(x)) if x >= 1 else ""))
    ax.set_xlabel(_x_axis_label(x_axis_mode))
    _style_xonly_grid(ax)
    if x_axis_mode == "interactions":
        _embolden_1m_tick(ax)


def plot_paper_hero(datasets: list[tuple[str, str]], metric: str, split: str,
                    x_axis_mode: str, out_base: Path,
                    cache: dict[tuple[str, str],
                                dict[int, tuple[float, bool]]],
                    ) -> None:
    """Hero figure for the paper's first page. Two bold aggregated CF
    curves (Amazon, Goodreads) sit in the foreground, with the six
    per-dataset curves and per-dataset GPT-5 zero-shot lines faded into
    the background. Each family also gets its mean zero-shot LLM line in
    its foreground color. A prominent star marks the CF↔LLM crossing on
    each family's aggregated curve. Per-dataset extrapolated CF↔LLM
    crossings are drawn as dashed faded extensions ending in an open
    marker.

    `x_axis_mode`: "users" reads CF runs from the `n_train_users`-cap
    ablation; "interactions" reads CF runs from the
    `n_train_interactions`-cap ablation. Datasets with no runs for the
    requested axis are silently skipped.

    Layout: when both Amazon and Goodreads families are present, render
    two side-by-side panels (sharey=True). Single-family hero calls keep
    the original one-panel layout."""
    families: dict[str, list[tuple[str, str]]] = {
        "amazon": [(d, lbl) for d, lbl in datasets
                   if d.startswith("amazon_")],
        "goodreads": [(d, lbl) for d, lbl in datasets
                      if d.startswith("goodreads_")],
    }
    active_families = [f for f in ("amazon", "goodreads") if families[f]]
    # Hero y-axis carries the split prefix ("Test …" / "Validation …") since
    # this figure stands alone as the paper's Figure 1.
    ylabel = f"{split.capitalize()} {_metric_ylabel(metric, long_mrr=True)}"

    if len(active_families) >= 2:
        # Figure 1 spans the page. Adjust its height to keep the 4.85:1 aspect ratio.
        fig_h = 3.5 * _PAGE_WIDTH_CANVAS_SCALE
        fig, axes = plt.subplots(
            1, 2, figsize=(17.0 * _PAGE_WIDTH_CANVAS_SCALE, fig_h))
        per_panel_ys: list[list[float]] = []
        per_panel_llms: list[list[float]] = []
        per_panel_agg: list[tuple[np.ndarray, np.ndarray]] = []
        for ax_i, family in zip(axes, active_families):
            all_xs, all_ys, _fcurves, fllms, agg = _populate_hero_panel(
                ax_i, family, families[family], metric, split,
                x_axis_mode, cache)
            _configure_hero_axis(ax_i, all_xs, x_axis_mode)
            per_panel_ys.append(all_ys)
            per_panel_llms.append(fllms)
            per_panel_agg.append(agg)
            ax_i.set_title(family.capitalize())
        for ax_i, family, agg, (lo, hi) in zip(
                axes, active_families, per_panel_agg,
                _aligned_hero_ylims(per_panel_ys, per_panel_llms, metric)):
            ax_i.set_ylim(lo, hi)
            _draw_hero_curve_label(ax_i, agg[0], agg[1], family)
        axes[0].set_ylabel(ylabel)
        handles = _hero_legend_handles_combined(active_families)
        # Legend top 0.70in below the axes bottom, clear of the tick labels
        # and x-label (fixed in inches: their size doesn't scale with fig_h).
        # Compact spacing keeps the one-row legend about as wide as the two
        # panels; a wider legend would set the PDF's width (and so shrink
        # all text on the page).
        legend = fig.legend(
            handles=handles, loc="upper center",
            bbox_to_anchor=(0.5, fig.subplotpars.bottom - 0.70 / fig_h),
            ncol=5, framealpha=0.92,
            columnspacing=0.7, handlelength=1.3, handletextpad=0.35)
        _save(fig, out_base, extra_artists=(legend,))
        plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    all_xs, all_ys, _fcurves, _, agg = _populate_hero_panel(
        ax, active_families[0], families[active_families[0]], metric,
        split, x_axis_mode, cache)
    _configure_hero_axis(ax, all_xs, x_axis_mode)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*_ylim_from(all_ys, metric))
    _draw_hero_curve_label(ax, agg[0], agg[1], active_families[0])
    handles = _hero_legend_handles_combined(active_families)
    legend = fig.legend(
        handles=handles, loc="upper center",
        bbox_to_anchor=(0.5, -0.10), ncol=len(handles),
        framealpha=0.92, columnspacing=1.2, handletextpad=0.5)
    _save(fig, out_base, extra_artists=(legend,))
    plt.close(fig)


def run_paper_hero(split: str, metric: str,
                   datasets: list[tuple[str, str]],
                   x_axis_modes: list[str]) -> None:
    """Render every (family × x_axis_mode) combination for this split.
    Output paths mirror the existing combined-plot convention (split in
    dir, descriptive choices in the filename basename):
      imgs/amazon_all/<split>/cf_scaling_hero_x-<mode>.{png,pdf}
      imgs/goodreads_all/<split>/cf_scaling_hero_x-<mode>.{png,pdf}
      imgs/amazon_and_goodreads_all/<split>/cf_scaling_hero_x-<mode>.{png,pdf}

    Family variants follow the same gating rule as `plot_combined`: a
    family-only plot requires ≥2 datasets in that family, and the
    combined plot requires ≥1 in each family.

    Filename uses an underscore (not dot) to separate `cf_scaling_hero`
    from `x-<mode>` so `Path.with_suffix(".png")` doesn't strip the mode
    suffix — same gotcha that's why the existing `cf_scaling_curve.<split>`
    base loses its `.<split>` segment on save."""
    cache: dict[tuple[str, str], dict[int, tuple[float, bool]]] = {}
    print(f"\n=== paper-hero  split={split}  metric={metric} ===")

    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]

    groups: list[tuple[str, list[tuple[str, str]]]] = []
    # Combined cross-family group first so the headline figure renders
    # before the per-family variants.
    if amazon and goodreads:
        groups.append(("amazon_and_goodreads_all", datasets))
    if len(amazon) >= 2:
        groups.append(("amazon_all", amazon))
    if len(goodreads) >= 2:
        groups.append(("goodreads_all", goodreads))

    for family_dir, ds_subset in groups:
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / f"cf_scaling_hero_x-{mode}_{_filename_metric_slug(metric)}")
            plot_paper_hero(ds_subset, metric, split, mode, out, cache)


# ---------------------------------------------------------------------------
# Companion plots: per-user CF-vs-LLM win-rate (pairwise) and per-user
# CF − LLM AUC gap PDF. Self-contained — does not alter any of the
# existing per-dataset / combined / paper-hero plots above.
# ---------------------------------------------------------------------------

# (metric, resolved-path) -> per-user pandas.Series. Keyed on metric so the
# AUC / NDCG / MRR caches don't collide when one process renders several
# metrics in sequence.
_PER_USER_METRIC_CACHE: dict = {}
_CANDIDATE_DIGESTS: dict = {}   # resolved path -> per-user candidate digests
_SAME_CANDIDATES: set = set()   # resolved path pairs already checked


def _llm_model_value(split: str) -> str:
    """LLM model_name used as zero-shot baseline. Test: gpt-5; validation:
    gpt-5-mini.
    Overridable via ``configure_layout``."""
    return LLM_TEST_MODEL if split == "test" else LLM_VAL_MODEL


def _load_cf_runs_full(dataset: str, split: str, metric: str,
                       axis: str = "users") -> list[dict]:
    """Like `_load_split` but also captures the run's predictions CSV path.

    Filtering and `actual_n` binning follow the same axis rule as
    `_load_split` (see `_resolve_actual_n`). Row keys mirror `_load_split`
    (`select`, `report`, ...) and add `predictions_path` (Path | None).
    """
    split_dir = RESULTS_ROOT / dataset / split
    if not split_dir.is_dir():
        return []
    rows = []
    pattern = str(split_dir / "**" / "*collaborative_filtering*eval_stats.json")
    seen: set[str] = set()
    for fp_str in _glob.glob(pattern, recursive=True):
        es_path = Path(fp_str)
        key = str(es_path.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            with open(fp_str) as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        dd = data.get("data_details", {})
        pool = _compute_pool(dd)
        if pool is None or pool <= 0:
            continue
        actual_n = _resolve_actual_n(dd, axis)
        if actual_n is None:
            continue
        report = load_aggregate_metric(es_path, data, metric)
        if report is None:
            continue
        select = (report if _SELECTION_METRIC == metric
                  else load_aggregate_metric(es_path, data, _SELECTION_METRIC))
        if select is None:
            continue
        model_kwargs = data.get("classifier_details", {}).get(
            "model_kwargs", {})
        rows.append({
            "actual_n": actual_n,
            "pool": pool,
            "select": float(select),
            "report": float(report),
            "fingerprint": _fingerprint(model_kwargs),
            "run_order": _run_order(data, es_path),
            "predictions_path": find_predictions_csv(es_path),
        })
    return rows


def _best_cf_paths_per_n(dataset: str, metric: str, target_split: str,
                         axis: str = "users") -> dict[int, Path]:
    """For each `actual_n` (in `axis` units), return the predictions CSV
    path of the val-best config's target-split run. Skips entries where
    the target-split run is missing (fallback case — invalid for per-user
    win-rate) or the predictions CSV is absent. Selection of val-best uses
    ``_SELECTION_METRIC`` (default ``user_wise_ndcg_at_10``)."""
    val_rows = _load_cf_runs_full(dataset, "validation", metric, axis=axis)
    target_rows = (val_rows if target_split == "validation"
                   else _load_cf_runs_full(dataset, target_split, metric,
                                           axis=axis))

    target_lookup = _latest_cf_rows(target_rows)

    best_per_n: dict[int, dict] = {}
    for r in _latest_cf_rows(val_rows).values():
        n = r["actual_n"]
        cur = best_per_n.get(n)
        if cur is None or r["select"] > cur["select"]:
            best_per_n[n] = r

    out: dict[int, Path] = {}
    for n, r in best_per_n.items():
        key = (n, r["fingerprint"])
        if key not in target_lookup:
            continue
        target_run = target_lookup[key]
        preds = target_run.get("predictions_path")
        if preds is None:
            continue
        out[n] = preds
    return out


def _baseline_predictions_csv(dataset: str, split: str, *,
                              model_match: str, model_value: str,
                              metric: str) -> Path | None:
    """Find the latest predictions CSV for a baseline model in `dataset`
    on `split`. `model_match` is the classifier_details field to filter on:
    `"model_name"` (LLMs) or `"class_name"` (PopularityClassifier).
    Returns None if no matching run exists or its predictions CSV is
    missing. Dedupes resolved paths so symlinked copies don't double-count."""
    target_dir = RESULTS_ROOT / dataset / split
    if not target_dir.is_dir():
        return None
    runs: list[tuple[tuple, Path]] = []
    seen: set[str] = set()
    for fp_str in _glob.glob(str(target_dir / "**" / "*eval_stats.json"),
                             recursive=True):
        es = Path(fp_str)
        key = str(es.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            with open(fp_str) as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        cd = data.get("classifier_details", {})
        if cd.get(model_match) != model_value:
            continue
        value = load_aggregate_metric(es, data, metric)
        if value is None:
            continue
        preds = find_predictions_csv(es)
        if not preds:
            continue
        runs.append((_run_order(data, es), preds))
    if not runs:
        return None
    return max(runs, key=lambda x: x[0])[1]


def _per_user_metric(csv_path: Path, metric: str):
    """Cached per-user metric values for a predictions CSV. Hits
    `_PER_USER_METRIC_CACHE` keyed by `(metric, resolved path)` so each
    (CSV, metric) pair is computed at most once per process."""
    key = (metric, str(csv_path.resolve()))
    cached = _PER_USER_METRIC_CACHE.get(key)
    if cached is not None:
        return cached
    values = compute_per_user_metric_from_csv(csv_path, metric)
    _PER_USER_METRIC_CACHE[key] = values
    return values


def _prewarm_per_user_metric(paths: list[Path], metric: str,
                             workers: int = 0) -> None:
    """Parallel pre-population of `_PER_USER_METRIC_CACHE`. Reads every
    uncached predictions CSV in parallel via `multiprocessing.Pool`,
    using `workers` processes (default: half the CPU count, clamped to
    8). Skips paths already in the cache. Safe to call repeatedly —
    each new (split, axis) sweep will only fetch its uncached subset."""
    import os
    import multiprocessing as mp
    uncached: list[Path] = []
    for p in paths:
        if p is None:
            continue
        if (metric, str(p.resolve())) in _PER_USER_METRIC_CACHE:
            continue
        uncached.append(p)
    if not uncached:
        return
    if workers <= 0:
        workers = min(8, max(1, (os.cpu_count() or 2) // 2))
    workers = min(workers, len(uncached))
    print(f"  [pre-warm] {len(uncached)} CSVs × {workers} workers "
          f"({metric}) …", flush=True)
    args = [(p, metric) for p in uncached]
    with mp.Pool(workers) as pool:
        results = pool.starmap(compute_per_user_metric_from_csv, args)
    for p, values in zip(uncached, results):
        _PER_USER_METRIC_CACHE[(metric, str(p.resolve()))] = values


def _candidate_digests(csv_path: Path):
    key = str(csv_path.resolve())
    if key not in _CANDIDATE_DIGESTS:
        _CANDIDATE_DIGESTS[key] = candidate_digests(csv_path)
    return _CANDIDATE_DIGESTS[key]


def _paired_per_user(cf_csv: Path, llm_csv: Path, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-user metric values of both CSVs on their common users, without
    the users where either is NaN (e.g. single-class AUC). Raises
    ValueError when a common user has other candidates in each file (runs
    on datasets with other candidate draws)."""
    pair = (str(cf_csv.resolve()), str(llm_csv.resolve()))
    if pair not in _SAME_CANDIDATES:
        check_same_candidates(cf_csv, llm_csv, digests=_candidate_digests)
        _SAME_CANDIDATES.add(pair)
    cf = _per_user_metric(cf_csv, metric)
    llm = _per_user_metric(llm_csv, metric)
    common = cf.index.intersection(llm.index)
    cf_a = cf.reindex(common).values.astype(float)
    llm_a = llm.reindex(common).values.astype(float)
    valid = ~(np.isnan(cf_a) | np.isnan(llm_a))
    return cf_a[valid], llm_a[valid]


def _winrate_pairwise(cf_csv: Path, llm_csv: Path, metric: str) -> float:
    """Mean over users of `1[CF_metric > LLM_metric] + 0.5 · 1[tie]`,
    where ``metric`` is the per-user metric (AUC, NDCG@10, or MRR), on
    the users of `_paired_per_user`; NaN when there are none."""
    cf_a, llm_a = _paired_per_user(cf_csv, llm_csv, metric)
    if not len(cf_a):
        return float("nan")
    wins = (cf_a > llm_a).astype(float)
    ties = (cf_a == llm_a).astype(float)
    return float((wins + 0.5 * ties).mean())


def _winrate_pairwise_split(cf_csv: Path, llm_csv: Path, metric: str
                            ) -> tuple[float, float, float]:
    """Return (llm_win_frac, tie_frac, cf_win_frac) — three non-negative
    fractions summing to 1.0, on the users of `_paired_per_user`.
    Returns (nan, nan, nan) when there are none.

    Used by the stacked-bar plots to expose ties as a separate band
    instead of the half-credit collapse `_winrate_pairwise` applies."""
    cf_a, llm_a = _paired_per_user(cf_csv, llm_csv, metric)
    if not len(cf_a):
        return (float("nan"), float("nan"), float("nan"))
    n = float(cf_a.size)
    cf_wins = float((cf_a > llm_a).sum()) / n
    llm_wins = float((llm_a > cf_a).sum()) / n
    ties = float((cf_a == llm_a).sum()) / n
    return (llm_wins, ties, cf_wins)


def _gap_series(cf_csv: Path, llm_csv: Path, metric: str) -> np.ndarray:
    """Per-user `CF_metric - LLM_metric` array on the users of
    `_paired_per_user`."""
    cf_a, llm_a = _paired_per_user(cf_csv, llm_csv, metric)
    return cf_a - llm_a


def _draw_winrate_panel(ax, datasets: list[tuple[str, str]], metric: str,
                        split: str, x_axis_mode: str, cache: dict,
                        ) -> tuple[bool, str | None, str | None, set[str]]:
    """Draw one CF-vs-LLM pairwise win-rate panel onto *ax*.

    Multi-dataset mode: one thin faded line per dataset + one bold
    aggregated line per family. Single-dataset mode (`len(datasets)==1`):
    one bold dataset-colored line, no aggregation. Reference line at
    y=0.5 (majority of users prefer CF) in both modes.

    Sets the panel's x-axis, y-label, and y-limits but NOT the title,
    legend, or figure save — those differ between the standalone plot
    (`plot_winrate_pairwise`) and the side-by-side metric grid
    (`plot_winrate_pairwise_grid`). Returns
    `(is_single, single_label, single_color, families_present)` so the
    caller can build the title and legend; `families_present` is the set of
    families (⊆ {"amazon", "goodreads"}) that actually drew a curve."""
    is_single = len(datasets) == 1
    families = {
        "amazon": [d for d in datasets if d[0].startswith("amazon_")],
        "goodreads": [d for d in datasets if d[0].startswith("goodreads_")],
    }
    all_xs: list[float] = []
    family_curves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        "amazon": [], "goodreads": []
    }
    single_label: str | None = None
    single_color: str | None = None

    # Pre-warm the per-user AUC cache in parallel before the serial loop.
    prewarm_csvs: list[Path] = []
    for _family, ds_list in families.items():
        for dataset_dir, _label in ds_list:
            cache_key = (dataset_dir, x_axis_mode)
            paths = cache.get(cache_key)
            if paths is None:
                paths = _best_cf_paths_per_n(dataset_dir, metric, split,
                                             axis=x_axis_mode)
                cache[cache_key] = paths
            if not paths:
                continue
            llm = _baseline_predictions_csv(
                dataset_dir, split, model_match="model_name",
                model_value=_llm_model_value(split), metric=metric)
            if llm is None:
                continue
            prewarm_csvs.extend(paths.values())
            prewarm_csvs.append(llm)
    _prewarm_per_user_metric(prewarm_csvs, metric)

    for family, ds_list in families.items():
        for dataset_dir, label in ds_list:
            cache_key = (dataset_dir, x_axis_mode)
            paths = cache.get(cache_key)
            if not paths:
                print(f"  [winrate] skipping {dataset_dir}: "
                      f"no CF runs on axis={x_axis_mode}")
                continue
            llm_csv = _baseline_predictions_csv(
                dataset_dir, split, model_match="model_name",
                model_value=_llm_model_value(split), metric=metric)
            if llm_csv is None:
                print(f"  [winrate] skipping {dataset_dir}: no LLM run on {split}")
                continue
            ns = sorted(paths.keys())
            wr = [_winrate_pairwise(paths[n], llm_csv, metric) for n in ns]
            xs = np.array(ns, dtype=float)
            ys = np.array(wr, dtype=float)
            mask = ~np.isnan(ys)
            xs, ys = xs[mask], ys[mask]
            if len(xs) < 2:
                continue
            color = DATASET_COLORS.get(dataset_dir, "#888888")
            if is_single:
                ax.plot(xs, ys, "-", color=color, linewidth=2.6,
                        alpha=0.95, zorder=5)
                ax.scatter(xs, ys, s=70, color=color, edgecolor="white",
                           linewidth=1.2, zorder=6)
                single_label = _prefixed_label(dataset_dir, label)
                single_color = color
                # In single-dataset mode the line *is* the focus, so the
                # crossing star is prominent (matches the family-avg style).
                inter = _interpolate_intersection(
                    xs.tolist(), ys.tolist(), 0.5)
                if inter is not None:
                    xstar, _kind = inter
                    ax.scatter([xstar], [0.5], marker="*", s=420,
                               color=color, edgecolor="white",
                               linewidth=1.6, zorder=7)
            else:
                ax.plot(xs, ys, "-", color=color, linewidth=1.4,
                        alpha=0.40, zorder=2)
                ax.scatter(xs, ys, s=22, color=color, alpha=0.55,
                           edgecolor="white", linewidth=0.5, zorder=2)
                # Per-dataset stars are small and semi-transparent — they
                # don't compete with the bold family-avg stars added below.
                inter = _interpolate_intersection(
                    xs.tolist(), ys.tolist(), 0.5)
                if inter is not None:
                    xstar, _kind = inter
                    ax.scatter([xstar], [0.5], marker="*", s=110,
                               color=color, alpha=0.45,
                               edgecolor="white", linewidth=0.6, zorder=3)
            family_curves[family].append((xs, ys))
            all_xs.extend(xs.tolist())

        if not is_single and family_curves[family]:
            agg_xs, agg_ys = _aggregate_curve(family_curves[family])
            if len(agg_xs) >= 2:
                fcolor = FAMILY_COLORS[family]
                ax.plot(agg_xs, agg_ys, "-", color=fcolor, linewidth=3.6,
                        alpha=0.95, zorder=5)
                all_xs.extend(agg_xs.tolist())
                inter = _interpolate_intersection(
                    agg_xs.tolist(), agg_ys.tolist(), 0.5)
                if inter is not None:
                    xstar, kind = inter
                    if kind == "extrapolated":
                        x_last = float(agg_xs[-1])
                        y_last = float(agg_ys[-1])
                        ax.plot([x_last, xstar], [y_last, 0.5], "--",
                                color=fcolor, linewidth=3.6, alpha=0.85,
                                zorder=5)
                        all_xs.append(xstar)
                    ax.scatter([xstar], [0.5], marker="*", s=420,
                               color=fcolor, edgecolor="white",
                               linewidth=1.6, zorder=7)

    ax.axhline(0.5, color="dimgrey", linestyle=":", linewidth=2.4,
               alpha=0.9, zorder=1)
    ax.set_xscale("log")
    all_xs_filt = _apply_axis_bounds(all_xs)
    if all_xs_filt:
        lo, hi = min(all_xs_filt), max(all_xs_filt)
        ax.set_xlim(lo * 0.7, hi * 1.5)
    else:
        ax.text(0.5, 0.5, f"(no Interactions runs on axis={x_axis_mode})",
                transform=ax.transAxes, ha="center", va="center",
                color="grey", fontsize=12)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: _format_n(int(x)) if x >= 1 else ""))
    ax.set_xlabel(_x_axis_label(x_axis_mode))
    _style_xonly_grid(ax)
    if x_axis_mode == "interactions":
        _embolden_1m_tick(ax)
    # The metric appears in the title of each panel.
    ax.set_ylabel("Win-rate (Interactions vs. Text)")
    ax.set_ylim(0.0, 1.0)

    families_present = {f for f in ("amazon", "goodreads")
                        if family_curves[f]}
    return is_single, single_label, single_color, families_present


def _winrate_legend_handles(is_single: bool, single_label: str | None,
                            single_color: str | None,
                            families_present: set[str], *,
                            short: bool = False) -> list:
    """Legend handles shared by the standalone win-rate plot and the metric
    grid. Single-dataset → one colored line handle. Multi-dataset → one
    bold "(mean)" handle per present family + a grey "per-dataset" handle.
    A grey "Crossover (50%)" star handle is always appended.

    ``short=True`` trims the family-mean and crossover labels ("Amazon"
    instead of "Amazon (mean)", "Crossover" instead of "Crossover (50%)")
    so a default-font 2x2 legend fits inside a single grid panel — at
    default font the full labels are wider than one ~3.6in column."""
    mean_suffix = "" if short else " (mean)"
    crossover = "Crossover" if short else "Crossover (50%)"
    handles: list = []
    if is_single and single_color is not None:
        handles.append(Line2D([0], [0], color=single_color, marker="o",
                              linestyle="-", linewidth=2.6, markersize=7,
                              label=single_label or "Win-rate vs Text"))
    else:
        for family in ("amazon", "goodreads"):
            if family in families_present:
                handles.append(Line2D([0], [0], color=FAMILY_COLORS[family],
                                      linewidth=3.0,
                                      label=f"{family.capitalize()}{mean_suffix}"))
        handles.append(Line2D([0], [0], color="grey", linewidth=1.2,
                              alpha=0.55, label="per-dataset"))
    handles.append(Line2D([0], [0], color="grey", marker="*", linestyle="",
                          markersize=15, markeredgecolor="white",
                          markeredgewidth=0.8,
                          label=crossover))
    return handles


def plot_winrate_pairwise(datasets: list[tuple[str, str]], metric: str,
                          split: str, x_axis_mode: str, out_base: Path,
                          cache: dict | None = None, *,
                          no_legend: bool = False) -> None:
    """Per-user CF-vs-LLM win-rate vs n_train_users (or n_train_interactions).
    Multi-dataset mode: one thin faded line per dataset + one bold
    aggregated line per family. Single-dataset mode (`len(datasets)==1`):
    one bold dataset-colored line, no aggregation. Reference line at
    y=0.5 (majority of users prefer CF) in both modes. Figure width is half
    the hero's (17.0 / 2 = 8.5) so two panels side-by-side match the hero
    span when placed side by side.

    `no_legend=True` skips the legend for use with a shared legend. The
    caller is responsible for stamping `_no-legend` into the output
    filename so the legend-less variant doesn't clobber the default."""
    if cache is None:
        cache = {}
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    is_single, single_label, single_color, families_present = (
        _draw_winrate_panel(ax, datasets, metric, split, x_axis_mode, cache))

    title = f"{split.capitalize()} {metric_display_label(metric)}"
    if is_single and single_label:
        title = f"{single_label} — {title}"
    ax.set_title(title)

    if no_legend:
        _save(fig, out_base)
        plt.close(fig)
        return

    handles = _winrate_legend_handles(is_single, single_label, single_color,
                                      families_present)
    legend = ax.legend(handles=handles, loc="upper left", framealpha=0.92)
    _save(fig, out_base, extra_artists=(legend,))
    plt.close(fig)


def plot_winrate_pairwise_grid(datasets: list[tuple[str, str]],
                               metrics: list[str], split: str,
                               x_axis_mode: str, out_base: Path,
                               cache: dict | None = None) -> None:
    """Side-by-side win-rate grid: one column per metric in *metrics*, each
    column identical to a standalone `plot_winrate_pairwise` panel for that
    metric. Total width matches the hero figure (17.0 x
    `_PAGE_WIDTH_CANVAS_SCALE`) so the grid drops in directly under it.
    A single shared legend is rendered BELOW the panel
    row (outside every axes) so it can't overlap the curves in the narrower
    panels — mirroring the hero figure's bottom-centered `fig.legend`.

    The same `cache` is reused across all panels: CF config selection
    (`_best_cf_paths_per_n`) keys on `_SELECTION_METRIC` and axis, not the
    plotted metric, so the `(dataset, axis)`-keyed CF-path cache is shared;
    per-metric win-rate values are memoized separately by
    `_per_user_metric`'s sidecar JSON."""
    if cache is None:
        cache = {}
    fig_h = 4.0 * _PAGE_WIDTH_CANVAS_SCALE
    fig, axes = plt.subplots(1, len(metrics),
                             figsize=(17.0 * _PAGE_WIDTH_CANVAS_SCALE, fig_h),
                             sharey=True)
    axes = np.atleast_1d(axes)
    legend_info: tuple[bool, str | None, str | None, set[str]] | None = None
    for ax_i, m in zip(axes, metrics):
        info = _draw_winrate_panel(ax_i, datasets, m, split, x_axis_mode,
                                   cache)
        ax_i.set_title(metric_display_label(m))
        # Keep the legend info from the first panel that drew real curves
        # (single colored line, or ≥1 family). Panels are over the same
        # datasets/axis, so the families present are identical across
        # metrics; the first non-empty one is representative.
        if legend_info is None and (info[2] is not None or info[3]):
            legend_info = info
    # A tick and minor gridlines at every decade. On panels this narrow
    # (~3.25in) LogLocator's automatic tick count would label every other
    # decade and drop the minor ticks; 9 is that count's upper bound.
    for ax_i in axes:
        ax_i.xaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax_i.xaxis.set_minor_locator(
            LogLocator(base=10, subs="auto", numticks=9))
    # sharey keeps every panel on the same y-axis; only the leftmost shows
    # the (split-prefixed) label, the rest are cleared.
    for ax_i in axes[1:]:
        ax_i.set_ylabel("")
    # Two lines: the single-line form is too tall for the panel height.
    axes[0].set_ylabel(
        f"{split.capitalize()} win-rate\n(Interactions vs. Text)")
    # The x-axis label is long; left on every narrow panel the four copies
    # overlap into an unreadable smear. Drop the per-panel labels and render
    # it once, centered under the whole row. A generous bottom margin keeps
    # the centered label clear of the tick labels (a fig-frac `fig.text` is
    # used rather than `fig.supxlabel`, whose auto-placement lands on the
    # tick row), with the shared legend below it.
    for ax_i in axes:
        ax_i.set_xlabel("")
    # No bottom legend band (it lives inside the first panel now), so the
    # bottom margin only needs room for the tick labels + centered x-label.
    # The margins that hold text (0.72in bottom, 0.40in top for the titles)
    # are fixed in inches, so the text gaps don't change with fig_h.
    fig.subplots_adjust(left=0.07, right=0.995, top=1.0 - 0.40 / fig_h,
                        bottom=0.72 / fig_h, wspace=0.12)
    # Render the shared x-axis label once, centered, at the default
    # axis-label size (talk context) so it matches the y-label and titles.
    fig.text(0.5, 0.18 / fig_h, _x_axis_label(x_axis_mode), ha="center",
             va="center", fontsize=plt.rcParams["axes.labelsize"])
    # Re-apply the 1M-tick emphasis *after* subplots_adjust: resizing the
    # axes above relayouts the LogLocator ticks and would otherwise leave
    # the bold (set inside _draw_winrate_panel) stranded on the wrong value
    # (see _embolden_1m_tick). No further axes resize happens before save.
    if x_axis_mode == "interactions":
        for ax_i in axes:
            _embolden_1m_tick(ax_i)

    if legend_info is not None:
        handles = _winrate_legend_handles(*legend_info, short=True)
        # 2x2 legend (default font, no frame) centered along the top of the
        # first panel: win-rate curves start low at small N, leaving the top
        # strip free, so no separate legend band below the row is needed.
        # Frameless avoids a box edge poking past the panel; trimmed labels
        # (short=True) + tight spacing keep the 2x2 inside the single
        # ~3.25in panel without spilling into panel 2. At 16pt (default
        # 16.5) it keeps the same ~0.07in clearance from both spines.
        axes[0].legend(handles=handles, loc="upper center", ncol=2,
                       frameon=False, fontsize=16, columnspacing=0.4,
                       handlelength=0.9, handletextpad=0.3, borderpad=0.4,
                       labelspacing=0.4)
    _save(fig, out_base)
    plt.close(fig)


def plot_gap_pdf(datasets: list[tuple[str, str]], metric: str, split: str,
                 n_list: list[int], out_base: Path,
                 x_axis_mode: str = "users",
                 cache: dict | None = None) -> None:
    """Kernel-density PDF of `(CF_user_AUC − LLM_user_AUC)` at each chosen
    `n` (training users or interactions, depending on `x_axis_mode`).
    Side-by-side family panels. Per-dataset users are pooled into one bag
    per family per n; curves colored sequentially (light→dark) by n.
    For each (dataset, n_target), the largest available `actual_n` ≤
    `n_target` is used."""
    from scipy.stats import gaussian_kde
    if cache is None:
        cache = {}
    families = {
        "amazon": [d for d in datasets if d[0].startswith("amazon_")],
        "goodreads": [d for d in datasets if d[0].startswith("goodreads_")],
    }
    family_keys = [k for k in ("amazon", "goodreads") if families[k]]
    if not family_keys:
        return
    fig, axes = plt.subplots(1, len(family_keys),
                             figsize=(5.5 * len(family_keys), 4.5),
                             sharey=True)
    if len(family_keys) == 1:
        axes = [axes]
    cmap = plt.get_cmap("viridis")
    n_values = sorted(n_list)
    color_for = {n: cmap(0.15 + 0.7 * i / max(1, len(n_values) - 1))
                 for i, n in enumerate(n_values)}

    # Pre-warm per-user AUC cache in parallel before the serial loop.
    prewarm_csvs: list[Path] = []
    for ds_list in families.values():
        for dataset_dir, _label in ds_list:
            cache_key = (dataset_dir, x_axis_mode)
            paths = cache.get(cache_key)
            if paths is None:
                paths = _best_cf_paths_per_n(dataset_dir, metric, split,
                                             axis=x_axis_mode)
                cache[cache_key] = paths
            if not paths:
                continue
            llm = _baseline_predictions_csv(
                dataset_dir, split, model_match="model_name",
                model_value=_llm_model_value(split), metric=metric)
            if llm is None:
                continue
            prewarm_csvs.extend(paths.values())
            prewarm_csvs.append(llm)
    _prewarm_per_user_metric(prewarm_csvs, metric)

    for ax, family in zip(axes, family_keys):
        ds_list = families[family]
        for n_target in n_values:
            gaps_all: list[float] = []
            for dataset_dir, _label in ds_list:
                cache_key = (dataset_dir, x_axis_mode)
                paths = cache.get(cache_key)
                if paths is None:
                    paths = _best_cf_paths_per_n(dataset_dir, metric, split,
                                                 axis=x_axis_mode)
                    cache[cache_key] = paths
                if not paths:
                    continue
                if n_target in paths:
                    n_use = n_target
                else:
                    candidates = [n for n in paths if n <= n_target]
                    if not candidates:
                        continue
                    n_use = max(candidates)
                llm_csv = _baseline_predictions_csv(
                    dataset_dir, split, model_match="model_name",
                    model_value=_llm_model_value(split), metric=metric)
                if llm_csv is None:
                    continue
                gaps_all.extend(
                    _gap_series(paths[n_use], llm_csv, metric).tolist())
            if not gaps_all:
                continue
            arr = np.asarray(gaps_all, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size < 2 or np.allclose(arr.std(), 0.0):
                continue
            try:
                kde = gaussian_kde(arr)
            except (np.linalg.LinAlgError, ValueError):
                continue
            xs = np.linspace(-1.0, 1.0, 512)
            ax.plot(xs, kde(xs), "-", color=color_for[n_target],
                    linewidth=2.2, alpha=0.95,
                    label=f"n = {_format_n(n_target)}")
        ax.axvline(0.0, color="grey", linestyle=":", linewidth=1.4,
                   alpha=0.75, zorder=1)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel(
            f"Per-user (Interactions {metric_display_label(metric)} − "
            f"Text {metric_display_label(metric)})")
        if len(ds_list) == 1:
            ax.set_title(_prefixed_label(ds_list[0][0], ds_list[0][1]))
        else:
            ax.set_title(family.capitalize())
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
        else:
            ax.text(0.5, 0.5, f"(no Interactions runs on axis={x_axis_mode})",
                    transform=ax.transAxes, ha="center", va="center",
                    color="grey", fontsize=12)
    axes[0].set_ylabel("Probability density")
    fig.tight_layout()
    _save(fig, out_base)
    plt.close(fig)


def run_winrate(split: str, metric: str,
                datasets: list[tuple[str, str]],
                x_axis_modes: list[str], *,
                no_legend: bool = False) -> None:
    """Render pairwise per-user CF-vs-LLM win-rate plots for this split.

    When `datasets` has exactly one entry, render the single-dataset
    variant under `imgs/<dataset>/<split>/cf_winrate_pairwise_x-<mode>.
    {png,pdf}`. Otherwise, render family + cross-family aggregates
    under `imgs/<family>_all/<split>/...`.

    `no_legend=True` suppresses the in-plot legend and appends a
    `_no-legend` suffix to every output filename so the legend-less
    variant coexists with the default on disk."""
    cache: dict = {}
    print(f"\n=== win-rate  split={split}  metric={metric} "
          f"no_legend={no_legend} ===")
    suffix = "_no-legend" if no_legend else ""

    if len(datasets) == 1:
        dataset_dir, _label = datasets[0]
        for mode in x_axis_modes:
            base = IMGS_DIR / dataset_dir / split
            plot_winrate_pairwise(
                datasets, metric, split, mode,
                base / (f"cf_winrate_pairwise_x-{mode}_"
                        f"{_filename_metric_slug(metric)}{suffix}"),
                cache, no_legend=no_legend)
        return

    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]

    # Combined cross-family group first.
    pairwise_groups: list[tuple[str, list[tuple[str, str]]]] = []
    if amazon and goodreads:
        pairwise_groups.append(("amazon_and_goodreads_all", datasets))
    if len(amazon) >= 2:
        pairwise_groups.append(("amazon_all", amazon))
    if len(goodreads) >= 2:
        pairwise_groups.append(("goodreads_all", goodreads))

    for family_dir, ds_subset in pairwise_groups:
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / (f"cf_winrate_pairwise_x-{mode}_"
                      f"{_filename_metric_slug(metric)}{suffix}"))
            plot_winrate_pairwise(ds_subset, metric, split, mode, out,
                                  cache, no_legend=no_legend)


# Fixed metric order for the side-by-side win-rate grid (--win-rate-grid).
# Display labels: MRR / ROC AUC / Recall@10 / NDCG@10.
_WINRATE_GRID_METRICS = [
    "user_wise_mrr",
    "user_wise_auc",
    "user_wise_recall_at_10",
    "user_wise_ndcg_at_10",
]


def run_winrate_grid(split: str, datasets: list[tuple[str, str]],
                     x_axis_modes: list[str]) -> None:
    """Render the 1×4 win-rate metric grid (MRR, ROC AUC, Recall@10,
    NDCG@10) for this split. Mirrors `run_winrate`'s dataset grouping —
    single-dataset → `imgs/<dataset>/<split>/`, otherwise `amazon_all` /
    `goodreads_all` / `amazon_and_goodreads_all` under the same per-family
    (≥2) and both-families gates.

    Output basename: `cf_winrate_grid_x-<mode>` (no per-metric slug — the
    grid spans the fixed `_WINRATE_GRID_METRICS` set), with a `_sel-<slug>`
    suffix for non-AUC selection to keep the metric variants separate."""
    cache: dict = {}
    print(f"\n=== win-rate-grid  split={split} ===")
    sel = ("" if _SELECTION_METRIC == "user_wise_auc"
           else f"_sel-{metric_filename_slug(_SELECTION_METRIC)}")

    if len(datasets) == 1:
        dataset_dir, _label = datasets[0]
        for mode in x_axis_modes:
            out = (IMGS_DIR / dataset_dir / split
                   / f"cf_winrate_grid_x-{mode}{sel}")
            plot_winrate_pairwise_grid(datasets, _WINRATE_GRID_METRICS, split,
                                       mode, out, cache)
        return

    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]

    # Combined cross-family group first.
    grid_groups: list[tuple[str, list[tuple[str, str]]]] = []
    if amazon and goodreads:
        grid_groups.append(("amazon_and_goodreads_all", datasets))
    if len(amazon) >= 2:
        grid_groups.append(("amazon_all", amazon))
    if len(goodreads) >= 2:
        grid_groups.append(("goodreads_all", goodreads))

    for family_dir, ds_subset in grid_groups:
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / f"cf_winrate_grid_x-{mode}{sel}")
            plot_winrate_pairwise_grid(ds_subset, _WINRATE_GRID_METRICS,
                                       split, mode, out, cache)


# ---------------------------------------------------------------------------
# Multi-model win-rate grid: several zero-shot LLMs on ONE dataset
# Each entry pairs an
# LLM test run with a CF sweep: `(cf_tree, llm_tree, llm_model, label)`,
# where the trees are results dirs (absolute paths or names under
# RESULTS_ROOT). The CF sweep of `cf_tree` is val-selected per actual_n
# exactly as in `_best_cf_paths_per_n`; win-rates are per-user on the
# intersection of user IDs (the small-model branches carry no CF sweep of
# their own and reuse the sol tree's, whose test users are the same split).
# One thick line + crossover star per LLM, no aggregate — the figure is a
# per-model reproducibility check of Fig. 4, not a domain average.
# ---------------------------------------------------------------------------

MULTI_MODEL_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
                      "#8c564b", "#17becf", "#7f7f7f"]


def _multi_model_baseline_csv(tree: str, split: str, spec: str,
                              metric: str) -> Path | None:
    """Predictions CSV of the baseline an entry is compared against.
    `spec` is either an LLM `model_name` (latest run of that model on the
    split, as in the paper's win-rate plots) or `run:<dir>` naming one run
    directory (absolute, or relative to `<tree>/<split>/`) — used for
    val-selected models such as the categorical MLP, whose run must come
    from validation selection (e.g. the `all-selected-models*` symlink
    dirs written by summarize_best_results.py), never from a max over
    test runs; a folder with several runs is refused (SeveralRuns)."""
    if spec.startswith("run:"):
        run = Path(spec[len("run:"):])
        if not run.is_absolute():
            run = RESULTS_ROOT / tree / split / run
        return run_predictions_csv(run)
    return _baseline_predictions_csv(tree, split, model_match="model_name",
                                     model_value=spec, metric=metric)


MULTI_MODEL_BASELINE_LABEL = "Text"   # y-label: "Interactions vs. <label>"
# Curves that never reach 50% are extended by the log-linear extrapolation of
# their last segment (dashed) up to the crossover star, but only when that
# crossover lies at or below this training size (hard limit:
# 10M interactions); beyond it the projection is printed, not
# drawn (CLI --multi-model-extrap-max-x).
MULTI_MODEL_EXTRAP_MAX_X = 1e7


def _multi_model_curves(entries, metric, split, x_axis_mode, cache):
    """Compute one win-rate series per LLM from predictions."""
    prewarm: list[Path] = []
    resolved: list[tuple] = []
    for i, (cf_tree, llm_tree, llm_model, label) in enumerate(entries):
        key = (cf_tree, x_axis_mode)
        paths = cache.get(key)
        if paths is None:
            paths = _best_cf_paths_per_n(cf_tree, metric, split,
                                         axis=x_axis_mode)
            cache[key] = paths
        llm_csv = _multi_model_baseline_csv(llm_tree, split, llm_model, metric)
        if not paths:
            print(f"  [winrate-mm] skipping {label}: no CF runs in "
                  f"{cf_tree} on axis={x_axis_mode}")
            continue
        if llm_csv is None:
            print(f"  [winrate-mm] skipping {label}: no {llm_model} run "
                  f"on {split} in {llm_tree}")
            continue
        prewarm.extend(paths.values())
        prewarm.append(llm_csv)
        resolved.append((paths, llm_csv, label,
                         MULTI_MODEL_COLORS[i % len(MULTI_MODEL_COLORS)]))
    _prewarm_per_user_metric(prewarm, metric)

    for paths, llm_csv, label, color in resolved:
        ns = sorted(paths.keys())
        ys = np.array([_winrate_pairwise(paths[n], llm_csv, metric)
                       for n in ns], dtype=float)
        yield label, color, np.array(ns, dtype=float), ys


def _draw_winrate_panel_multi_model(ax, curves, metric, x_axis_mode):
    """Draw a panel from either computed or archived win-rate series."""
    drawn = []
    all_xs = []
    for label, color, xs, ys in curves:
        mask = ~np.isnan(ys)
        xs, ys = xs[mask], ys[mask]
        if len(xs) < 2:
            continue
        ax.plot(xs, ys, "-", color=color, linewidth=2.6, alpha=0.95,
                zorder=5)
        ax.scatter(xs, ys, s=60, color=color, edgecolor="white",
                   linewidth=1.2, zorder=6)
        inter = _interpolate_intersection(xs.tolist(), ys.tolist(), 0.5)
        # Extrapolated crossovers beyond MULTI_MODEL_EXTRAP_MAX_X are reported
        # in the console only: the log-linear projection of a flattening
        # last segment is not credible there, and plotting the star would
        # stretch the panel's x-axis by orders of magnitude (categorical-MLP
        # AUC panel: 256M for sol, 8.6B for gpt-5). A last segment that is
        # flat or decreasing has no projection at all
        # (`_interpolate_intersection` returns None) and is reported as such.
        if (inter is not None and inter[1] == "extrapolated"
                and inter[0] > MULTI_MODEL_EXTRAP_MAX_X):
            inter_note = (f"  crossover beyond {_format_n(int(MULTI_MODEL_EXTRAP_MAX_X))}: "
                          f"{_format_n(int(inter[0]))} (extrapolated, not drawn)")
            inter = None
        elif inter is None and len(ys) >= 2 and ys[-1] <= ys[-2]:
            inter_note = " (last segment flat/decreasing: no projection)"
        else:
            inter_note = ""
        if inter is not None:
            xstar, kind = inter
            if kind == "extrapolated":
                ax.plot([float(xs[-1]), xstar], [float(ys[-1]), 0.5], "--",
                        color=color, linewidth=2.0, alpha=0.7, zorder=4)
                all_xs.append(xstar)
            ax.scatter([xstar], [0.5], marker="*", s=380, color=color,
                       edgecolor="white", linewidth=1.4, zorder=7)
        print(f"  [winrate-mm] {label:16s} {metric}: "
              + " ".join(f"{_format_n(int(x))}={y:.3f}" for x, y in zip(xs, ys))
              + (f"  crossover={_format_n(int(inter[0]))} ({inter[1]})"
                 if inter is not None else "  crossover=none" + inter_note))
        drawn.append((label, color))
        all_xs.extend(xs.tolist())

    ax.axhline(0.5, color="dimgrey", linestyle=":", linewidth=2.4,
               alpha=0.9, zorder=1)
    ax.set_xscale("log")
    xs_filt = _apply_axis_bounds(all_xs)
    if xs_filt:
        ax.set_xlim(min(xs_filt) * 0.7, max(xs_filt) * 1.5)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: _format_n(int(x)) if x >= 1 else ""))
    ax.set_xlabel(_x_axis_label(x_axis_mode))
    _style_xonly_grid(ax)
    if x_axis_mode == "interactions":
        _embolden_1m_tick(ax)
    ax.set_ylabel(f"Win-rate (Interactions vs. {MULTI_MODEL_BASELINE_LABEL})")
    ax.set_ylim(0.0, 1.0)
    return drawn


def plot_winrate_pairwise_grid_multi_model(
        entries: list[tuple[str, str, str, str]], metrics: list[str],
        split: str, x_axis_mode: str, out_base: Path,
        cache: dict | None = None, *, archived_curves=None) -> None:
    """Multi-model counterpart of `plot_winrate_pairwise_grid`: same 1xN
    metric grid and geometry, one curve per LLM entry, legend of models in
    the first panel."""
    if cache is None:
        cache = {}
    fig, axes = plt.subplots(1, len(metrics), figsize=(17.0, 4.0),
                             sharey=True)
    axes = np.atleast_1d(axes)
    drawn: list[tuple[str, str]] = []
    for ax_i, m in zip(axes, metrics):
        curves = (archived_curves[m] if archived_curves is not None
                  else _multi_model_curves(entries, m, split, x_axis_mode, cache))
        got = _draw_winrate_panel_multi_model(ax_i, curves, m, x_axis_mode)
        ax_i.set_title(metric_display_label(m))
        if len(got) > len(drawn):
            drawn = got
    for ax_i in axes[1:]:
        ax_i.set_ylabel("")
    axes[0].set_ylabel(
        f"{split.capitalize()} win-rate\n(Interactions vs. {MULTI_MODEL_BASELINE_LABEL})")
    for ax_i in axes:
        ax_i.set_xlabel("")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.18,
                        wspace=0.12)
    fig.text(0.5, 0.045, _x_axis_label(x_axis_mode), ha="center",
             va="center", fontsize=plt.rcParams["axes.labelsize"])
    if x_axis_mode == "interactions":
        for ax_i in axes:
            _embolden_1m_tick(ax_i)
    handles = [Line2D([0], [0], color=c, marker="o", linestyle="-",
                      linewidth=2.6, markersize=6, label=lbl)
               for lbl, c in drawn]
    handles.append(Line2D([0], [0], color="grey", marker="*", linestyle="",
                          markersize=15, markeredgecolor="white",
                          markeredgewidth=0.8, label="Crossover"))
    axes[0].legend(handles=handles, loc="upper left", ncol=2, frameon=False,
                   fontsize=11, columnspacing=0.7, handlelength=1.2,
                   handletextpad=0.4, borderpad=0.3, labelspacing=0.3)
    _save(fig, out_base)
    plt.close(fig)


def run_winrate_grid_multi_model(split: str,
                                 entries: list[tuple[str, str, str, str]],
                                 x_axis_modes: list[str],
                                 out_dir: Path | None = None) -> None:
    """Render the multi-model 1x4 win-rate grid for one split. Output:
    `<out_dir or imgs/multi-model/<split>>/cf_winrate_grid_multi-model_x-<mode>[_sel-<slug>]`."""
    cache: dict = {}
    print(f"\n=== win-rate-grid (multi-model)  split={split}  "
          f"models={[e[3] for e in entries]} ===")
    sel = ("" if _SELECTION_METRIC == "user_wise_auc"
           else f"_sel-{metric_filename_slug(_SELECTION_METRIC)}")
    base = out_dir if out_dir is not None else IMGS_DIR / "multi-model" / split
    vs = ("" if MULTI_MODEL_BASELINE_LABEL == "Text"
          else "_vs-" + re.sub(r"[^a-z0-9]+", "-", MULTI_MODEL_BASELINE_LABEL.lower()).strip("-"))
    for mode in x_axis_modes:
        plot_winrate_pairwise_grid_multi_model(
            entries, _WINRATE_GRID_METRICS, split, mode,
            base / f"cf_winrate_grid_multi-model{vs}_x-{mode}{sel}", cache)


def run_gap_pdf(split: str, metric: str,
                datasets: list[tuple[str, str]],
                x_axis_modes: list[str],
                n_users_list: list[int],
                n_interactions_list: list[int]) -> None:
    """Render the per-user gap PDF. One figure per x-axis mode. With one
    dataset, output goes to `imgs/<dataset>/<split>/cf_gap_pdf_x-<mode>.
    {png,pdf}` (single panel). Otherwise renders both family panels under
    the cross-family dir. The n_target list depends on axis (users vs
    interactions)."""
    cache: dict = {}
    for mode in x_axis_modes:
        n_list = (n_users_list if mode == "users" else n_interactions_list)
        units = "n_train_users" if mode == "users" else "n_train_interactions"
        print(f"\n=== gap-pdf  split={split}  metric={metric}  "
              f"x={mode}  {units}={n_list} ===")

        if len(datasets) == 1:
            dataset_dir, _label = datasets[0]
            out = IMGS_DIR / dataset_dir / split / f"cf_gap_pdf_x-{mode}_{_filename_metric_slug(metric)}"
            plot_gap_pdf(datasets, metric, split, n_list, out,
                         x_axis_mode=mode, cache=cache)
            continue

        amazon = [d for d in datasets if d[0].startswith("amazon_")]
        goodreads = [d for d in datasets if d[0].startswith("goodreads_")]
        if amazon and goodreads:
            out = (IMGS_DIR / "amazon_and_goodreads_all" / split
                   / f"cf_gap_pdf_x-{mode}_{_filename_metric_slug(metric)}")
            plot_gap_pdf(datasets, metric, split, n_list, out,
                         x_axis_mode=mode, cache=cache)


# ---------------------------------------------------------------------------
# Stacked-composition plots: 100% stacked area, 100% stacked bars, and a
# dataset × n heatmap. All three are driven by the same per-(dataset, n) CF
# win-rate vs LLM that `plot_winrate_pairwise` already computes — we just
# render it differently.
# ---------------------------------------------------------------------------

# Anchors used by the discrete plots (stacked-bar + heatmap). Picked to
# match the canonical caps used by the CF ablation grids. A run's
# `actual_n` is bound to its closest anchor — but only if it falls
# within `_ANCHOR_TOL_FRAC` of the anchor value (5% by default), so e.g.
# a 295K pool gets binned to 300K, but a 2.5M full-pool does not silently
# merge into 3M.
_USERS_ANCHORS = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000,
                  1_000_000, 3_000_000, 10_000_000]
_INTERACTIONS_ANCHORS = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000,
                         1_000_000, 3_000_000, 10_000_000, 30_000_000]
_ANCHOR_TOL_FRAC = 0.05  # snap only when |n/anchor - 1| ≤ 5%

# User-overridable x-axis bounds (set by --x-axis-min / --x-axis-max).
# When set, restrict the discrete anchor list and clip the continuous-
# plot x-axis range. Default (None) means "show every value present
# in the data".
_X_AXIS_MIN: float | None = None
_X_AXIS_MAX: float | None = None


def _apply_axis_bounds(xs):
    """Return *xs* filtered by the user-set _X_AXIS_MIN / _X_AXIS_MAX."""
    out = list(xs)
    if _X_AXIS_MIN is not None:
        out = [x for x in out if x >= _X_AXIS_MIN]
    if _X_AXIS_MAX is not None:
        out = [x for x in out if x <= _X_AXIS_MAX]
    return out


def _anchors_for(x_axis_mode: str) -> list[int]:
    base = (_USERS_ANCHORS if x_axis_mode == "users"
            else _INTERACTIONS_ANCHORS)
    return _apply_axis_bounds(base)


def _bin_to_anchor(n: int, anchors: list[int]) -> int | None:
    """Snap `n` to the nearest log-spaced anchor; return None if `n`
    differs from that anchor by more than `_ANCHOR_TOL_FRAC` (5%)."""
    if n <= 0 or not anchors:
        return None
    best = min(anchors, key=lambda a: abs(a - n))
    if abs(best - n) / best > _ANCHOR_TOL_FRAC:
        return None
    return int(best)


def _cf_crossover_n(wr: dict[int, float]) -> float:
    """Return the (log-x interpolated) n at which CF win-rate first
    reaches 0.5 — i.e. where the LLM loses majority. `wr` maps
    `actual_n → CF win-rate`. Returns +inf if LLM is still winning at
    the largest observed n (CF never catches up in-range), -inf if CF
    already wins at the smallest observed n, and NaN if there is no
    valid data."""
    items = sorted((n, c) for n, c in wr.items() if not np.isnan(c))
    if not items:
        return float("nan")
    ns = np.array([n for n, _ in items], dtype=float)
    cfs = np.array([c for _, c in items], dtype=float)
    if cfs.max() < 0.5:
        return float("inf")
    if cfs.min() >= 0.5:
        return float("-inf")
    for i in range(1, len(cfs)):
        if cfs[i - 1] < 0.5 <= cfs[i]:
            t = (0.5 - cfs[i - 1]) / (cfs[i] - cfs[i - 1])
            log_lo, log_hi = np.log10(ns[i - 1]), np.log10(ns[i])
            return float(10 ** (log_lo + t * (log_hi - log_lo)))
    return float("inf")


def _per_dataset_winrates(datasets: list[tuple[str, str]], metric: str,
                          split: str, x_axis_mode: str,
                          cache: dict | None = None
                          ) -> dict[str, dict[int, float]]:
    """For each dataset, return {actual_n: CF_winrate_vs_LLM}. Skips
    datasets without a CF run on the requested axis or without an LLM
    run on `split`. Reuses the same `_best_cf_paths_per_n` cache keyed
    by (dataset, axis) as the win-rate / gap-PDF plots.

    Pre-warms `_PER_USER_METRIC_CACHE` in parallel with a process pool
    before the serial win-rate loop — each predictions CSV is read in
    a worker, then the main process reads the cache."""
    if cache is None:
        cache = {}
    paths_per_ds: dict[str, dict[int, Path]] = {}
    llm_per_ds: dict[str, Path] = {}
    for dataset_dir, _label in datasets:
        cache_key = (dataset_dir, x_axis_mode)
        paths = cache.get(cache_key)
        if paths is None:
            paths = _best_cf_paths_per_n(dataset_dir, metric, split,
                                         axis=x_axis_mode)
            cache[cache_key] = paths
        if not paths:
            continue
        llm_csv = _baseline_predictions_csv(
            dataset_dir, split, model_match="model_name",
            model_value=_llm_model_value(split), metric=metric)
        if llm_csv is None:
            continue
        paths_per_ds[dataset_dir] = paths
        llm_per_ds[dataset_dir] = llm_csv

    all_csvs: list[Path] = []
    for ds, paths in paths_per_ds.items():
        all_csvs.extend(paths.values())
        all_csvs.append(llm_per_ds[ds])
    _prewarm_per_user_metric(all_csvs, metric)

    out: dict[str, dict[int, float]] = {}
    for ds, paths in paths_per_ds.items():
        llm_csv = llm_per_ds[ds]
        out[ds] = {n: _winrate_pairwise(paths[n], llm_csv, metric)
                   for n in sorted(paths.keys())}
    return out


def _per_dataset_winrates_split(
        datasets: list[tuple[str, str]], metric: str,
        split: str, x_axis_mode: str,
        cache: dict | None = None
) -> dict[str, dict[int, tuple[float, float, float]]]:
    """Like `_per_dataset_winrates` but returns the (llm, tie, cf)
    decomposition per (dataset, actual_n). Used by the stacked-bar
    renderers so ties can be shown as a separate grey band."""
    if cache is None:
        cache = {}
    paths_per_ds: dict[str, dict[int, Path]] = {}
    llm_per_ds: dict[str, Path] = {}
    for dataset_dir, _label in datasets:
        cache_key = (dataset_dir, x_axis_mode)
        paths = cache.get(cache_key)
        if paths is None:
            paths = _best_cf_paths_per_n(dataset_dir, metric, split,
                                         axis=x_axis_mode)
            cache[cache_key] = paths
        if not paths:
            continue
        llm_csv = _baseline_predictions_csv(
            dataset_dir, split, model_match="model_name",
            model_value=_llm_model_value(split), metric=metric)
        if llm_csv is None:
            continue
        paths_per_ds[dataset_dir] = paths
        llm_per_ds[dataset_dir] = llm_csv

    all_csvs: list[Path] = []
    for ds, paths in paths_per_ds.items():
        all_csvs.extend(paths.values())
        all_csvs.append(llm_per_ds[ds])
    _prewarm_per_user_metric(all_csvs, metric)

    out: dict[str, dict[int, tuple[float, float, float]]] = {}
    for ds, paths in paths_per_ds.items():
        llm_csv = llm_per_ds[ds]
        out[ds] = {n: _winrate_pairwise_split(paths[n], llm_csv, metric)
                   for n in sorted(paths.keys())}
    return out


# Model-identity colors used by every win-rate plot. Distinct from
# `DATASET_COLORS` / `FAMILY_COLORS` (which encode dataset identity).
# Teal for CF, red for LLM — matches the diverging heatmap colormap.
_CF_COLOR = "#1F8B8B"   # teal
_LLM_COLOR = "#D62728"  # red
_TIE_COLOR = "#9E9E9E"  # neutral grey — "no signal" between teal and red
_STACK_COLORS = {
    "cf": _CF_COLOR,
    "llm": _LLM_COLOR,
    "tie": _TIE_COLOR,
}


def _winrate_cmap():
    """Linear red→teal colormap for the CF-win-rate heatmap.
    Direct two-color interpolation in RGB: 0.0 (LLM dominates) → red,
    1.0 (CF dominates) → teal. Midpoint is a muddy maroon-grey; if a
    cleaner mid-tone is needed, route through "#F7F7F7" as a third
    stop. We keep the two-color form per user spec."""
    import matplotlib.colors as mcolors
    return mcolors.LinearSegmentedColormap.from_list(
        "cf_llm_winrate", [_LLM_COLOR, _CF_COLOR], N=256)


def _prefixed_label(dataset_dir: str, label: str) -> str:
    """`"AZ Movies & TV"` / `"GR Mystery"` etc. — short family tag for
    legends and heatmap row labels."""
    if dataset_dir.startswith("amazon_"):
        return f"AZ {label}"
    if dataset_dir.startswith("goodreads_"):
        return f"GR {label}"
    return label


def _draw_stacked_area_panel(ax, xs: np.ndarray, cf_rates: np.ndarray,
                             title: str, x_axis_mode: str) -> None:
    """Render one stacked-area panel. `cf_rates` is the per-x CF win-rate
    in [0, 1]; the lower (teal) area = CF-wins fraction grows from the
    bottom and its top edge reads as CF win-rate; the upper (red) area =
    LLM-wins fraction occupies the remainder. Empty inputs leave a
    placeholder."""
    if len(xs) < 2:
        ax.text(0.5, 0.5, "(insufficient Interactions runs)",
                transform=ax.transAxes, ha="center", va="center",
                color="grey", fontsize=11)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_ylim(0.0, 1.0)
        return
    cf_rates = np.clip(cf_rates, 0.0, 1.0)
    ax.fill_between(xs, 0.0, cf_rates, color=_STACK_COLORS["cf"],
                    alpha=0.82, linewidth=0, zorder=2)
    ax.fill_between(xs, cf_rates, 1.0, color=_STACK_COLORS["llm"],
                    alpha=0.82, linewidth=0, zorder=2)
    ax.plot(xs, cf_rates, color="#1F2D44", linewidth=2.2,
            alpha=0.92, zorder=4)
    ax.axhline(0.5, color="grey", linestyle="--",
               linewidth=1.2, alpha=0.85, zorder=3)
    ax.set_xscale("log")
    xs_filt = _apply_axis_bounds(xs.tolist())
    if xs_filt:
        ax.set_xlim(min(xs_filt), max(xs_filt))
    else:
        ax.set_xlim(xs.min(), xs.max())
    ax.set_ylim(0.0, 1.0)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: _format_n(int(x)) if x >= 1 else ""))
    ax.set_xlabel(_x_axis_label(x_axis_mode))
    ax.set_title(title)


def plot_stacked_area(datasets: list[tuple[str, str]], metric: str,
                      split: str, x_axis_mode: str, out_base: Path,
                      cache: dict | None = None) -> None:
    """100% stacked area: CF-wins fraction fills from the bottom (teal),
    LLM-wins fraction fills the top (red). The boundary line is at
    y = CF win-rate. Single-dataset → 1 panel with that dataset's literal
    per-n win-rates. Multi-dataset → side-by-side family panels using the
    family-aggregated win-rate (log-x interpolation across the family's
    overlapping x-range; same aggregator as the pairwise plot)."""
    if cache is None:
        cache = {}
    per_ds = _per_dataset_winrates(datasets, metric, split, x_axis_mode, cache)
    is_single = len(datasets) == 1

    if is_single:
        dataset_dir, label = datasets[0]
        wr = per_ds.get(dataset_dir, {})
        ns = sorted(wr.keys())
        xs = np.array(ns, dtype=float)
        ys = np.array([wr[n] for n in ns], dtype=float)
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        _draw_stacked_area_panel(ax, xs, ys,
                                 _prefixed_label(dataset_dir, label),
                                 x_axis_mode)
        ax.set_ylabel(_winrate_ylabel(metric))
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=_STACK_COLORS["cf"],
                          alpha=0.82, label="Interactions wins"),
            plt.Rectangle((0, 0), 1, 1, color=_STACK_COLORS["llm"],
                          alpha=0.82, label="Text wins"),
            Line2D([0], [0], color="grey", linestyle="--",
                   linewidth=1.2, label="50%"),
        ]
        legend = ax.legend(handles=handles, loc="upper right",
                           fontsize=9, framealpha=0.92)
        fig.tight_layout()
        _save(fig, out_base, extra_artists=(legend,))
        plt.close(fig)
        return

    families = {
        "amazon": [d for d in datasets if d[0].startswith("amazon_")],
        "goodreads": [d for d in datasets if d[0].startswith("goodreads_")],
    }
    family_keys = [k for k in ("amazon", "goodreads") if families[k]]
    if not family_keys:
        return
    fig, axes = plt.subplots(1, len(family_keys),
                             figsize=(5.6 * len(family_keys), 4.6),
                             sharey=True)
    if len(family_keys) == 1:
        axes = [axes]

    for ax, family in zip(axes, family_keys):
        curves: list[tuple[np.ndarray, np.ndarray]] = []
        for dataset_dir, _label in families[family]:
            wr = per_ds.get(dataset_dir, {})
            if len(wr) < 2:
                continue
            ns = sorted(wr.keys())
            curves.append((np.array(ns, dtype=float),
                           np.array([wr[n] for n in ns], dtype=float)))
        if len(curves) >= 2:
            agg_xs, agg_ys = _aggregate_curve(curves)
        elif len(curves) == 1:
            agg_xs, agg_ys = curves[0]
        else:
            agg_xs, agg_ys = np.array([]), np.array([])
        n_total = len(families[family])
        title = (f"{family.capitalize()} "
                 f"(mean of {len(curves)}/{n_total} datasets)")
        _draw_stacked_area_panel(ax, agg_xs, agg_ys, title, x_axis_mode)
    axes[0].set_ylabel(_winrate_ylabel(metric))
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=_STACK_COLORS["cf"],
                      alpha=0.82, label="Interactions wins"),
        plt.Rectangle((0, 0), 1, 1, color=_STACK_COLORS["llm"],
                      alpha=0.82, label="Text wins"),
        Line2D([0], [0], color="grey", linestyle="--",
               linewidth=1.2, label="50%"),
    ]
    # Anchor legend BOTTOM at the figure top so it grows upward into
    # the `extra_artists` margin — keeps it clear of per-panel titles.
    legend = fig.legend(handles=handles, loc="lower center",
                        ncol=3, bbox_to_anchor=(0.5, 1.0),
                        fontsize=10, framealpha=0.92)
    fig.tight_layout()
    _save(fig, out_base, extra_artists=(legend,))
    plt.close(fig)


def _anchor_aggregate(per_ds: dict[str, dict[int, float]],
                      dataset_dirs: list[str], anchors: list[int]
                      ) -> dict[int, float]:
    """Average per-dataset CF win-rates within each anchor's neighborhood.
    Returns {anchor: mean_rate} for anchors with ≥1 contributing dataset."""
    buckets: dict[int, list[float]] = {a: [] for a in anchors}
    for ds in dataset_dirs:
        for n, wr in per_ds.get(ds, {}).items():
            a = _bin_to_anchor(n, anchors)
            if a is None or np.isnan(wr):
                continue
            buckets[a].append(float(wr))
    return {a: float(np.mean(vs)) for a, vs in buckets.items() if vs}


def _anchor_aggregate_split(
        per_ds: dict[str, dict[int, tuple[float, float, float]]],
        dataset_dirs: list[str], anchors: list[int]
) -> dict[int, tuple[float, float, float]]:
    """Average (llm, tie, cf) triples independently across the datasets
    contributing to each anchor's neighborhood. Each output triple still
    sums to ~1.0 (up to floating-point drift), preserving the stacked-bar
    invariant."""
    buckets: dict[int, list[tuple[float, float, float]]] = {a: [] for a in anchors}
    for ds in dataset_dirs:
        for n, triple in per_ds.get(ds, {}).items():
            a = _bin_to_anchor(n, anchors)
            if a is None:
                continue
            if any(np.isnan(v) for v in triple):
                continue
            buckets[a].append((float(triple[0]), float(triple[1]),
                               float(triple[2])))
    out: dict[int, tuple[float, float, float]] = {}
    for a, vs in buckets.items():
        if not vs:
            continue
        arr = np.array(vs, dtype=float)
        means = arr.mean(axis=0)
        out[a] = (float(means[0]), float(means[1]), float(means[2]))
    return out


def _shared_anchors(per_ds: dict[str, dict[int, float]],
                    dataset_dirs: list[str], anchors: list[int]
                    ) -> list[int]:
    """Return only anchors where EVERY dataset in *dataset_dirs* (that
    has any data on this axis) has at least one non-NaN snap-to-anchor
    run. Ensures the aggregated bars in a multi-dataset stacked-bar
    plot are apples-to-apples (every bar averages over the full set of
    contributing datasets, not a silently-varying subset).

    Datasets with no data on this axis are excluded from the "every
    dataset contributes" check; otherwise the result would be empty
    whenever any single dataset is missing the axis entirely."""
    if not anchors or not dataset_dirs:
        return list(anchors)
    contributing_ds = [ds for ds in dataset_dirs if per_ds.get(ds)]
    if not contributing_ds:
        return []
    out: list[int] = []
    for a in anchors:
        all_contribute = True
        for ds in contributing_ds:
            wr = per_ds[ds]
            if not any(_bin_to_anchor(n, anchors) == a
                       and not np.isnan(v)
                       for n, v in wr.items()):
                all_contribute = False
                break
        if all_contribute:
            out.append(a)
    return out


def _stacked_bar_xlabel(x_axis_mode: str) -> str:
    """Stacked-bar-specific x-axis label (delegates to the shared helper)."""
    return _x_axis_label(x_axis_mode)


_MODEL_LABEL_MIN_FRAC = 0.02   # hide LLM/CF % labels for slices <2%
_TIE_LABEL_MIN_FRAC = 0.08     # hide tie % label for slices <8%


def _draw_stacked_bar_panel(
        ax, anchor_to_triple: dict[int, tuple[float, float, float]],
        title: str, x_axis_mode: str) -> None:
    """One stacked-bar panel. `anchor_to_triple` maps anchor →
    (llm_frac, tie_frac, cf_frac); the panel stacks CF (teal, bottom),
    ties (grey, middle), LLM (red, top). The top of the CF segment
    reads as CF win-rate. Each segment carries its integer-percent
    label, suppressed for very narrow slices."""
    if not anchor_to_triple:
        ax.text(0.5, 0.5, "(insufficient Interactions runs)",
                transform=ax.transAxes, ha="center", va="center",
                color="grey", fontsize=11)
        ax.set_title(title)
        ax.set_ylim(0.0, 1.0)
        return
    anchors = sorted(anchor_to_triple.keys())
    triples = np.array([anchor_to_triple[a] for a in anchors], dtype=float)
    triples = np.clip(triples, 0.0, 1.0)
    # Re-normalize defensively so the stack still reaches 1.0 after
    # clipping (drift here is sub-1e-12 in practice).
    row_sums = triples.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    triples = triples / row_sums
    llm_rates = triples[:, 0]
    tie_rates = triples[:, 1]
    cf_rates = triples[:, 2]
    positions = np.arange(len(anchors), dtype=float)
    width = 0.78
    ax.bar(positions, cf_rates, width=width, color=_STACK_COLORS["cf"],
           alpha=0.88, edgecolor="white", linewidth=0.6, zorder=2)
    ax.bar(positions, tie_rates, bottom=cf_rates, width=width,
           color=_STACK_COLORS["tie"], alpha=0.88, edgecolor="white",
           linewidth=0.6, zorder=2)
    ax.bar(positions, llm_rates, bottom=cf_rates + tie_rates, width=width,
           color=_STACK_COLORS["llm"], alpha=0.88, edgecolor="white",
           linewidth=0.6, zorder=2)
    for x, lr, tr, cr in zip(positions, llm_rates, tie_rates, cf_rates):
        if cr >= _MODEL_LABEL_MIN_FRAC:
            ax.text(x, cr / 2.0, f"{int(round(cr * 100))}%",
                    ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold", zorder=4)
        if tr >= _TIE_LABEL_MIN_FRAC:
            ax.text(x, cr + tr / 2.0, f"{int(round(tr * 100))}%",
                    ha="center", va="center", color="black",
                    fontsize=9, fontweight="bold", zorder=4)
        if lr >= _MODEL_LABEL_MIN_FRAC:
            ax.text(x, cr + tr + lr / 2.0,
                    f"{int(round(lr * 100))}%",
                    ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold", zorder=4)
    ax.set_xticks(positions)
    ax.set_xticklabels([_format_n(int(a)) for a in anchors])
    ax.set_xlim(-0.6, len(anchors) - 0.4)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(_stacked_bar_xlabel(x_axis_mode))
    ax.set_title(title)


def plot_stacked_bar(datasets: list[tuple[str, str]], metric: str,
                     split: str, x_axis_mode: str, out_base: Path,
                     cache: dict | None = None) -> None:
    """100% stacked bars at each canonical log-spaced training size.
    Single-dataset → 1 panel with bars at that dataset's snap-to-anchor
    runs. Multi-dataset → side-by-side family panels using the
    per-anchor mean across each family's datasets."""
    if cache is None:
        cache = {}
    per_ds = _per_dataset_winrates_split(datasets, metric, split,
                                         x_axis_mode, cache)
    # Scalar projection for `_shared_anchors` (which only checks NaN-ness
    # to decide whether an anchor has a contributing run; the actual
    # rates aren't used). `_winrate_pairwise_split` returns either an
    # all-valid or all-NaN triple, so the first element is a faithful
    # validity proxy.
    per_ds_scalar = {ds: {n: triple[0] for n, triple in d.items()}
                     for ds, d in per_ds.items()}
    anchors = _anchors_for(x_axis_mode)
    is_single = len(datasets) == 1

    if is_single:
        dataset_dir, label = datasets[0]
        rates = _anchor_aggregate_split(per_ds, [dataset_dir], anchors)
        fig, ax = plt.subplots(figsize=(7.6, 3.4))
        _draw_stacked_bar_panel(ax, rates,
                                _prefixed_label(dataset_dir, label),
                                x_axis_mode)
        ax.set_ylabel(_winrate_ylabel(metric))
        include_tie = _max_tie_rate([rates]) >= _TIE_LABEL_MIN_FRAC
        handles = _stacked_bar_handles(include_tie)
        fig.tight_layout(pad=0.6)
        legend = fig.legend(handles=handles, loc="upper center",
                            ncol=len(handles), bbox_to_anchor=(0.5, 0.02),
                            framealpha=0.92)
        _save(fig, out_base, extra_artists=(legend,))
        plt.close(fig)
        return

    families = {
        "amazon": [d for d in datasets if d[0].startswith("amazon_")],
        "goodreads": [d for d in datasets if d[0].startswith("goodreads_")],
    }
    family_keys = [k for k in ("amazon", "goodreads") if families[k]]
    if not family_keys:
        return
    fig, axes = plt.subplots(1, len(family_keys),
                             figsize=(5.6 * len(family_keys), 3.4),
                             sharey=True)
    if len(family_keys) == 1:
        axes = [axes]
    per_family_rates = []
    for ax, family in zip(axes, family_keys):
        ds_dirs = [d[0] for d in families[family]]
        # Limit anchors to ones where every dataset in the family
        # contributes — so the aggregate at the rightmost bar is a true
        # mean over all datasets (no silent dropout when one dataset's
        # pool can't reach the canonical cap).
        family_anchors = _shared_anchors(per_ds_scalar, ds_dirs, anchors)
        rates = _anchor_aggregate_split(per_ds, ds_dirs, family_anchors)
        per_family_rates.append(rates)
        title = f"{family.capitalize()} Datasets"
        _draw_stacked_bar_panel(ax, rates, title, x_axis_mode)
    axes[0].set_ylabel(_winrate_ylabel(metric))
    include_tie = _max_tie_rate(per_family_rates) >= _TIE_LABEL_MIN_FRAC
    handles = _stacked_bar_handles(include_tie)
    fig.tight_layout(pad=0.6)
    # Anchor legend TOP at the figure bottom so it grows downward into
    # the `extra_artists` margin — keeps it clear of per-panel x-labels.
    legend = fig.legend(handles=handles, loc="upper center",
                        ncol=len(handles), bbox_to_anchor=(0.5, 0.02),
                        framealpha=0.92)
    _save(fig, out_base, extra_artists=(legend,))
    plt.close(fig)


def plot_stacked_bar_grid(datasets: list[tuple[str, str]], metric: str,
                          split: str, x_axis_mode: str, out_base: Path,
                          cache: dict | None = None) -> None:
    """2×3 grid of per-dataset stacked-bar plots — one panel per dataset.
    Row 1: Amazon datasets, Row 2: Goodreads datasets. No aggregation —
    each subplot shows that single dataset's raw win-rates."""
    if cache is None:
        cache = {}
    per_ds = _per_dataset_winrates_split(datasets, metric, split,
                                         x_axis_mode, cache)
    anchors = _anchors_for(x_axis_mode)

    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]
    ordered = amazon[:3] + goodreads[:3]
    if not ordered:
        return

    nrows, ncols = 2, 3
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5.6 * ncols, 3.0 * nrows),
                             sharey=True)
    flat = axes.flatten()
    per_panel_rates = []
    for i, (dataset_dir, label) in enumerate(ordered[:nrows * ncols]):
        rates = _anchor_aggregate_split(per_ds, [dataset_dir], anchors)
        per_panel_rates.append(rates)
        title = _prefixed_label(dataset_dir, label)
        _draw_stacked_bar_panel(flat[i], rates, title, x_axis_mode)
    # Blank any unused subplots
    for i in range(len(ordered), nrows * ncols):
        flat[i].set_axis_off()

    # Y-label on the leftmost column of each row
    for row in range(nrows):
        axes[row, 0].set_ylabel(_winrate_ylabel(metric))

    include_tie = _max_tie_rate(per_panel_rates) >= _TIE_LABEL_MIN_FRAC
    handles = _stacked_bar_handles(include_tie)
    fig.tight_layout(pad=0.6)
    legend = fig.legend(handles=handles, loc="upper center",
                        ncol=len(handles), bbox_to_anchor=(0.5, 0.02),
                        framealpha=0.92)
    _save(fig, out_base, extra_artists=(legend,))
    plt.close(fig)


def plot_winrate_heatmap(datasets: list[tuple[str, str]], metric: str,
                         split: str, x_axis_mode: str, out_base: Path,
                         cache: dict | None = None) -> None:
    """Heatmap: rows = datasets, columns = log-spaced training-size
    anchors, cell value = CF win-rate. Red at low values (LLM dominates),
    teal at high values (CF dominates), direct two-color interpolation.
    NaN cells (no run snapped to that anchor, or no LLM run on the
    split) are drawn light grey. No internal gridlines."""
    if cache is None:
        cache = {}
    per_ds = _per_dataset_winrates(datasets, metric, split, x_axis_mode, cache)
    anchors = _anchors_for(x_axis_mode)

    used_anchors: list[int] = []
    for a in anchors:
        for ds, _label in datasets:
            wr = per_ds.get(ds, {})
            if any(_bin_to_anchor(n, anchors) == a and not np.isnan(v)
                   for n, v in wr.items()):
                used_anchors.append(a)
                break
    if not used_anchors:
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        ax.text(0.5, 0.5, f"(no Interactions runs on axis={x_axis_mode})",
                transform=ax.transAxes, ha="center", va="center",
                color="grey", fontsize=12)
        ax.set_axis_off()
        _save(fig, out_base)
        plt.close(fig)
        return

    # Reorder rows by the (interpolated) n at which CF win-rate first
    # hits 0.5 — i.e. where the LLM loses majority. Lowest-n crossings
    # at the top (CF catches up fastest), datasets that never cross
    # next (tiebroken by closeness to crossing — highest observed CF
    # rate first), and datasets with no data on this axis at the
    # bottom.
    def _sort_key(ds_label):
        ds, _label = ds_label
        wr = per_ds.get(ds, {})
        cx = _cf_crossover_n(wr)
        if np.isnan(cx):
            return (3, 0.0)
        if cx == -float("inf"):
            cf_min = min(v for v in wr.values() if not np.isnan(v))
            return (0, -cf_min)  # more CF-dominant first
        if cx == float("inf"):
            cf_max = max(v for v in wr.values() if not np.isnan(v))
            return (2, -cf_max)  # closer to crossing first
        return (1, cx)
    rows = sorted(datasets, key=_sort_key)

    matrix = np.full((len(rows), len(used_anchors)), np.nan, dtype=float)
    for i, (ds, _label) in enumerate(rows):
        bucket: dict[int, tuple[int, float]] = {}
        for n, wr in per_ds.get(ds, {}).items():
            a = _bin_to_anchor(n, anchors)
            if a is None or np.isnan(wr):
                continue
            cur = bucket.get(a)
            if cur is None or n > cur[0]:
                bucket[a] = (n, float(wr))
        for j, a in enumerate(used_anchors):
            if a in bucket:
                matrix[i, j] = bucket[a][1]

    import matplotlib.colors as mcolors
    cmap = _winrate_cmap()
    cmap.set_bad(color="#EEEEEE")
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    masked = np.ma.masked_invalid(matrix)

    fig, ax = plt.subplots(figsize=(1.05 * len(used_anchors) + 3.0,
                                    0.6 * len(rows) + 1.8))
    im = ax.imshow(masked, aspect="auto", cmap=cmap, norm=norm)
    # No internal grid — just the cell-color boundaries.
    ax.grid(False)
    ax.set_xticks(np.arange(len(used_anchors)))
    ax.set_xticklabels([_format_n(a) for a in used_anchors])
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([_prefixed_label(ds, label) for ds, label in rows])
    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xlabel(_x_axis_label(x_axis_mode))
    # No title — the colorbar already labels what the cells encode
    # (CF win-rate), and the split is implicit in the output folder.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isnan(matrix[i, j]):
                continue
            v = matrix[i, j]
            txt_color = "white" if (v < 0.30 or v > 0.70) else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color=txt_color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(_winrate_ylabel(metric))
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.outline.set_visible(False)
    fig.tight_layout()
    _save(fig, out_base)
    plt.close(fig)


def run_stacked_area(split: str, metric: str,
                     datasets: list[tuple[str, str]],
                     x_axis_modes: list[str]) -> None:
    """Render 100% stacked-area plots. Per-dataset variant when one
    dataset is passed; family + cross-family variants otherwise."""
    cache: dict = {}
    print(f"\n=== stacked-area  split={split}  metric={metric} ===")
    if len(datasets) == 1:
        dataset_dir, _label = datasets[0]
        for mode in x_axis_modes:
            out = (IMGS_DIR / dataset_dir / split
                   / f"cf_stacked_area_x-{mode}_{_filename_metric_slug(metric)}")
            plot_stacked_area(datasets, metric, split, mode, out, cache)
        return
    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]
    groups: list[tuple[str, list[tuple[str, str]]]] = []
    # Combined cross-family group first so the headline figure renders
    # before the per-family variants.
    if amazon and goodreads:
        groups.append(("amazon_and_goodreads_all", datasets))
    if len(amazon) >= 2:
        groups.append(("amazon_all", amazon))
    if len(goodreads) >= 2:
        groups.append(("goodreads_all", goodreads))
    for family_dir, ds_subset in groups:
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / f"cf_stacked_area_x-{mode}_{_filename_metric_slug(metric)}")
            plot_stacked_area(ds_subset, metric, split, mode, out, cache)


def run_stacked_bar(split: str, metric: str,
                    datasets: list[tuple[str, str]],
                    x_axis_modes: list[str]) -> None:
    """Render 100% stacked-bar plots (discrete log-anchor variant)."""
    cache: dict = {}
    print(f"\n=== stacked-bar  split={split}  metric={metric} ===")
    if len(datasets) == 1:
        dataset_dir, _label = datasets[0]
        for mode in x_axis_modes:
            out = (IMGS_DIR / dataset_dir / split
                   / f"cf_stacked_bar_x-{mode}_{_filename_metric_slug(metric)}")
            plot_stacked_bar(datasets, metric, split, mode, out, cache)
        return
    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]
    groups: list[tuple[str, list[tuple[str, str]]]] = []
    # Combined cross-family group first so the headline figure renders
    # before the per-family variants.
    if amazon and goodreads:
        groups.append(("amazon_and_goodreads_all", datasets))
    if len(amazon) >= 2:
        groups.append(("amazon_all", amazon))
    if len(goodreads) >= 2:
        groups.append(("goodreads_all", goodreads))
    for family_dir, ds_subset in groups:
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / f"cf_stacked_bar_x-{mode}_{_filename_metric_slug(metric)}")
            plot_stacked_bar(ds_subset, metric, split, mode, out, cache)
    # 2x3 grid variant — one panel per dataset, no aggregation. Saved
    # under the cross-family dir so it lives alongside the combined
    # stacked-bar.
    if amazon and goodreads:
        for mode in x_axis_modes:
            out = (IMGS_DIR / "amazon_and_goodreads_all" / split
                   / f"cf_stacked_bar_grid_x-{mode}_{_filename_metric_slug(metric)}")
            plot_stacked_bar_grid(datasets, metric, split, mode, out, cache)


def run_heatmap(split: str, metric: str,
                datasets: list[tuple[str, str]],
                x_axis_modes: list[str]) -> None:
    """Render the dataset × n win-rate heatmap. When ≥2 datasets per
    family are passed, also emit per-family variants alongside the
    cross-family combined view (mirrors the stacked-bar layout)."""
    cache: dict = {}
    print(f"\n=== heatmap  split={split}  metric={metric} ===")
    if len(datasets) == 1:
        dataset_dir, _label = datasets[0]
        for mode in x_axis_modes:
            out = (IMGS_DIR / dataset_dir / split
                   / f"cf_winrate_heatmap_x-{mode}_{_filename_metric_slug(metric)}")
            plot_winrate_heatmap(datasets, metric, split, mode, out, cache)
        return
    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]
    groups: list[tuple[str, list[tuple[str, str]]]] = []
    # Combined cross-family group first so the headline figure renders
    # before the per-family variants.
    if amazon and goodreads:
        groups.append(("amazon_and_goodreads_all", datasets))
    if len(amazon) >= 2:
        groups.append(("amazon_all", amazon))
    if len(goodreads) >= 2:
        groups.append(("goodreads_all", goodreads))
    for family_dir, ds_subset in groups:
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / f"cf_winrate_heatmap_x-{mode}_{_filename_metric_slug(metric)}")
            plot_winrate_heatmap(ds_subset, metric, split, mode, out, cache)


def run(split: str, metric: str, datasets: list[tuple[str, str]],
        show_llm: bool, show_cf_full: bool,
        show_intersection: bool, show_extrap_intersection: bool,
        x_axis_modes: list[str]) -> None:
    """Per-dataset + combined ablation plots. Renders one figure per
    (dataset × x_axis_mode) and one per (combined-family × x_axis_mode).
    Output filenames carry the mode: `cf_scaling_curve_x-<mode>`.
    The two modes consult different CF run sets (users-cap ablation vs
    interactions-cap ablation), so the per-dataset summary print and the
    intersection report are emitted once per (mode, split)."""
    cache: dict[tuple[str, str], dict[int, tuple[float, bool]]] = {}
    print(f"\n=== split={split} metric={metric} ===")

    for dataset_dir, label in datasets:
        for mode in x_axis_modes:
            out = (IMGS_DIR / dataset_dir / split
                   / f"cf_scaling_curve_x-{mode}_{_filename_metric_slug(metric)}")
            data = plot_per_dataset(
                dataset_dir, label, metric, split, out,
                show_llm, show_cf_full,
                show_intersection, show_extrap_intersection,
                x_axis_mode=mode)
            cache[(dataset_dir, mode)] = data
            ns = sorted(data.keys())
            if ns:
                pretty = ", ".join(
                    f"{_format_n(n)}={data[n][0]:.4f}"
                    f"{'*' if data[n][1] else ''}"
                    for n in ns)
                print(f"  {label} [x={mode}]: {pretty}")
            else:
                print(f"  {label} [x={mode}]: no CF runs found")

    amazon = [d for d in datasets if d[0].startswith("amazon_")]
    goodreads = [d for d in datasets if d[0].startswith("goodreads_")]

    for mode in x_axis_modes:
        if len(amazon) >= 2:
            plot_combined(
                amazon, metric, split,
                f"Amazon — Interactions scaling curve ({split})",
                IMGS_DIR / "amazon_all" / split
                / f"cf_scaling_curve_x-{mode}_{_filename_metric_slug(metric)}",
                cache, show_llm, show_cf_full,
                show_intersection, show_extrap_intersection,
                x_axis_mode=mode)
        if len(goodreads) >= 2:
            plot_combined(
                goodreads, metric, split,
                f"Goodreads — Interactions scaling curve ({split})",
                IMGS_DIR / "goodreads_all" / split
                / f"cf_scaling_curve_x-{mode}_{_filename_metric_slug(metric)}",
                cache, show_llm, show_cf_full,
                show_intersection, show_extrap_intersection,
                x_axis_mode=mode)
        if len(amazon) >= 1 and len(goodreads) >= 1:
            plot_combined(
                datasets, metric, split,
                f"Amazon + Goodreads — Interactions scaling curve ({split})",
                IMGS_DIR / "amazon_and_goodreads_all" / split
                / f"cf_scaling_curve_x-{mode}_{_filename_metric_slug(metric)}",
                cache, show_llm, show_cf_full,
                show_intersection, show_extrap_intersection,
                x_axis_mode=mode)

    llm_aucs = {d: _load_llm_test_auc(d, metric) for d, _ in datasets}
    llm_aucs = {d: a for d, a in llm_aucs.items() if a is not None}
    dataset_labels = {d: lbl for d, lbl in datasets}
    for mode in x_axis_modes:
        _print_intersection_report(split, mode, cache, llm_aucs,
                                   dataset_labels)


def _parse_dataset_arg(tokens: list[str]) -> list[tuple[str, str]]:
    known = dict(ALL_DATASETS)
    return [(tok, known.get(tok, tok)) for tok in tokens]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="Dataset dir names under results/ "
                         "(default: all 6 amazon+goodreads gpt-5 datasets)")
    ap.add_argument("--metric", default="user_wise_auc",
                    choices=list(SUPPORTED_METRICS),
                    help="Average per-user metric to plot (default: "
                         "user_wise_auc). user_wise_auc is read directly "
                         "from eval_stats.json::eval_metrics; "
                         "user_wise_ndcg_at_10 and user_wise_mrr are "
                         "computed once from the predictions CSV and "
                         "cached in a sidecar JSON next to eval_stats.")
    ap.add_argument("--selection-metric", default="user_wise_ndcg_at_10",
                    choices=list(SUPPORTED_METRICS),
                    help="Metric used to pick the val-best CF config per "
                         "actual_n. Default: user_wise_ndcg_at_10.")
    ap.add_argument("--splits", nargs="+",
                    default=["validation", "test"],
                    choices=["validation", "test"],
                    help="Splits to plot (default: both)")
    ap.add_argument("--show-llm-baseline", action="store_true",
                    help="Overlay gpt-5 LLM performance as a horizontal "
                         "reference line (default: off)")
    ap.add_argument("--show-cf-full-train-baseline", action="store_true",
                    help="Overlay full-train CF performance from SUMMARY.md "
                         "as a horizontal reference line (default: off; "
                         "note that the scaling curve already includes the "
                         "full-pool point as a data dot)")
    ap.add_argument("--show-intersection-marker", action="store_true",
                    help="Drop a dataset-colored thick-plus marker on the "
                         "CF=LLM intersection point when the crossing is "
                         "interpolated (i.e. inside the observed "
                         "n_train_users range). Default: off.")
    ap.add_argument("--show-extrapolated-intersection-marker",
                    action="store_true",
                    help="Also drop thick-plus markers on extrapolated "
                         "CF=LLM crossings (projected beyond the observed "
                         "n_train_users). The x-axis is extended to fit "
                         "the rightmost extrapolated point. Default: off.")
    ap.add_argument("--paper-hero", action="store_true",
                    help="Produce the paper-style hero figure(s) under "
                         "imgs/<family>_all/<split>/cf_scaling_hero_x-<mode>_<metric>.{png,"
                         "pdf} instead of the per-dataset / combined ablation "
                         "plots. Two bold aggregated CF curves (Amazon, "
                         "Goodreads) in the foreground with per-dataset "
                         "curves faded in the background. Default: off.")
    ap.add_argument("--x-axis-mode",
                    choices=["users", "interactions", "both"],
                    default="both",
                    help="X-axis units. 'users' reads CF runs from the "
                         "`n_train_users`-cap ablation; 'interactions' "
                         "reads from the disjoint `n_train_interactions`-"
                         "cap ablation (each run's `n_train_interactions_"
                         "actual` is used as the x-value). 'both' (default) "
                         "produces one figure per mode. Honored by all "
                         "plot variants. Output filenames carry the mode "
                         "(`cf_scaling_curve_x-<mode>` etc.).")
    ap.add_argument("--win-rate", action="store_true",
                    help="Render per-user CF-vs-LLM pairwise win-rate plot. "
                         "Outputs: imgs/<family>_all/<split>/"
                         "cf_winrate_pairwise_x-<mode>.{png,pdf}. "
                         "Default: off.")
    ap.add_argument("--no-pairwise-legend", action="store_true",
                    help="When set together with --win-rate, suppress the "
                         "in-plot legend on every cf_winrate_pairwise figure "
                         "and append `_no-legend` to the filename "
                         "(`cf_winrate_pairwise_x-<mode>_<slug>_no-legend"
                         ".{png,pdf}`). Used when stacking several pairwise "
                         "plots side-by-side and rendering one "
                         "shared legend separately. Default: off.")
    ap.add_argument("--win-rate-grid", action="store_true",
                    help="Render a single 1x4 win-rate figure with one panel "
                         "per metric (fixed order: MRR, ROC AUC, Recall@10, "
                         "NDCG@10) at the hero figure's width, with one shared "
                         "legend below the row. Outputs: imgs/<family>_all/"
                         "<split>/cf_winrate_grid_x-<mode>.{png,pdf}. Intended "
                         "for the paper as the test-split companion to the "
                         "hero (run with `--splits test`). Default: off.")
    ap.add_argument("--win-rate-grid-multi-model", action="store_true",
                    help="Multi-model 1x4 win-rate grid on ONE dataset: one "
                         "curve per --model-tree entry. "
                         "Ignores --datasets.")
    ap.add_argument("--model-tree", nargs=4, action="append", default=None,
                    metavar=("CF_TREE", "LLM_TREE", "LLM_MODEL", "LABEL"),
                    help="One multi-model entry: results tree holding the CF "
                         "sweep, results tree holding the LLM run, the LLM "
                         "model_name (e.g. bifrost/gpt-6-astra) — or "
                         "run:<run dir> for a val-selected baseline such as "
                         "the categorical MLP — and the legend label. Trees "
                         "are absolute paths or names under --results-root. "
                         "Repeatable.")
    ap.add_argument("--multi-model-baseline-label", default="Text",
                    help="Name of the model family the CF curves are compared "
                         "against in the multi-model grid (y-label "
                         "'Interactions vs. <label>'; non-default labels are "
                         "stamped into the output filename as _vs-<slug>). "
                         "Use e.g. 'Categorical' with run:<dir> entries that "
                         "point at the val-selected categorical MLP runs.")
    ap.add_argument("--multi-model-extrap-max-x", type=float, default=1e7,
                    help="Multi-model grid: draw a dashed log-linear "
                         "extrapolation + star for curves that never reach "
                         "50%% only if the projected crossover is at or below "
                         "this training size (default 1e7 interactions); "
                         "otherwise print it only.")
    ap.add_argument("--multi-model-out-dir", type=Path, default=None,
                    help="Output dir for the multi-model grid (default: "
                         "<imgs-root>/multi-model/<split>/).")
    ap.add_argument("--gap-pdf", action="store_true",
                    help="Render kernel-density PDF of per-user (CF − LLM) "
                         "AUC gap at multiple n_train_users values. Output: "
                         "imgs/amazon_and_goodreads_all/<split>/cf_gap_pdf."
                         "{png,pdf}. Default: off.")
    ap.add_argument("--pdf-n-train-users", default="3000,30000,100000",
                    help="Comma-separated n_train_users values for the "
                         "gap-PDF plot when --x-axis-mode is 'users' "
                         "(default: 3000,30000,100000).")
    ap.add_argument("--pdf-n-train-interactions",
                    default="10000,100000,1000000",
                    help="Comma-separated n_train_interactions values for "
                         "the gap-PDF plot when --x-axis-mode is "
                         "'interactions' (default: 10000,100000,1000000). "
                         "Picked to span the ablation's typical range "
                         "(1K–10M) at log-spaced anchors.")
    ap.add_argument("--stacked-area", action="store_true",
                    help="Render 100%% stacked-area plots of CF-vs-LLM "
                         "win-rate over training size. Output: imgs/"
                         "<family>_all/<split>/cf_stacked_area_x-<mode>."
                         "{png,pdf}. Default: off.")
    ap.add_argument("--stacked-bar", action="store_true",
                    help="Render 100%% stacked-bar plots at log-spaced "
                         "training-size anchors. Output: imgs/"
                         "<family>_all/<split>/cf_stacked_bar_x-<mode>."
                         "{png,pdf}. Default: off.")
    ap.add_argument("--heatmap", action="store_true",
                    help="Render the dataset × training-size CF-win-rate "
                         "heatmap (RdBu, centered at 0.5). Output: imgs/"
                         "amazon_and_goodreads_all/<split>/"
                         "cf_winrate_heatmap_x-<mode>.{png,pdf}. "
                         "Default: off.")
    ap.add_argument("--x-axis-min", type=float, default=None,
                    help="Clip the x-axis at this minimum n value. "
                         "Affects both continuous (line) and discrete "
                         "(heatmap/stacked-bar) plots. Default: the "
                         "lowest n present in the data.")
    ap.add_argument("--x-axis-max", type=float, default=None,
                    help="Clip the x-axis at this maximum n value. "
                         "Default: the highest n present in the data.")
    ap.add_argument("--results-root", type=Path, default=None,
                    help="Results base dir holding <dataset>/<split>/ "
                         "(default: the repo's results/).")
    ap.add_argument("--imgs-root", type=Path, default=None,
                    help="Images base dir for all outputs (default: the "
                         "repo's imgs/).")
    ap.add_argument("--model-suffix", default="gpt-5",
                    help="Dataset-dir suffix for the default dataset list "
                         "(default: gpt-5). E.g. gpt-6 -> "
                         "amazon_Movies_TV_gpt-6.")
    ap.add_argument("--llm-test-model", default=None,
                    help="LLM model_name for the test-split zero-shot "
                         f"baseline (default: {LLM_TEST_MODEL}). Also used "
                         "for the LLM hline on validation plots.")
    ap.add_argument("--llm-val-model", default=None,
                    help="LLM model_name for the validation-split per-user "
                         f"win-rate baseline (default: {LLM_VAL_MODEL}).")
    args = ap.parse_args()

    configure_layout(results_root=args.results_root, imgs_dir=args.imgs_root,
                     model_suffix=args.model_suffix,
                     llm_test_model=args.llm_test_model,
                     llm_val_model=args.llm_val_model)

    global _X_AXIS_MIN, _X_AXIS_MAX, _SELECTION_METRIC
    _X_AXIS_MIN = args.x_axis_min
    _X_AXIS_MAX = args.x_axis_max
    _SELECTION_METRIC = args.selection_metric

    datasets = (_parse_dataset_arg(args.datasets)
                if args.datasets else list(ALL_DATASETS))
    modes = (["users", "interactions"]
             if args.x_axis_mode == "both"
             else [args.x_axis_mode])

    special_mode = (args.paper_hero or args.win_rate or args.win_rate_grid
                    or args.win_rate_grid_multi_model or args.gap_pdf or args.stacked_area or args.stacked_bar
                    or args.heatmap)
    if args.paper_hero:
        for split in args.splits:
            run_paper_hero(split, args.metric, datasets, modes)
    if args.win_rate:
        for split in args.splits:
            run_winrate(split, args.metric, datasets, modes,
                        no_legend=args.no_pairwise_legend)
    if args.win_rate_grid:
        for split in args.splits:
            run_winrate_grid(split, datasets, modes)
    if args.win_rate_grid_multi_model:
        if not args.model_tree:
            ap.error("--win-rate-grid-multi-model needs >= 1 --model-tree")
        entries = [tuple(e) for e in args.model_tree]
        global MULTI_MODEL_BASELINE_LABEL, MULTI_MODEL_EXTRAP_MAX_X
        MULTI_MODEL_BASELINE_LABEL = args.multi_model_baseline_label
        MULTI_MODEL_EXTRAP_MAX_X = args.multi_model_extrap_max_x
        for split in args.splits:
            run_winrate_grid_multi_model(split, entries, modes,
                                         args.multi_model_out_dir)
    if args.gap_pdf:
        n_users = [int(x.strip())
                   for x in args.pdf_n_train_users.split(",") if x.strip()]
        n_ints = [int(x.strip())
                  for x in args.pdf_n_train_interactions.split(",")
                  if x.strip()]
        for split in args.splits:
            run_gap_pdf(split, args.metric, datasets, modes,
                        n_users, n_ints)
    if args.stacked_area:
        for split in args.splits:
            run_stacked_area(split, args.metric, datasets, modes)
    if args.stacked_bar:
        for split in args.splits:
            run_stacked_bar(split, args.metric, datasets, modes)
    if args.heatmap:
        for split in args.splits:
            run_heatmap(split, args.metric, datasets, modes)
    if special_mode:
        return

    for split in args.splits:
        run(split, args.metric, datasets,
            args.show_llm_baseline, args.show_cf_full_train_baseline,
            args.show_intersection_marker,
            args.show_extrapolated_intersection_marker,
            modes)
    print("\n(* = point fell back because val-best config isn't in the "
          "target split yet — shown with hollow marker)")


if __name__ == "__main__":
    main()
