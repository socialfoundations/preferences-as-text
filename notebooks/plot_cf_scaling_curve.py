#!/usr/bin/env python
"""Plot collaborative filtering performance against training size (Figs. 1 and 4).

Select configurations by validation score at each size. If a configuration
was run more than once, use the latest run in each split. Sizes whose
val-best configuration has no test result are left out of test plots.

Outputs under --imgs-root (<group>: amazon_and_goodreads_all, amazon_all,
goodreads_all; the win-rate grid of a single --datasets entry goes to <dataset>):
  - --paper-hero: <group>/<split>/cf_scaling_hero_x-<mode>_<metric>.{png,pdf}
  - --win-rate-grid: <group>/<split>/cf_winrate_grid_x-<mode>[_sel-<metric>].{png,pdf}
  - --win-rate-grid-multi-model: multi-model/<split>/cf_winrate_grid_multi-model_x-<mode>[_sel-<metric>].{png,pdf}
"""
from __future__ import annotations

import argparse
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
    run_predictions_csv,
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
                axis: str = "users", predictions: bool = False) -> list[dict]:
    """One row per CF eval_stats.json under results/<dataset>/<split> on
    `axis` (filter and `actual_n` as in `_resolve_actual_n`), deduplicated
    by resolved path. Row keys: actual_n, pool, select (`_SELECTION_METRIC`),
    report (`metric`), fingerprint, run_order, and with `predictions` the
    run's predictions CSV (opt-in: the lookup stats files the intersection
    script's glob/json caches do not cover)."""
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
        row = {
            "actual_n": actual_n,
            "pool": pool,
            "select": float(select),
            "report": float(report),
            "fingerprint": _fingerprint(model_kwargs),
            "run_order": _run_order(data, es_path),
        }
        if predictions:
            row["predictions_path"] = find_predictions_csv(es_path)
        rows.append(row)
    return rows


def _val_selection(dataset: str, metric: str, target_split: str, axis: str,
                   predictions: bool = False) -> tuple[dict, dict]:
    """(val-best latest row per actual_n, latest target row per
    (actual_n, fingerprint)). Configured caps at or above the pool collapse
    to one actual_n, and the best is chosen across all their configs."""
    val_rows = _load_split(dataset, "validation", metric, axis=axis,
                           predictions=predictions)
    target_rows = (val_rows if target_split == "validation"
                   else _load_split(dataset, target_split, metric, axis=axis,
                                    predictions=predictions))
    best_per_n: dict[int, dict] = {}
    for r in _latest_cf_rows(val_rows).values():
        cur = best_per_n.get(r["actual_n"])
        if cur is None or r["select"] > cur["select"]:
            best_per_n[r["actual_n"]] = r
    return best_per_n, _latest_cf_rows(target_rows)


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
    """{actual_n: (report_value, is_fallback)}: the target-split value of
    the val-best configuration at each training size."""
    best_per_n, target_lookup = _val_selection(dataset, metric, target_split, axis)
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


# ---------------------------------------------------------------------------
# Paper-hero plot (Fig. 1).
# ---------------------------------------------------------------------------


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


def _families(datasets: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    return {f: [d for d in datasets if d[0].startswith(f + "_")]
            for f in ("amazon", "goodreads")}


def _output_groups(datasets: list[tuple[str, str]]) -> list[tuple[str, list[tuple[str, str]]]]:
    """(output dir, datasets) per figure: both families together first (the
    headline figure), then each family with at least two datasets."""
    families = _families(datasets)
    groups = []
    if families["amazon"] and families["goodreads"]:
        groups.append(("amazon_and_goodreads_all", datasets))
    groups += [(f"{f}_all", ds) for f, ds in families.items() if len(ds) >= 2]
    return groups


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


def _hero_legend_handles_combined() -> list:
    """Grey style legend of the direct-labeled hero figure: solid =
    Interactions, dashed = Text, thick = family mean, thin = per-dataset,
    star = crossover. The method glosses live in the in-plot labels."""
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


def _configure_log_x_axis(ax, all_xs: list[float], x_axis_mode: str) -> bool:
    """Log-x training-size axis shared by every panel; set the y-axis after
    it. Returns whether any x is within the axis bounds."""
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
    return bool(xs_filt)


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
    families = _families(datasets)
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
            _configure_log_x_axis(ax_i, all_xs, x_axis_mode)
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
        handles = _hero_legend_handles_combined()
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
    _configure_log_x_axis(ax, all_xs, x_axis_mode)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*_ylim_from(all_ys, metric))
    _draw_hero_curve_label(ax, agg[0], agg[1], active_families[0])
    handles = _hero_legend_handles_combined()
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

    for family_dir, ds_subset in _output_groups(datasets):
        for mode in x_axis_modes:
            out = (IMGS_DIR / family_dir / split
                   / f"cf_scaling_hero_x-{mode}_{_filename_metric_slug(metric)}")
            plot_paper_hero(ds_subset, metric, split, mode, out, cache)


# ---------------------------------------------------------------------------
# Per-user CF-vs-LLM win-rate (Fig. 4).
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


def _best_cf_paths_per_n(dataset: str, metric: str, target_split: str,
                         axis: str = "users") -> dict[int, Path]:
    """{actual_n: predictions CSV of the val-best configuration's target
    run}. Sizes without that run (a fallback, invalid per user) or its CSV
    are left out."""
    best_per_n, target_lookup = _val_selection(dataset, metric, target_split,
                                               axis, predictions=True)
    out: dict[int, Path] = {}
    for n, r in best_per_n.items():
        target_run = target_lookup.get((n, r["fingerprint"]))
        if target_run is not None and target_run["predictions_path"] is not None:
            out[n] = target_run["predictions_path"]
    return out


def _cf_paths(cache: dict, dataset: str, metric: str, split: str,
              mode: str) -> dict[int, Path]:
    """`_best_cf_paths_per_n`, cached per (dataset, mode): the selection
    does not depend on the plotted metric."""
    if (dataset, mode) not in cache:
        cache[(dataset, mode)] = _best_cf_paths_per_n(dataset, metric, split, axis=mode)
    return cache[(dataset, mode)]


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
    families = _families(datasets)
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
            paths = _cf_paths(cache, dataset_dir, metric, split, x_axis_mode)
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
            paths = _cf_paths(cache, dataset_dir, metric, split, x_axis_mode)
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
    if not _configure_log_x_axis(ax, all_xs, x_axis_mode):
        ax.text(0.5, 0.5, f"(no Interactions runs on axis={x_axis_mode})",
                transform=ax.transAxes, ha="center", va="center",
                color="grey", fontsize=12)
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

    for family_dir, ds_subset in _output_groups(datasets):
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
        paths = _cf_paths(cache, cf_tree, metric, split, x_axis_mode)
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
    _configure_log_x_axis(ax, all_xs, x_axis_mode)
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


# User-overridable x-axis bounds (set by --x-axis-min / --x-axis-max);
# None shows every value present in the data.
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


def _prefixed_label(dataset_dir: str, label: str) -> str:
    """`"AZ Movies & TV"` / `"GR Mystery"` etc. — short family tag for
    legends and heatmap row labels."""
    if dataset_dir.startswith("amazon_"):
        return f"AZ {label}"
    if dataset_dir.startswith("goodreads_"):
        return f"GR {label}"
    return label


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
    ap.add_argument("--paper-hero", action="store_true",
                    help="Produce the paper-style hero figure(s) under "
                         "imgs/<family>_all/<split>/cf_scaling_hero_x-<mode>_<metric>.{png,"
                         "pdf}. Two bold aggregated CF curves (Amazon, "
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
                         "produces one figure per mode. Output filenames "
                         "carry the mode (`_x-<mode>`).")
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
    ap.add_argument("--x-axis-min", type=float, default=None,
                    help="Clip the x-axis at this minimum n value. "
                         "Default: the lowest n present in the data.")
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
    if not (args.paper_hero or args.win_rate_grid or args.win_rate_grid_multi_model):
        ap.error("choose a figure: --paper-hero, --win-rate-grid or --win-rate-grid-multi-model")
    if args.win_rate_grid_multi_model and not args.model_tree:
        ap.error("--win-rate-grid-multi-model needs >= 1 --model-tree")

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

    if args.paper_hero:
        for split in args.splits:
            run_paper_hero(split, args.metric, datasets, modes)
    if args.win_rate_grid:
        for split in args.splits:
            run_winrate_grid(split, datasets, modes)
    if args.win_rate_grid_multi_model:
        entries = [tuple(e) for e in args.model_tree]
        global MULTI_MODEL_BASELINE_LABEL, MULTI_MODEL_EXTRAP_MAX_X
        MULTI_MODEL_BASELINE_LABEL = args.multi_model_baseline_label
        MULTI_MODEL_EXTRAP_MAX_X = args.multi_model_extrap_max_x
        for split in args.splits:
            run_winrate_grid_multi_model(split, entries, modes,
                                         args.multi_model_out_dir)


if __name__ == "__main__":
    main()
