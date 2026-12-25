#!/usr/bin/env python3
"""Compute and tabulate the CF↔gpt-5-LLM intersection point (in number
of CF training interactions) for every active dataset, reporting metric,
and selection metric.

The intersection logic itself is **not reimplemented here** — the script
reuses ``_intersection_point`` / ``_interpolate_intersection`` and the
data loaders from ``notebooks/plot_cf_scaling_curve.py`` verbatim. The
only new logic is the iteration over the (reporting_metric,
selection_metric) grid and the markdown rendering.

Output: a markdown file with one table per selection metric, plus a
per-dataset appendix listing the gpt-5 LLM target value and the CF max
observed so a reader can sanity-check each crossing.
"""
from __future__ import annotations

import argparse
import json as _real_json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

import plot_cf_scaling_curve as pcsc  # noqa: E402
from llms_for_md.utils.user_wise_metrics import (  # noqa: E402
    METRIC_DISPLAY_LABEL,
    SUPPORTED_METRICS,
)


# We loop over the 5×2 reporting × selection-metric grid, which means each
# eval_stats.json under results/<dataset>/<split>/ is re-globbed and
# re-parsed up to ~20 times by ``_load_split`` (and again separately by
# ``_load_llm_test_auc``). On disks with ~2k CF eval files per
# dataset/split that's prohibitively slow. Intercept ``json.load`` inside
# the plotting module with a path-keyed cache so each file is parsed at
# most once. (We deliberately do not cache ``_load_split``'s return value
# itself — its rows already encode the active metric and
# ``_SELECTION_METRIC``, both of which we mutate between passes.)
class _CachedJsonProxy:
    """Drop-in replacement for ``json`` for the few attributes
    ``pcsc`` and ``user_wise_metrics`` touch (``load``, ``dump``,
    ``JSONDecodeError``)."""

    JSONDecodeError = _real_json.JSONDecodeError

    def __init__(self) -> None:
        self._cache: dict[str, object] = {}

    def load(self, fh):
        # Plotting code only ever calls ``json.load(fh)`` on a real file
        # handle whose ``.name`` is the absolute path — safe to key on.
        path = getattr(fh, "name", None)
        if path is None:
            return _real_json.load(fh)
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        data = _real_json.load(fh)
        self._cache[path] = data
        return data

    def dump(self, payload, fh):
        # Sidecar writes from ``_atomic_write_json`` go through here.
        # Write-through to the on-disk JSON and invalidate the cache for
        # this path (the temp/final paths differ; clearing the temp one
        # is harmless and the final-path entry is refreshed on the next
        # read).
        path = getattr(fh, "name", None)
        if path is not None:
            self._cache.pop(path, None)
        _real_json.dump(payload, fh)


# Also cache the glob walks themselves. ``_load_split`` /
# ``_load_llm_test_auc`` re-enumerate the same
# ``results/<dataset>/<split>/**`` trees on every (reporting × selection)
# pass; with ~2k matching files per dataset/split tree the recursive
# enumeration alone dominates wall-clock when the page cache is cold.
class _CachedGlobProxy:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, bool], list[str]] = {}

    def glob(self, pattern: str, *, recursive: bool = False) -> list[str]:
        key = (pattern, recursive)
        hit = self._cache.get(key)
        if hit is not None:
            return list(hit)
        import glob as _real_glob
        out = _real_glob.glob(pattern, recursive=recursive)
        self._cache[key] = out
        return list(out)


pcsc._glob = _CachedGlobProxy()

_JSON_PROXY = _CachedJsonProxy()
pcsc.json = _JSON_PROXY
# load_aggregate_metric → _load_sidecar also calls ``json.load(fh)``
# (`llms_for_md/utils/user_wise_metrics.py`) for every NDCG@10 / MRR
# / R@10 lookup, so the per-file sidecar would otherwise be re-parsed
# 10× across our (reporting × selection) grid. Share the same cache.
from llms_for_md.utils import user_wise_metrics as _uwm  # noqa: E402
_uwm.json = _JSON_PROXY

REPORTING_METRICS: tuple[str, ...] = SUPPORTED_METRICS
SELECTION_METRICS: tuple[str, ...] = (
    "user_wise_auc",
    "user_wise_ndcg_at_10",
)
DEFAULT_OUTPUT = (REPO_ROOT / "docs"
                  / "CF-LLM_n-train-interactions_intersection-points.md")

# Family aggregates correspond to the bold star markers on
# notebooks/plot_cf_scaling_curve.py hero plots: per-family CF curves are
# averaged on a common log-x grid (`_aggregate_curve`) and the mean LLM
# value is the arithmetic mean of the three per-dataset gpt-5 LLM
# values, matching `_draw_hero_family_foreground` /
# `_draw_hero_avg_crossing_star`.
FAMILIES: tuple[tuple[str, str, list[tuple[str, str]]], ...] = (
    ("amazon", "Amazon (avg)", pcsc.AMAZON_DATASETS),
    ("goodreads", "Goodreads (avg)", pcsc.GOODREADS_DATASETS),
)


def _compute_combo(reporting_metric: str, selection_metric: str
                   ) -> list[dict]:
    """One row per dataset for a given (reporting, selection) pair.

    Mutates ``plot_cf_scaling_curve._SELECTION_METRIC`` exactly as that
    module's own ``main()`` does — all downstream loaders read from it.
    """
    pcsc._SELECTION_METRIC = selection_metric
    rows: list[dict] = []
    for dataset_dir, label in pcsc.ALL_DATASETS:
        llm = pcsc._load_llm_test_auc(dataset_dir, reporting_metric)
        data = pcsc._best_by_val(
            dataset_dir, reporting_metric,
            target_split="test", axis="interactions")
        # Exclude val-fallback points when any real test points exist,
        # else fall back to the pooled view.
        real = [(n, v) for n, (v, is_fb) in data.items() if not is_fb]
        pool = [(n, v) for n, (v, _) in data.items()]
        items = sorted(real if real else pool)
        ns = [n for n, _ in items]
        vals = [v for _, v in items]
        cf_max = max(vals) if vals else None
        cf_max_n = ns[max(range(len(vals)), key=vals.__getitem__)] if vals else None
        n_obs_max = max(ns) if ns else None
        result = pcsc._intersection_point(data, llm)  # authoritative call
        if result is None:
            x_star, kind = None, None
        else:
            x_star, _, kind = result
        rows.append({
            "dataset_dir": dataset_dir,
            "label": label,
            "llm": llm,
            "cf_max": cf_max,
            "cf_max_n": cf_max_n,
            "n_obs_max": n_obs_max,
            "x_star": x_star,
            "kind": kind,
        })
    return rows


def _compute_family_combo(reporting_metric: str, selection_metric: str
                          ) -> list[dict]:
    """One row per family (Amazon, Goodreads) for a given (reporting,
    selection) pair, mirroring the hero plot's star marker.

    Reuses the plotting module's `_curve_xy`, `_aggregate_curve`, and
    `_interpolate_intersection` verbatim — same call chain as
    `_draw_hero_family_foreground` + `_draw_hero_avg_crossing_star`
    (notebooks/plot_cf_scaling_curve.py)."""
    pcsc._SELECTION_METRIC = selection_metric
    import numpy as np
    rows: list[dict] = []
    for family_key, label, ds_list in FAMILIES:
        family_curves: list[tuple] = []
        family_llms: list[float] = []
        contributing_datasets: list[str] = []
        for dataset_dir, _label in ds_list:
            data = pcsc._best_by_val(
                dataset_dir, reporting_metric,
                target_split="test", axis="interactions")
            xs, ys = pcsc._curve_xy(data)  # same filter the hero uses
            if len(xs) >= 2:
                family_curves.append((xs, ys))
                contributing_datasets.append(dataset_dir)
            llm = pcsc._load_llm_test_auc(dataset_dir, reporting_metric)
            if llm is not None:
                family_llms.append(float(llm))
        agg_xs, agg_ys = pcsc._aggregate_curve(family_curves)
        mean_llm = float(np.mean(family_llms)) if family_llms else None
        cf_max = float(agg_ys.max()) if len(agg_ys) else None
        cf_max_n = (int(round(float(agg_xs[int(np.argmax(agg_ys))])))
                    if len(agg_ys) else None)
        agg_n_lo = (int(round(float(agg_xs[0]))) if len(agg_xs)
                    else None)
        agg_n_hi = (int(round(float(agg_xs[-1]))) if len(agg_xs)
                    else None)
        # _draw_hero_avg_crossing_star calls _interpolate_intersection
        # directly with the aggregated grid (line 1179). Mirror that.
        x_star: float | None
        kind: str | None
        if len(agg_xs) < 2 or mean_llm is None:
            x_star, kind = None, None
        else:
            inter = pcsc._interpolate_intersection(
                agg_xs.tolist(), agg_ys.tolist(), mean_llm)
            if inter is None:
                x_star, kind = None, None
            else:
                x_star, kind = inter
        rows.append({
            "family": family_key,
            "label": label,
            "llm": mean_llm,
            "cf_max": cf_max,
            "cf_max_n": cf_max_n,
            "agg_n_lo": agg_n_lo,
            "agg_n_hi": agg_n_hi,
            "n_obs_max": agg_n_hi,  # same field name as per-dataset
            "x_star": x_star,
            "kind": kind,
            "n_curves": len(family_curves),
            "contributing_datasets": contributing_datasets,
        })
    return rows


def _format_cell(row: dict) -> str:
    """Cell text for the main per-selection-metric table."""
    if row["llm"] is None:
        return "no LLM"
    if not row["n_obs_max"]:
        return "no CF runs"
    if row["x_star"] is None:
        return "n/a"
    n_fmt = pcsc._format_n(int(round(row["x_star"])))
    if row["kind"] == "extrapolated":
        return f"{n_fmt}\\*"
    return n_fmt


def _format_n_or_dash(n: int | None) -> str:
    return pcsc._format_n(int(n)) if n is not None else "—"


def _format_val(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "—"


def _render_main_table(selection_metric: str,
                       grid: dict[tuple[str, str], list[dict]],
                       family_grid: dict[tuple[str, str], list[dict]]
                       ) -> str:
    """Per-selection-metric table: rows = datasets (six individual + two
    family averages matching the hero plot's star markers), cols =
    reporting metrics, cells = intersection n (with ``\\*`` marking
    extrapolation)."""
    headers = ["Dataset"] + [METRIC_DISPLAY_LABEL[m]
                             for m in REPORTING_METRICS]
    sep = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(sep) + " |"]
    n_datasets = len(pcsc.ALL_DATASETS)
    for i in range(n_datasets):
        label = pcsc.ALL_DATASETS[i][1]
        cells = [label]
        for m in REPORTING_METRICS:
            row = grid[(m, selection_metric)][i]
            cells.append(_format_cell(row))
        lines.append("| " + " | ".join(cells) + " |")
    # Family averages — bolded to read as a summary row.
    for i in range(len(FAMILIES)):
        family_label = FAMILIES[i][1]
        cells = [f"**{family_label}**"]
        for m in REPORTING_METRICS:
            row = family_grid[(m, selection_metric)][i]
            cells.append(_format_cell(row))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _render_family_appendix(family_grid: dict[tuple[str, str], list[dict]]
                            ) -> str:
    """Per-family detail tables for the hero-plot star markers. For each
    family, enumerate every (selection, reporting) combo with: mean LLM
    (across the family's three per-dataset gpt-5 values), CF max on the
    aggregated curve, n at that max, the aggregated x-range (limited to
    the common log-x window across the three datasets), the crossing n,
    and its kind. Lets a reader sanity-check the bold star markers
    against the hero plot."""
    blocks: list[str] = []
    for i in range(len(FAMILIES)):
        family_key, label, ds_list = FAMILIES[i]
        blocks.append(f"### {label} — averaged over: "
                      + ", ".join(d[1] for d in ds_list) + "\n")
        headers = ["Sel. metric", "Reporting metric", "Mean LLM",
                   "Agg. CF max", "Agg. CF max @ n", "Agg. n range",
                   "Crossing n", "Kind"]
        sep = ["---"] * len(headers)
        lines = ["| " + " | ".join(headers) + " |",
                 "| " + " | ".join(sep) + " |"]
        for sm in SELECTION_METRICS:
            for rm in REPORTING_METRICS:
                row = family_grid[(rm, sm)][i]
                x_str = (pcsc._format_n(int(round(row["x_star"])))
                         if row["x_star"] is not None else "—")
                n_range = (f"{pcsc._format_n(row['agg_n_lo'])}–"
                           f"{pcsc._format_n(row['agg_n_hi'])}"
                           if row["agg_n_lo"] and row["agg_n_hi"]
                           else "—")
                lines.append("| " + " | ".join([
                    METRIC_DISPLAY_LABEL[sm],
                    METRIC_DISPLAY_LABEL[rm],
                    _format_val(row["llm"]),
                    _format_val(row["cf_max"]),
                    _format_n_or_dash(row["cf_max_n"]),
                    n_range,
                    x_str,
                    row["kind"] or "—",
                ]) + " |")
        blocks.append("\n".join(lines) + "\n")
    return "\n".join(blocks)


def _render_appendix(grid: dict[tuple[str, str], list[dict]]) -> str:
    """Per-dataset detail tables: for each (reporting, selection) combo,
    show LLM target, CF max (and the n at which it occurs), max observed
    n, and the crossing x* with its kind. Lets a reader sanity-check the
    main table cells."""
    blocks: list[str] = []
    n_datasets = len(pcsc.ALL_DATASETS)
    for i in range(n_datasets):
        dataset_dir, label = pcsc.ALL_DATASETS[i]
        blocks.append(f"### {label} (`{dataset_dir}`)\n")
        headers = ["Sel. metric", "Reporting metric", "LLM",
                   "CF max", "CF max @ n", "Max obs. n",
                   "Crossing n", "Kind"]
        sep = ["---"] * len(headers)
        lines = ["| " + " | ".join(headers) + " |",
                 "| " + " | ".join(sep) + " |"]
        for sm in SELECTION_METRICS:
            for rm in REPORTING_METRICS:
                row = grid[(rm, sm)][i]
                x_str = (pcsc._format_n(int(round(row["x_star"])))
                         if row["x_star"] is not None else "—")
                lines.append("| " + " | ".join([
                    METRIC_DISPLAY_LABEL[sm],
                    METRIC_DISPLAY_LABEL[rm],
                    _format_val(row["llm"]),
                    _format_val(row["cf_max"]),
                    _format_n_or_dash(row["cf_max_n"]),
                    _format_n_or_dash(row["n_obs_max"]),
                    x_str,
                    row["kind"] or "—",
                ]) + " |")
        blocks.append("\n".join(lines) + "\n")
    return "\n".join(blocks)


def _render_document(grid: dict[tuple[str, str], list[dict]],
                     family_grid: dict[tuple[str, str], list[dict]]
                     ) -> str:
    preamble = (
        "# CF ↔ gpt-5 LLM intersection points "
        "(number of CF train interactions)\n\n"
        "For each of the six active datasets, this document reports the "
        "number of CF training interactions at which the val-best "
        "Collaborative Filtering configuration matches the gpt-5 LLM on "
        "the **test** split, for every combination of:\n\n"
        f"- **Reporting metric** ({len(REPORTING_METRICS)}): "
        + ", ".join(METRIC_DISPLAY_LABEL[m] for m in REPORTING_METRICS)
        + "\n"
        f"- **Selection metric** ({len(SELECTION_METRICS)}): "
        + ", ".join(METRIC_DISPLAY_LABEL[m] for m in SELECTION_METRICS)
        + "\n\n"
        "Crossings are computed by `_intersection_point` in "
        "`notebooks/plot_cf_scaling_curve.py` via piecewise-linear "
        "interpolation in log-n space across the val-best CF runs (val-"
        "fallback points are excluded when any real test point exists).\n\n"
        "The two bold rows at the bottom of each table — **Amazon "
        "(avg)** and **Goodreads (avg)** — match the bold star markers "
        "on the hero plots: per-family CF curves are averaged on a "
        "common log-x grid (`_aggregate_curve`, restricted to the "
        "x-range where all three datasets have data) and the mean LLM "
        "value is the arithmetic mean of the three per-dataset gpt-5 "
        "values. The crossing is then interpolated/extrapolated on the "
        "aggregated curve — not an average of the three per-dataset "
        "crossings.\n\n"
        "**Cell-marker key:**\n"
        "- `45K` / `2.3M` — *interpolated*: the observed CF curve crosses "
        "the LLM target between two measured anchors.\n"
        "- `45K*` — *extrapolated*: the observed CF curve maxes below the "
        "LLM target; the value is the log-n projection of the final "
        "observed segment.\n"
        "- `n/a` — extrapolation undefined (last observed segment is flat "
        "or decreasing).\n"
        "- `no LLM` / `no CF runs` — required input missing.\n\n"
        "Numbers use the same `_format_n` formatter as the plotting "
        "script's axis ticks.\n"
    )
    body = [preamble]
    for sm in SELECTION_METRICS:
        body.append(f"\n## Selection metric: {METRIC_DISPLAY_LABEL[sm]} "
                    f"(`{sm}`)\n")
        body.append(_render_main_table(sm, grid, family_grid) + "\n")
    body.append("\n---\n\n## Appendix: per-dataset detail\n\n"
                "For each dataset, the rows enumerate every "
                "(selection metric, reporting metric) combo and show "
                "the inputs to the crossing computation: the gpt-5 LLM "
                "test value being targeted, the CF maximum observed on "
                "test, the n at which that max occurs, the largest n "
                "with a CF run, and the resulting crossing n with its "
                "kind.\n")
    body.append(_render_appendix(grid))
    body.append("\n## Appendix: per-family detail (hero-plot star "
                "markers)\n\n"
                "Inputs feeding the **Amazon (avg)** / **Goodreads "
                "(avg)** rows. The aggregated x-range is the common "
                "log-x window across the three datasets (no "
                "extrapolation into a region only some datasets cover) "
                "— this matches `_aggregate_curve` in the plotting "
                "module.\n")
    body.append(_render_family_appendix(family_grid))
    return "\n".join(body).rstrip() + "\n"


def _print_stdout_summary(grid: dict[tuple[str, str], list[dict]],
                          family_grid: dict[tuple[str, str], list[dict]]
                          ) -> None:
    """Echo the per-selection-metric tables to stdout for quick eyeballing."""
    for sm in SELECTION_METRICS:
        print(f"\n## Selection metric: {METRIC_DISPLAY_LABEL[sm]}")
        print(_render_main_table(sm, grid, family_grid))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=("Tabulate CF↔gpt-5 intersection points (in n of CF "
                     "train interactions, test split) across reporting × "
                     "selection metrics."))
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                    help=("Output markdown path. Default: "
                          f"{DEFAULT_OUTPUT.relative_to(REPO_ROOT)}"))
    ap.add_argument("--results-root", type=Path, default=None,
                    help="Results base dir (default: the repo's results/).")
    ap.add_argument("--model-suffix", default="gpt-5",
                    help="Dataset-dir suffix (default: gpt-5). E.g. gpt-6.")
    ap.add_argument("--llm-test-model", default=None,
                    help=("LLM model_name the CF curve is intersected with "
                          f"(default: {pcsc.LLM_TEST_MODEL}). E.g. "
                          "bifrost/gpt-6.1-sol."))
    args = ap.parse_args()
    pcsc.configure_layout(results_root=args.results_root,
                          model_suffix=args.model_suffix,
                          llm_test_model=args.llm_test_model)

    grid: dict[tuple[str, str], list[dict]] = {}
    family_grid: dict[tuple[str, str], list[dict]] = {}
    for sm in SELECTION_METRICS:
        for rm in REPORTING_METRICS:
            print(f"  computing report={rm} select={sm} ...",
                  flush=True)
            grid[(rm, sm)] = _compute_combo(rm, sm)
            family_grid[(rm, sm)] = _compute_family_combo(rm, sm)

    _print_stdout_summary(grid, family_grid)
    doc = _render_document(grid, family_grid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(doc)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
