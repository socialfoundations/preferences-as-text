#!/usr/bin/env python3
"""Tabulate the CF/gpt-5-LLM intersection point (in CF training interactions) of every active dataset, reporting
metric and selection metric, with a per-dataset and per-family appendix of the inputs of each crossing.

The crossings come from ``notebooks/plot_cf_scaling_curve.py`` (``_intersection_point``,
``_interpolate_intersection`` and its loaders); this script only loops over the metric grid and renders markdown.
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

import plot_cf_scaling_curve as pcsc  # noqa: E402
from llms_for_md.utils import user_wise_metrics as uwm  # noqa: E402
from llms_for_md.utils.user_wise_metrics import METRIC_DISPLAY_LABEL, SUPPORTED_METRICS  # noqa: E402

# The metric grid re-reads every eval_stats.json and sidecar of a results tree (about 2k per split) up to 20 times,
# which is slow on a cold disk: each file and recursive glob is read once. The loaders' results themselves are not
# cached, as they depend on the metric and pcsc._SELECTION_METRIC that change between passes.
_JSON: dict[str, object] = {}  # path -> parsed JSON, shared by both modules; the sidecar write drops its entry


def _cached_load(fh):
    path = getattr(fh, "name", None)
    if path is None:
        return json.load(fh)
    if (data := _JSON.get(path)) is None:
        data = _JSON[path] = json.load(fh)
    return data


@functools.lru_cache(maxsize=None)
def _cached_glob(pattern: str, recursive: bool) -> tuple[str, ...]:
    return tuple(glob.glob(pattern, recursive=recursive))


def _cache_plot_module_reads() -> None:
    """Route the json.load and glob.glob calls of plot_cf_scaling_curve through the caches."""
    pcsc.json = SimpleNamespace(load=_cached_load, JSONDecodeError=json.JSONDecodeError)
    pcsc._glob = SimpleNamespace(glob=lambda pattern, *, recursive=False: list(_cached_glob(pattern, recursive)))


def _cache_sidecar_reads() -> None:
    """Read the user_wise_metrics sidecars through the JSON cache; a sidecar write drops its entry."""
    load, write = uwm._load_sidecar, uwm._atomic_write_json

    def cached_load(path):
        if (data := _JSON.get(str(path))) is None:
            data = _JSON[str(path)] = load(path)
        return data

    def write_through(path, payload):
        _JSON.pop(str(path), None)
        write(path, payload)

    uwm._load_sidecar, uwm._atomic_write_json = cached_load, write_through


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
    """One row per family (Amazon, Goodreads) for a given (reporting, selection) pair: the hero plot's star marker,
    through the same calls as `_draw_hero_family_foreground` and `_draw_hero_avg_crossing_star`
    (`_curve_xy`, `_aggregate_curve`, `_interpolate_intersection`)."""
    pcsc._SELECTION_METRIC = selection_metric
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

        def n_at(i: int) -> int | None:
            return int(round(float(agg_xs[i]))) if len(agg_xs) else None

        inter = (pcsc._interpolate_intersection(agg_xs.tolist(), agg_ys.tolist(), mean_llm)
                 if len(agg_xs) >= 2 and mean_llm is not None else None)
        x_star, kind = inter if inter is not None else (None, None)
        rows.append({
            "family": family_key,
            "label": label,
            "llm": mean_llm,
            "cf_max": float(agg_ys.max()) if len(agg_ys) else None,
            "cf_max_n": n_at(int(np.argmax(agg_ys))) if len(agg_ys) else None,
            "agg_n_lo": n_at(0),
            "agg_n_hi": n_at(-1),
            "n_obs_max": n_at(-1),  # same field name as per-dataset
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


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(cells) + " |" for cells in [headers, ["---"] * len(headers), *rows])


def _render_main_table(selection_metric: str,
                       grid: dict[tuple[str, str], list[dict]],
                       family_grid: dict[tuple[str, str], list[dict]]
                       ) -> str:
    """Per-selection-metric table: rows = datasets (six individual + two bold family averages, the hero plot's star
    markers), cols = reporting metrics, cells = intersection n (``\\*``: extrapolated)."""
    labels = [label for _, label in pcsc.ALL_DATASETS] + [f"**{family[1]}**" for family in FAMILIES]
    rows = [grid[(m, selection_metric)] + family_grid[(m, selection_metric)] for m in REPORTING_METRICS]
    return _md_table(["Dataset"] + [METRIC_DISPLAY_LABEL[m] for m in REPORTING_METRICS],
                     [[label] + [_format_cell(column[i]) for column in rows] for i, label in enumerate(labels)])


def _render_detail(grid: dict[tuple[str, str], list[dict]], titles: list[str], headers: list[str], cells) -> str:
    """One table per entry `i` of `grid`'s lists (a dataset or a family), titled `titles[i]`: a row per (selection,
    reporting) metric pair with the metric labels, then `cells(row)`."""
    blocks: list[str] = []
    for i, title in enumerate(titles):
        lines = [[METRIC_DISPLAY_LABEL[sm], METRIC_DISPLAY_LABEL[rm], *cells(grid[(rm, sm)][i])]
                 for sm in SELECTION_METRICS for rm in REPORTING_METRICS]
        blocks += [title, _md_table(["Sel. metric", "Reporting metric", *headers], lines) + "\n"]
    return "\n".join(blocks)


def _crossing_cells(row: dict) -> list[str]:
    x_str = pcsc._format_n(int(round(row["x_star"]))) if row["x_star"] is not None else "—"
    return [x_str, row["kind"] or "—"]


def _dataset_cells(row: dict) -> list[str]:
    return [_format_val(row["llm"]), _format_val(row["cf_max"]), _format_n_or_dash(row["cf_max_n"]),
            _format_n_or_dash(row["n_obs_max"]), *_crossing_cells(row)]


def _family_cells(row: dict) -> list[str]:
    n_range = (f"{pcsc._format_n(row['agg_n_lo'])}–{pcsc._format_n(row['agg_n_hi'])}"
               if row["agg_n_lo"] and row["agg_n_hi"] else "—")
    return [_format_val(row["llm"]), _format_val(row["cf_max"]), _format_n_or_dash(row["cf_max_n"]), n_range,
            *_crossing_cells(row)]


def _render_appendix(grid: dict[tuple[str, str], list[dict]]) -> str:
    """Per-dataset inputs of each crossing: LLM target, CF max (and its n), max observed n, crossing and kind."""
    titles = [f"### {label} (`{dataset_dir}`)\n" for dataset_dir, label in pcsc.ALL_DATASETS]
    headers = ["LLM", "CF max", "CF max @ n", "Max obs. n", "Crossing n", "Kind"]
    return _render_detail(grid, titles, headers, _dataset_cells)


def _render_family_appendix(family_grid: dict[tuple[str, str], list[dict]]) -> str:
    """Per-family inputs of the hero-plot star markers: mean LLM, CF max of the aggregated curve (and its n), the
    aggregated n range (the common log-x window of the family's datasets), crossing and kind."""
    titles = [f"### {label} — averaged over: " + ", ".join(d[1] for d in ds_list) + "\n"
              for _, label, ds_list in FAMILIES]
    headers = ["Mean LLM", "Agg. CF max", "Agg. CF max @ n", "Agg. n range", "Crossing n", "Kind"]
    return _render_detail(family_grid, titles, headers, _family_cells)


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
    _cache_plot_module_reads()
    _cache_sidecar_reads()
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
