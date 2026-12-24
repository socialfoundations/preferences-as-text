"""Inputs and plotted data of the multi-LLM win-rate grids.

Resolves exactly the files ``multi_llm_winrate_figures.py`` reads (same selection code: it imports
``notebooks/plot_cf_scaling_curve.py``) and writes to the output directory:

  multi_llm_winrate_inputs.csv        one row per (figure, model, metric, role, n): the predictions CSV used, its
                                      path relative to its results root, size and md5
  multi_llm_winrate_curves.csv        the plotted win-rates: figure, model, metric, n_train_interactions, win_rate,
                                      n_users
  multi_llm_winrate_cf_sweeps.csv.gz  one row per CF eval_stats in every CF tree used (validation + test): config,
                                      actual_n and the four aggregate metrics, i.e. the complete input of the
                                      per-n validation selection

Results are only read: no metric cache is written into run directories.

Usage (from the repository root):
    python scripts/analysis/multi_llm_winrate_inputs.py [--results-root DIR] [--multi-llm-results-root DIR]
"""
import argparse
import functools
import glob
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SELECTION_METRIC = "user_wise_ndcg_at_10"
AXIS = "interactions"
SPLIT = "test"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_cf_scaling_curve as P  # noqa: E402
import multi_llm_winrate_figures as W  # noqa: E402
from llms_for_md.utils.user_wise_metrics import load_aggregate_metric  # noqa: E402

P._SELECTION_METRIC = SELECTION_METRIC
# read-only: the plotter's selection code would otherwise cache NDCG/MRR means into run dirs on a miss
P.load_aggregate_metric = functools.partial(load_aggregate_metric, write_cache=False)
METRICS = list(P._WINRATE_GRID_METRICS)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def figure_entries(results_root: Path, multi_llm_root: Path) -> dict[str, list[tuple[str, str, str, str]]]:
    """figure -> [(cf_tree, baseline_tree, baseline_spec, label)], as passed by the figure wrapper."""
    llm = [(cf, tree, model, label) for label, (cf, tree, model) in W.llm_entries(results_root, multi_llm_root).items()]
    mlp = []
    for label, (cf, tree) in W.mlp_trees(results_root, multi_llm_root).items():
        run = W.selected_mlp_run(tree)
        if run is not None:
            mlp.append((cf, tree, f"run:{run}", label))
    return {"vs-llm": llm, "vs-categorical": mlp}


def per_user_winrate(cf_csv: Path, base_csv: Path, metric: str) -> tuple[float, int]:
    a, b = P._paired_per_user(cf_csv, base_csv, metric)  # raises when the files score other candidates
    wr = float(((a > b) + 0.5 * (a == b)).mean()) if len(a) else float("nan")
    return wr, int(len(a))


def collect(entries: dict) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    rows, curves, cf_trees = [], [], set()
    # Mirrors `_draw_winrate_panel_multi_model`: the selected CF runs are cached per CF tree and computed with the
    # first panel's metric (selection itself always ranks by validation NDCG@10).
    cache: dict = {}
    for fig, ents in entries.items():
        for cf_tree, base_tree, spec, label in ents:
            cf_trees.add(cf_tree)
            for metric in METRICS:
                if cf_tree not in cache:
                    cache[cf_tree] = P._best_cf_paths_per_n(cf_tree, metric, SPLIT, axis=AXIS)
                paths = cache[cf_tree]
                base = P._multi_model_baseline_csv(base_tree, SPLIT, spec, metric)
                if not paths or base is None:
                    print(f"[skip] {fig} {label} {metric}: cf runs {len(paths)}, baseline {base}")
                    continue
                rows.append(dict(figure=fig, model=label, metric=metric, role="text", n_train_interactions="",
                                 tree=base_tree, path=str(base)))
                for n in sorted(paths):
                    rows.append(dict(figure=fig, model=label, metric=metric, role="cf", n_train_interactions=n,
                                     tree=cf_tree, path=str(paths[n])))
                    wr, nu = per_user_winrate(paths[n], base, metric)
                    assert abs(wr - P._winrate_pairwise(paths[n], base, metric)) < 1e-12 or np.isnan(wr)
                    curves.append(dict(figure=fig, model=label, metric=metric, n_train_interactions=n,
                                       win_rate=round(wr, 6), n_users=nu))
                print(f"[ok]   {fig:15s} {label:16s} {metric:24s} {len(paths)} CF points")
    return pd.DataFrame(rows), pd.DataFrame(curves), cf_trees


def relative_path(path: Path, roots: tuple[Path, ...]) -> str:
    """Keep local parent directories out of exported filenames."""
    for root in roots:
        if path.is_relative_to(root):
            return str(path.relative_to(root))
    return str(Path(*path.parts[-2:]))


def annotate(inputs: pd.DataFrame, roots: tuple[Path, ...]) -> pd.DataFrame:
    info = {}
    for p in inputs.path.unique():
        real = Path(p).resolve()
        info[p] = dict(real_path=relative_path(real, roots), size_bytes=real.stat().st_size, md5=md5(real))
    result = inputs.join(pd.DataFrame.from_dict(info, orient="index"), on="path")
    result["path"] = result.path.map(lambda p: relative_path(Path(p).absolute(), roots))
    result["tree"] = result.tree.map(lambda p: Path(p).name)
    return result


def cf_sweeps(cf_trees: set[str]) -> pd.DataFrame:
    rows = []
    for tree in sorted(cf_trees):
        for split in ("validation", "test"):
            seen = set()
            # glob.glob (not Path.glob) so symlinked run dirs are followed, exactly as the plotter's selection does
            pattern = str(Path(tree, split) / "**" / "*collaborative_filtering*eval_stats.json")
            for es in map(Path, sorted(glob.glob(pattern, recursive=True))):
                real = es.resolve()
                if real in seen:
                    continue
                seen.add(real)
                try:
                    data = json.loads(es.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                dd = data.get("data_details", {})
                mk = data.get("classifier_details", {}).get("model_kwargs", {})
                row = dict(tree=Path(tree).name, split=split, run=str(es.parent.relative_to(Path(tree, split))),
                           real_dir=relative_path(real.parent, (Path(tree).resolve().parent,)),
                           actual_n=P._resolve_actual_n(dd, AXIS), pool=P._compute_pool(dd),
                           fingerprint=P._fingerprint(mk), model_kwargs=json.dumps(mk, sort_keys=True))
                for m in METRICS:
                    row[m] = load_aggregate_metric(es, data, m, write_cache=False)
                rows.append(row)
            print(f"[sweep] {Path(tree).name:35s} {split:10s} {len(seen)} CF runs")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    W.add_root_arguments(ap)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory (default: <multi-LLM results root>/multi_llm).")
    args = ap.parse_args()
    results_root, multi_llm_root = W.resolve_roots(args)
    out_dir = args.out_dir or multi_llm_root / "multi_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs, curves, cf_trees = collect(figure_entries(results_root, multi_llm_root))
    inputs = annotate(inputs, (results_root.resolve(), multi_llm_root.resolve()))
    inputs.to_csv(out_dir / "multi_llm_winrate_inputs.csv", index=False)
    curves.to_csv(out_dir / "multi_llm_winrate_curves.csv", index=False)
    uniq = inputs.drop_duplicates("real_path")
    print(f"inputs: {len(uniq)} distinct files, {uniq.real_path.map(os.path.dirname).nunique()} run dirs")
    sweeps = cf_sweeps(cf_trees)
    with gzip.open(out_dir / "multi_llm_winrate_cf_sweeps.csv.gz", "wt", compresslevel=9) as fh:
        sweeps.to_csv(fh, index=False)
    print(f"wrote {out_dir}/multi_llm_winrate_{{inputs,curves}}.csv and "
          f"multi_llm_winrate_cf_sweeps.csv.gz ({len(sweeps)} CF runs)")


if __name__ == "__main__":
    main()
