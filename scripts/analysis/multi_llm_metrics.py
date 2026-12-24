"""Multi-LLM comparison on Amazon Movies & TV: metrics of each component per profile and scoring LLM.

One grouped bar per (component, LLM): user-wise AUC, P@10 and NDCG@10 with 95% bootstrap CIs over users, computed
from the selected runs' ``*predictions*.csv``. The selected runs are read from the ``## Run Directories`` table of
each tree's ``all-selected-models*_sel-ndcg-at-10/SUMMARY.md`` (written by ``summarize_best_results.py``). Missing
runs are skipped with a message.

Usage (from the repository root):
    python scripts/analysis/multi_llm_metrics.py --split test
    python scripts/analysis/multi_llm_metrics.py --split validation
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llms_for_md.utils.user_wise_metrics import check_same_candidates, latest_predictions_csv, user_metric  # noqa: E402
import multi_llm_winrate_figures as W  # noqa: E402

V_1M = "all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10"
V_ALL = "all-selected-models_sel-ndcg-at-10"
V_FULL = "all-selected-models-cf-full-train_sel-ndcg-at-10"

# label -> (results tree, variant holding MLP / popularity / LLM / CF at 1M, variant holding the full-train CF).
# The CF and popularity runs come from the CF tree in `MODELS` of multi_llm_winrate_figures.py (the GPT-5-mini and
# GPT-6-luna trees hold the text model and the categorical MLP only); sharing them needs the same candidates (checked).
TREES = {
    "gpt-5": (W.PAPER_TREE, V_1M, V_FULL),
    "gpt-6.1-sol": (W.SOL_TREE, V_1M, V_ALL),
    "gpt-6-astra": ("amazon_Movies_TV_gpt-6-astra", V_1M, V_ALL),
    "Claude Opus 5.5": ("amazon_Movies_TV_claude-opus-5-5", V_1M, V_ALL),
    "gpt-5-mini": ("amazon_Movies_TV_gpt-5-mini", V_1M, V_ALL),
    "gpt-6-luna": ("amazon_Movies_TV_gpt-6-luna", V_1M, V_ALL),
}
# The validation side is shared by the trees of the newer LLMs, so the validation figure has two profile LLMs.
TREES_VALIDATION = {
    "gpt-5-mini": TREES["gpt-5"],
    "gpt-6-luna": TREES["gpt-6.1-sol"],
}
# (component label, SUMMARY.md model-row regex, which variant)
COMPONENTS = [
    ("LLM zero-shot", r"^LLM \(", "v1"),
    ("Categorical MLP", r"^Supervised Tabular \(interaction_mlp\)", "v1"),
    ("CF (1M interactions)", r"^Collaborative Filtering", "v1"),
    ("CF (10M interactions)", r"^Collaborative Filtering", "v2"),
    ("Popularity", r"^Popularity", "v1"),
]
METRICS = [("auc", "User-wise AUC", "auc"), ("p10", "Precision@10", "precision@10"), ("ndcg", "NDCG@10", "ndcg@10")]


def cf_tree_of(tree_name: str) -> str:
    """The tree with the CF and popularity runs used for `tree_name` (`MODELS` of multi_llm_winrate_figures.py)."""
    return next((cf for cf, llm, _ in W.MODELS.values() if llm == tree_name), tree_name)


def run_dirs_from_summary(variant_dir: Path, split: str) -> dict:
    """model-row label -> run dir basename (or None) from the SUMMARY.md run-directory table."""
    col = 1 if split == "validation" else 2
    out = {}
    text = (variant_dir / "SUMMARY.md").read_text()
    table = text.split("## Run Directories", 1)[1]
    for line in table.splitlines():
        if not line.startswith("| ") or line.startswith("| Model") or line.startswith("| ---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        run = cells[col].strip("`")
        out[cells[0].replace(" *", "").strip()] = None if run == "-" else run
    return out


def per_user(pred_csv: str) -> pd.DataFrame:
    df = pd.read_csv(pred_csv, usecols=["user_id", "label", "score"])
    rows = {}
    for u, g in df.groupby("user_id", sort=False):
        lab = g["label"].to_numpy(dtype=float)
        sc = g["score"].to_numpy(dtype=float)
        rows[u] = {k: user_metric(name, lab, sc) for k, _, name in METRICS}
    return pd.DataFrame.from_dict(rows, orient="index")


def boot_ci(x: np.ndarray, rng, B: int = 2000):
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def selected_runs(model: str, tree: str, cf_tree: str, split: str, v1: str, v2: str) -> list:
    """[(component, row label, run, predictions CSV, from the shared CF tree)] of one model's selected runs."""
    runs, tables = [], {}
    for comp, pat, vkey in COMPONENTS:
        source = cf_tree if comp.startswith("CF (") or comp == "Popularity" else tree
        variant = Path(source) / split / (v1 if vkey == "v1" else v2)
        if variant not in tables:
            summary = variant / "SUMMARY.md"
            tables[variant] = run_dirs_from_summary(variant, split) if summary.exists() else {}
        hits = [(k, r) for k, r in tables[variant].items() if re.match(pat, k) and r]
        if not hits:
            print(f"[skip] {model:16s} {comp:22s} no {split} run in {variant.name}")
            continue
        label, run = hits[0]
        preds = latest_predictions_csv(variant / run)
        if preds is None:
            print(f"[skip] {model:16s} {comp:22s} {run}: no matching predictions")
            continue
        runs.append((comp, label, run, preds, source != tree))
    own = [preds for _, _, _, preds, shared in runs if not shared]
    for _, _, _, preds, shared in runs:
        if shared and own:
            check_same_candidates(own[0], preds)  # shared CF and popularity runs need the same candidates
    return runs


def collect(split: str, rng, results_root: Path, multi_llm_root: Path) -> pd.DataFrame:
    rows = []
    trees = TREES if split == "test" else TREES_VALIDATION
    for model, (tree_name, v1, v2) in trees.items():
        tree = W.tree_path(tree_name, results_root, multi_llm_root)
        cf_tree = W.tree_path(cf_tree_of(tree_name), results_root, multi_llm_root)
        for comp, label, run, preds, _ in selected_runs(model, tree, cf_tree, split, v1, v2):
            pu = per_user(str(preds))
            row = dict(model=model, component=comp, row_label=label, run=run, n_users=len(pu))
            for k, _, _ in METRICS:
                x = pu[k].dropna().to_numpy()
                lo, hi = boot_ci(x, rng)
                row.update({k: x.mean(), f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(row)
            print(f"[ok]   {model:16s} {comp:22s} {label:22s} {run} n={len(pu)} "
                  f"auc={row['auc']:.4f} p10={row['p10']:.4f} ndcg={row['ndcg']:.4f}")
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, split: str, out_stem: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(df.model))
    comps = [c for c, _, _ in COMPONENTS if c in set(df.component)]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(5.2 * len(METRICS), 4.2), sharey=False)
    width = 0.8 / max(len(models), 1)
    for ax, (k, title, _) in zip(axes, METRICS):
        for j, m in enumerate(models):
            sub = df[df.model == m].set_index("component")
            xs, ys, err = [], [], [[], []]
            for i, c in enumerate(comps):
                if c not in sub.index:
                    continue
                r = sub.loc[c]
                xs.append(i + (j - (len(models) - 1) / 2) * width)
                ys.append(r[k])
                err[0].append(r[k] - r[f"{k}_lo"])
                err[1].append(r[f"{k}_hi"] - r[k])
            ax.bar(xs, ys, width=width * 0.95, yerr=err, capsize=2, label=m)
        ax.set_xticks(range(len(comps)))
        ax.set_xticklabels(comps, rotation=20, ha="right", fontsize=8)
        ax.set_title(title)
        lo = df[[k, f"{k}_lo"]].min().min()
        ax.set_ylim(max(0, lo - 0.05), min(1.0, df[f"{k}_hi"].max() + 0.03))
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(title="Profile / scoring model", fontsize=8, title_fontsize=8)
    fig.suptitle(f"Amazon Movies & TV, {split} split. 95% bootstrap intervals over users", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200)
    print(f"wrote {out_stem}.png/.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["test", "validation"], default="test")
    W.add_root_arguments(ap)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory (default: <multi-LLM results root>/multi_llm).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    results_root, multi_llm_root = W.resolve_roots(args)
    out_dir = args.out_dir or multi_llm_root / "multi_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = collect(args.split, np.random.default_rng(args.seed), results_root, multi_llm_root)
    stem = out_dir / f"multi_llm_movies_tv_{args.split}"
    df.to_csv(f"{stem}.csv", index=False)
    print(df[["model", "component", "n_users", "auc", "p10", "ndcg"]].round(4).to_string(index=False))
    if len(df):
        plot(df, args.split, stem)


if __name__ == "__main__":
    main()
