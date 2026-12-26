"""Multi-LLM comparison on Amazon Movies & TV: CF win-rate grids with one curve per LLM.

  * LLM figure:  CF against the text model of each LLM (GPT-5, GPT-6.1-sol, GPT-6-astra, Claude Opus 5.5,
    GPT-6-luna, GPT-5-mini). GPT-6-luna and GPT-5-mini have no CF sweep of their own and are paired with the CF
    sweep of the GPT-6.1-sol tree (same split; the plotter stops when a common user has other candidates).
  * MLP figure:  CF against the categorical MLP trained on each LLM's tags: the validation-selected MLP test run
    read from ``<tree>/test/all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10/SUMMARY.md``.

Both call ``notebooks/plot_cf_scaling_curve.py --win-rate-grid-multi-model``; curves whose runs do not exist are
skipped by the plotter with a message.

Each LLM has its own results tree, ``<root>/amazon_Movies_TV_<suffix>/``. The GPT-5 tree is looked up under
``--results-root`` and the other trees under ``--multi-llm-results-root`` (both default to
``$LLMS_FOR_MD_RESULTS_DIR``).

Usage (from the repository root):
    python scripts/analysis/multi_llm_winrate_figures.py [llm|mlp|both] [--out-dir DIR]
"""
import argparse
import subprocess
import sys
from pathlib import Path

from llms_for_md.pipeline import site_config
from llms_for_md.utils.user_wise_metrics import RUN_DIRECTORIES, summary_rows

REPO = Path(__file__).resolve().parents[2]

PY = sys.executable
V_1M = "all-selected-models-cf-train-interactions-1M_sel-ndcg-at-10"
PAPER_TREE = "amazon_Movies_TV_gpt-5"
SOL_TREE = "amazon_Movies_TV_gpt-6"
# label -> (tree with the CF sweep, tree with the LLM runs, LLM model name)
MODELS = {
    "GPT-5": (PAPER_TREE, PAPER_TREE, "azure/gpt-5"),
    "GPT-6.1-sol": (SOL_TREE, SOL_TREE, "bifrost/gpt-6.1-sol"),
    "GPT-6-astra": ("amazon_Movies_TV_gpt-6-astra", "amazon_Movies_TV_gpt-6-astra", "bifrost/gpt-6-astra"),
    "Claude Opus 5.5": ("amazon_Movies_TV_claude-opus-5-5", "amazon_Movies_TV_claude-opus-5-5",
                        "bifrost/claude-opus-5-5"),
    "GPT-6-luna": (SOL_TREE, "amazon_Movies_TV_gpt-6-luna", "bifrost/gpt-6-luna"),
    "GPT-5-mini": (SOL_TREE, "amazon_Movies_TV_gpt-5-mini", "bifrost/gpt-5-mini"),
}


def tree_path(tree: str, results_root: Path, multi_llm_results_root: Path) -> str:
    """Directory of a results tree: the GPT-5 tree under ``results_root``, the others under the multi-LLM root."""
    return str((results_root if tree == PAPER_TREE else multi_llm_results_root) / tree)


def llm_entries(results_root: Path, multi_llm_results_root: Path) -> dict[str, tuple[str, str, str]]:
    """label -> (CF tree, LLM tree, LLM model name), with tree directories resolved."""
    return {label: (tree_path(cf, results_root, multi_llm_results_root),
                    tree_path(llm, results_root, multi_llm_results_root), model)
            for label, (cf, llm, model) in MODELS.items()}


def mlp_trees(results_root: Path, multi_llm_results_root: Path) -> dict[str, tuple[str, str]]:
    """label -> (CF tree, tree holding that LLM's tag pipeline and MLP sweep). Trees without a selected MLP run
    are skipped by the caller."""
    return {label: (cf, tree) for label, (cf, tree, _) in llm_entries(results_root, multi_llm_results_root).items()}


def selected_mlp_run(tree: str) -> str | None:
    """Test run dir (via the selection directory) of the validation-selected MLP row in SUMMARY.md."""
    summary = Path(tree) / "test" / V_1M / "SUMMARY.md"
    if not summary.exists():
        return None
    run = next((row.get("Test") for row in summary_rows(summary, RUN_DIRECTORIES)
                if row["Model"].startswith("Supervised Tabular (interaction_mlp)")), None)
    return None if run is None else str(Path(tree) / "test" / V_1M / run)


def add_root_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-root", type=Path, default=None,
                        help="Root that holds the GPT-5 tree (default: $LLMS_FOR_MD_RESULTS_DIR).")
    parser.add_argument("--multi-llm-results-root", type=Path, default=None,
                        help="Root that holds the trees of the other LLMs (default: --results-root).")


def resolve_roots(args: argparse.Namespace) -> tuple[Path, Path]:
    """--results-root and --multi-llm-results-root as absolute paths: the plotter joins them to its own folders."""
    results_root = Path(args.results_root or site_config.results_dir()).expanduser().resolve()
    return results_root, Path(args.multi_llm_results_root or results_root).expanduser().resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", nargs="?", choices=["llm", "mlp", "both"], default="both")
    add_root_arguments(parser)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: <multi-LLM results root>/multi_llm).")
    args = parser.parse_args()
    results_root, multi_llm_root = resolve_roots(args)
    out_dir = str(Path(args.out_dir or multi_llm_root / "multi_llm").expanduser().resolve())  # the plotter runs in REPO
    base = [PY, str(REPO / "notebooks/plot_cf_scaling_curve.py"), "--win-rate-grid-multi-model", "--splits", "test",
            "--x-axis-mode", "interactions", "--selection-metric", "user_wise_ndcg_at_10",
            "--multi-model-out-dir", out_dir]
    if args.which in ("llm", "both"):
        cmd = list(base)
        for label, (cf, llm_tree, model) in llm_entries(results_root, multi_llm_root).items():
            cmd += ["--model-tree", cf, llm_tree, model, label]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=REPO)
    if args.which in ("mlp", "both"):
        cmd = list(base) + ["--multi-model-baseline-label", "Categorical"]
        for label, (cf, tree) in mlp_trees(results_root, multi_llm_root).items():
            run = selected_mlp_run(tree)
            if run is None:
                print(f"[skip] {label}: no selected interaction_mlp test run in {tree}")
                continue
            cmd += ["--model-tree", cf, tree, f"run:{run}", label]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=REPO)


if __name__ == "__main__":
    main()
