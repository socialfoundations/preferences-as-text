"""Plot validation popularity, Movies & TV win rates, and the CF sweep for the SI."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

import plot_cf_scaling_curve as scaling
from llms_for_md.utils.user_wise_metrics import load_aggregate_metric, metric_display_label


AMAZON_DATASETS = [
    ("amazon_Toys_Games_gpt-5", "AZ Toys&Games"),
    ("amazon_Movies_TV_gpt-5", "AZ Movies&TV"),
    ("amazon_Digital_Music_gpt-5", "AZ Music"),
]
GOODREADS_DATASETS = [
    ("goodreads_history-and-biography_gpt-5", "GR History"),
    ("goodreads_fantasy-and-paranormal_gpt-5", "GR Fantasy"),
    ("goodreads_mystery-thriller-crime_gpt-5", "GR Thriller"),
]
ALL_DATASETS = AMAZON_DATASETS + GOODREADS_DATASETS

# CF grid axes (verified complete in results for the 10M-cap population).
CF_FACTORS = [10, 25, 50, 100, 250, 500, 1000]
CF_ALPHAS = [0.4, 1.0, 4.0, 10.0, 40.0, 100.0, 400.0, 1000.0, 4000.0,
             10000.0, 40000.0]
CF_INTERACTIONS_CAP = 10_000_000

NAN_CELL_COLOR = "#EEEEEE"


def load_cf_grid(results: Path, dataset: str) -> np.ndarray:
    """Maximum validation NDCG@10 over regularization at each grid point."""
    matrix = np.full((len(CF_FACTORS), len(CF_ALPHAS)), np.nan)
    for path in (results / dataset / "validation").rglob("*collaborative_filtering*eval_stats.json"):
        if "all-selected-models" in str(path.relative_to(results)):
            continue
        data = json.loads(path.read_text())
        dd = data["data_details"]
        if dd.get("n_train_interactions") != CF_INTERACTIONS_CAP or dd.get("n_train_users") is not None:
            continue
        model = data["classifier_details"]["model_kwargs"]
        i = CF_FACTORS.index(model["factors"])
        j = CF_ALPHAS.index(float(model["alpha"]))
        value = load_aggregate_metric(path, data, "user_wise_ndcg_at_10", write_cache=False)
        if value is None:
            raise ValueError(f"Missing NDCG@10 for {path}")
        matrix[i, j] = np.fmax(matrix[i, j], value)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Incomplete 10M validation grid for {dataset}")
    return matrix


def _make_cmap():
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color=NAN_CELL_COLOR)
    return cmap


def _make_norm(*matrices: np.ndarray) -> mcolors.Normalize:
    """Shared Normalize over the union of finite values in *matrices*."""
    values = np.concatenate([m.ravel() for m in matrices])
    vmin, vmax = np.nanmin(values), np.nanmax(values)
    if vmax - vmin < 1e-12:  # degenerate range: avoid div-by-zero in norm
        vmin, vmax = vmin - 1e-6, vmax + 1e-6
    return mcolors.Normalize(vmin=vmin, vmax=vmax)


def _annotate_cells(ax, matrix: np.ndarray, norm: mcolors.Normalize,
                    fontsize: float) -> None:
    """Cell-value annotations (".482" style); black text on bright viridis
    cells, white on dark; the argmax cell is bold (paired with the
    _mark_best outline)."""
    best = (np.unravel_index(np.nanargmax(matrix), matrix.shape)
            if not np.all(np.isnan(matrix)) else None)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if np.isnan(v):
                continue
            color = "black" if norm(v) >= 0.55 else "white"
            weight = "bold" if best == (i, j) else "normal"
            ax.text(j, i, f"{v:.3f}"[1:], ha="center", va="center",
                    color=color, fontsize=fontsize, fontweight=weight)


def _mark_best(ax, matrix: np.ndarray) -> None:
    """Crimson box around the argmax cell."""
    if np.all(np.isnan(matrix)):
        return
    i, j = np.unravel_index(np.nanargmax(matrix), matrix.shape)
    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                           edgecolor="crimson", linewidth=2.2, zorder=5))


def _draw_heatmap(ax, matrix: np.ndarray, xticklabels: list[str],
                  yticklabels: list[str], norm: mcolors.Normalize, cmap,
                  annot_fontsize: float = 8.0, tick_fontsize: float = 9.0):
    """imshow heatmap following plot_cf_scaling_curve.py:plot_winrate_heatmap
    conventions (no gridlines, grey NaN cells, length-0 ticks).
    ``origin="lower"`` so y-axis values ascend bottom-to-top."""
    im = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap,
                   norm=norm, origin="lower")
    ax.grid(False)
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(xticklabels, fontsize=tick_fontsize)
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(yticklabels, fontsize=tick_fontsize)
    ax.tick_params(axis="both", which="both", length=0)
    _annotate_cells(ax, matrix, norm, annot_fontsize)
    _mark_best(ax, matrix)
    return im


def _save(fig, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = out_base.with_suffix(f".{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved {out_path}")


# ── Figures ──────────────────────────────────────────────────────────────────

def plot_cf_figure(grids: dict[str, np.ndarray], metric: str,
                   out_base: Path) -> None:
    """2x3 grid of factors x alpha heatmaps, one per dataset, per-panel
    color normalization (NDCG ranges differ a lot across datasets)."""
    cmap = _make_cmap()
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 7.2))
    for idx, (dataset, label) in enumerate(ALL_DATASETS):
        ax = axes[idx // 3, idx % 3]
        matrix = grids[dataset]
        norm = _make_norm(matrix)
        im = _draw_heatmap(ax, matrix,
                           [_format_compact(a) for a in CF_ALPHAS],
                           [_format_compact(f) for f in CF_FACTORS],
                           norm, cmap)
        ax.set_title(label)
        if idx // 3 == 1:
            ax.set_xlabel(r"Confidence weight $\alpha$")
        if idx % 3 == 0:
            ax.set_ylabel("Factors")
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label(metric_display_label(metric), fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        cbar.outline.set_visible(False)
    fig.tight_layout()
    _save(fig, out_base)
    plt.close(fig)


FAMILY_COLORS = {
    "amazon": sns.color_palette("Blues", n_colors=9)[8],
    "goodreads": sns.color_palette("Oranges", n_colors=9)[8],
}

# Per-panel y-limit padding (lo_factor, hi_factor) on the log popularity axis.
DEFAULT_YLIM_PAD = (0.8, 1.25)
# AZ Music and AZ Movies&TV span only ~1.3-1.4x within the plotted x-range;
# the default padding flattens their lines into the middle of the panel, so
# zoom in tighter (Movies&TV slightly less so).
YLIM_PAD_OVERRIDES = {
    "AZ Music": (0.93, 1.07),
    "AZ Movies&TV": (0.9, 1.1),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _panel_xlim(ma_pos: pd.DataFrame, max_x: int) -> tuple[float, float]:
    """Start at the minimum eligible profile length and cap the right tail."""
    p98 = ma_pos["num_profile_interactions"].quantile(0.98)
    return 5, min(max(p98, 20), max_x)


def _format_compact(v: float, _pos=None) -> str:
    """Compact tick label (mirrors _format_n in notebooks/plot_cf_scaling_curve.py)."""
    if v >= 1000:
        return f"{v / 1000:g}K"
    return f"{v:g}"


def _nice_log_yticks(lo: float, hi: float) -> list[float]:
    """Up to 4 round tick values inside [lo, hi] for a sub-decade log axis.

    The default LogFormatter labels minor ticks as wide ``n x 10^k`` mathtext
    when the range spans less than a decade, which collides with the
    neighboring panel; explicit round ticks with compact labels stay narrow."""
    mantissas = (1, 1.5, 2, 3, 4, 5, 6, 8)
    if hi / lo < 2:  # zoomed-in panel: finer grid so it still gets 3-4 ticks
        mantissas = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8)
    e_lo = math.floor(math.log10(lo))
    e_hi = math.ceil(math.log10(hi))
    cands = [m * 10 ** e for e in range(e_lo, e_hi + 1) for m in mantissas]
    cands = [v for v in cands if lo <= v <= hi]
    if len(cands) <= 4:
        return cands
    idx = np.linspace(0, len(cands) - 1, 4).round().astype(int)
    return sorted({cands[i] for i in idx})


def _nice_xticks(cap: int) -> list[int] | None:
    """Evenly spaced ticks ending exactly at *cap* (else None → auto).

    The 0-tick is dropped (x starts at 5; an out-of-range tick would also
    silently expand the just-set x-limits back to 0), so panels show 3-5
    labeled ticks with the right edge always labeled
    (40/50/60/75/80/100 → steps 10/10/20/25/20/25)."""
    for lo_n, hi_n in ((3, 5), (2, 4)):
        for step in (25, 20, 10, 5):
            if cap % step == 0 and lo_n <= cap // step <= hi_n:
                return list(range(step, cap + 1, step))
    return None


def _visible(ma_pos: pd.DataFrame, max_x: int) -> pd.DataFrame:
    """Rows within the panel's x-limits (used for y-limit computation)."""
    _, x_hi = _panel_xlim(ma_pos, max_x)
    return ma_pos[ma_pos["num_profile_interactions"] <= x_hi]


def _popularity_ylim(ma_pos: pd.DataFrame, y_col: str, max_x: int,
                     pad: tuple[float, float] = DEFAULT_YLIM_PAD) -> tuple[float, float]:
    """Per-panel log-scale y-limits, padded to show the within-dataset spread."""
    vals = _visible(ma_pos, max_x)[y_col].dropna()
    return float(vals.min()) * pad[0], float(vals.max()) * pad[1]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_combined_positive(path: Path, output_dir: Path):
    """Smooth mean popularity over a dense grid of validation profile lengths."""
    max_x = 40
    y_col = "avg_popularity_ma"
    # The written digits exactly: pandas 3 reads them so by default and deprecates float_precision.
    exact = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    bins = pd.read_csv(path, **exact)

    fig, axes = plt.subplots(1, len(ALL_DATASETS), figsize=(13, 2.9), dpi=300)
    # Leave room for each panel's log-axis tick labels.
    fig.subplots_adjust(bottom=0.28, top=0.87, left=0.065, right=0.99, wspace=0.42)

    for idx, (ax, (dataset, label)) in enumerate(zip(axes, ALL_DATASETS)):
        family = dataset.split("_")[0]
        series = bins[bins.dataset == dataset].set_index("num_profile_interactions")["mean"]
        grid = pd.RangeIndex(series.index.min(), series.index.max() + 1, name=series.index.name)
        smoothed = series.reindex(grid).rolling(window=20, center=True, min_periods=1).mean()
        ma_pos = smoothed.rename(y_col).reset_index()
        ax.plot(
            ma_pos["num_profile_interactions"], ma_pos[y_col],
            color=FAMILY_COLORS[family], linewidth=1.8,
        )
        ax.set_yscale("log")
        if (xticks := _nice_xticks(max_x)) is not None:
            ax.set_xticks(xticks)
        # set_xlim AFTER set_xticks: setting ticks expands the view limits.
        ax.set_xlim(*_panel_xlim(ma_pos, max_x))
        y_lo, y_hi = _popularity_ylim(
            ma_pos, y_col, max_x, pad=YLIM_PAD_OVERRIDES.get(label, DEFAULT_YLIM_PAD))
        ax.set_ylim(y_lo, y_hi)
        ax.set_yticks(_nice_log_yticks(y_lo, y_hi))
        ax.yaxis.set_major_formatter(FuncFormatter(_format_compact))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_title(label, fontsize=11)

        if idx == 0:
            ax.set_ylabel("Mean item popularity")

    fig.supxlabel("Number of profile interactions per validation user", fontsize=11, y=0.10)

    legend_handles = [
        Line2D([0], [0], color=FAMILY_COLORS["amazon"], linewidth=1.8,
               label="Popularity (mean, moving avg.) — Amazon"),
        Line2D([0], [0], color=FAMILY_COLORS["goodreads"], linewidth=1.8,
               label="Popularity (mean, moving avg.) — Goodreads"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.05), frameon=True, framealpha=0.9, edgecolor="0.8",
    )

    _save(fig, output_dir / "item_popularity_mean_positive_combined_val_xmax-40")
    plt.close(fig)


def plot_movies_tv(path: Path, output_dir: Path):
    """Each win counts one point, each tie half a point."""
    df = pd.read_csv(path)
    curves = {}
    for metric in scaling._WINRATE_GRID_METRICS:
        curves[metric] = []
        groups = df[df.metric == metric].groupby("model", sort=False)
        if len(groups) != 6:
            raise ValueError(f"Expected six models for {metric}")
        for (model, rows), color in zip(groups, scaling.MULTI_MODEL_COLORS):
            rows = rows.sort_values("n_train_interactions")
            xs = rows.n_train_interactions.to_numpy(dtype=float)
            ys = (rows.twice_wins_plus_ties / (2 * rows.n_users)).to_numpy()
            if len(np.unique(xs)) != 9 or not np.all((ys >= 0) & (ys <= 1)):
                raise ValueError(f"Invalid win rates for {model} on {metric}")
            curves[metric].append((model, color, xs, ys))
    scaling.plot_winrate_pairwise_grid_multi_model(
        [], scaling._WINRATE_GRID_METRICS, "test", "interactions",
        output_dir / "cf_winrate_grid_multi-llm_amazon-movies-tv_x-interactions_sel-ndcg-at-10",
        archived_curves=curves,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = args.archive / "figure_inputs"
    plot_movies_tv(inputs / "movies_tv_win_rates.csv", args.output)
    plt.rcdefaults()
    sns.set_theme(style="whitegrid")
    plot_combined_positive(inputs / "validation_popularity.csv", args.output)
    plt.rcParams["axes.titleweight"] = "bold"
    grids = {d: load_cf_grid(args.archive / "results", d) for d, _ in ALL_DATASETS}
    plot_cf_figure(grids, "user_wise_ndcg_at_10", args.output / "cf_hyperparam_heatmaps_ndcg-at-10")
