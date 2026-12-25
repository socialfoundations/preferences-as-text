"""Helpers for loading results and producing paper plots."""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from llms_for_md.figures.metrics import get_metric_fn
from llms_for_md.pipeline import site_config
from llms_for_md.utils.user_wise_metrics import find_predictions_csv, run_eval_stats, selected_eval_stats

# Results and images roots; None = the site defaults (`default_results_root`, `default_imgs_root`), resolved on use,
# so that an installed copy of the package never defaults into site-packages. `configure_results_layout` sets them.
DEFAULT_RESULTS_ROOT: Path | None = None
DEFAULT_IMGS_ROOT: Path | None = None


def default_results_root() -> Path:
    """`DEFAULT_RESULTS_ROOT` if set, else `site_config.results_dir()` (LLMS_FOR_MD_RESULTS_DIR, else
    ``<checkout>/results``; an error outside a checkout)."""
    return DEFAULT_RESULTS_ROOT if DEFAULT_RESULTS_ROOT is not None else site_config.results_dir()


def default_imgs_root() -> Path:
    """`DEFAULT_IMGS_ROOT` if set, else ``<checkout>/imgs`` (`site_config.repo_root()`; an error outside a
    checkout)."""
    return DEFAULT_IMGS_ROOT if DEFAULT_IMGS_ROOT is not None else site_config.repo_root() / "imgs"


DEFAULT_MARKERS_LIST = ["o", "s", "D", "v", "P", "X", "d", "H", "p", "8"]
DEFAULT_LINESTYLES_LIST = ["-", "--", "-.", ":"]

DATASET_RESULTS_SUBDIRS: dict[str, Path] = {
    # The standalone defaults use AUC. Reproduce the paper with NDCG@10
    # and the 1M or 100K interaction variants, specified
    # via main_paper_plots.py's `--variants` / `--selection-metric` flags
    # (`_auto_suffix_variants` rewrites the leaf to `_sel-<slug>`).

    # Goodreads
    "goodreads_fantasy": Path("goodreads_fantasy-and-paranormal_gpt-5/validation/all-selected-models_sel-auc"),
    "goodreads_fantasy_test": Path("goodreads_fantasy-and-paranormal_gpt-5/test/all-selected-models_sel-auc"),
    "goodreads_history": Path("goodreads_history-and-biography_gpt-5/validation/all-selected-models_sel-auc"),
    "goodreads_history_test": Path("goodreads_history-and-biography_gpt-5/test/all-selected-models_sel-auc"),
    "goodreads_mystery": Path("goodreads_mystery-thriller-crime_gpt-5/validation/all-selected-models_sel-auc"),
    "goodreads_mystery_test": Path("goodreads_mystery-thriller-crime_gpt-5/test/all-selected-models_sel-auc"),

    # Amazon (Toys & Games)
    "amazon_toys_games": Path("amazon_Toys_Games_gpt-5/validation/all-selected-models_sel-auc"),
    "amazon_toys_games_test": Path("amazon_Toys_Games_gpt-5/test/all-selected-models_sel-auc"),

    # Amazon (Movies & TV)
    "amazon_movies_tv": Path("amazon_Movies_TV_gpt-5/validation/all-selected-models_sel-auc"),
    "amazon_movies_tv_test": Path("amazon_Movies_TV_gpt-5/test/all-selected-models_sel-auc"),

    # Amazon (Digital Music)
    "amazon_digital_music": Path("amazon_Digital_Music_gpt-5/validation/all-selected-models_sel-auc"),
    "amazon_digital_music_test": Path("amazon_Digital_Music_gpt-5/test/all-selected-models_sel-auc"),
}

DEFAULT_PRETTY_MODEL_NAMES: dict[str, str] = {
    "RandomClassifier": "Random",
    "PopularityClassifier": "Popularity",
    "CollaborativeFilteringClassifier": "Interactions",
    "TabularClassifier": "Unsupervised Tabular",
    "SupervisedTabularClassifier": "Categorical",
}
DEFAULT_MODEL_LINESTYLES: dict[str, str] = {
    "Text": "-",
    "Categorical": "--",
    "Interactions": "-.",
    "Popularity": ":",
    "Random": ":",
    "Text + Interactions": "-",
    "Text + Categorical": "-",
    "Unsupervised Tabular": "--",
    "Interactions + Categorical": "-.",
    "Text + Interactions + Categorical": "-",
}
DEFAULT_MODEL_MARKERS: dict[str, str] = {
    "Random": "o",
    "Popularity": "s",
    "Interactions": "D",
    "Categorical": "v",
    "Unsupervised Tabular": "^",
    "Text": "8",
    "Text + Interactions": "P",
    "Text + Categorical": "X",
    "Interactions + Categorical": "d",
    "Text + Interactions + Categorical": "H",
}
# Link: https://coolors.co/808080-aa4a44-2f8c8c-d08a2e-7c6b73-b55f34-8a7054
DEFAULT_MODEL_PALETTE: dict[str, str] = {
    "Popularity": "#808080",
    "Text": "#AA4A44",
    "Interactions": "#2F8C8C",
    "Categorical": "#D08A2E",
    "Unsupervised Tabular": "#8B6914",
    "Text + Interactions": "#7C6B73",
    "Text + Categorical": "#B55F34",
    "Interactions + Categorical": "#808B5D",
    "Text + Interactions + Categorical": "#4D8B6A",
}

# ---------------------------------------------------------------------------
# Dataset/Metric-specific y-axis limits
# ---------------------------------------------------------------------------

DATASET_METRIC_YLIM: dict[tuple[str, str], tuple[float, float]] = {
    # Goodreads Fantasy
    ("goodreads_fantasy", "roc_auc"): (0.48, 0.84),
    ("goodreads_fantasy", "precision_at_10"): (0.18, 0.55),
    ("goodreads_fantasy", "balanced_accuracy"): (0.50, 0.75),
    ("goodreads_fantasy", "ndcg_at_10"): (0.18, 0.60),
    ("goodreads_fantasy", "mean_reciprocal_rank"): (0.18, 0.60),
    ("goodreads_fantasy", "recall_at_10"): (0.18, 0.60),
    # Goodreads History
    ("goodreads_history", "roc_auc"): (0.53, 0.87),
    ("goodreads_history", "precision_at_10"): (0.20, 0.55),
    ("goodreads_history", "balanced_accuracy"): (0.50, 0.75),
    ("goodreads_history", "ndcg_at_10"): (0.20, 0.55),
    ("goodreads_history", "mean_reciprocal_rank"): (0.20, 0.55),
    ("goodreads_history", "recall_at_10"): (0.20, 0.55),
    # Goodreads Mystery
    ("goodreads_mystery", "roc_auc"): (0.48, 0.80),
    ("goodreads_mystery", "precision_at_10"): (0.18, 0.55),
    ("goodreads_mystery", "balanced_accuracy"): (0.50, 0.75),
    ("goodreads_mystery", "ndcg_at_10"): (0.18, 0.58),
    ("goodreads_mystery", "mean_reciprocal_rank"): (0.18, 0.58),
    ("goodreads_mystery", "recall_at_10"): (0.18, 0.58),
    # Amazon (Movies & TV)
    ("amazon_movies_tv", "roc_auc"): (0.45, 0.90),
    ("amazon_movies_tv", "precision_at_10"): (0.15, 0.70),
    ("amazon_movies_tv", "balanced_accuracy"): (0.45, 0.80),
    ("amazon_movies_tv", "ndcg_at_10"): (0.15, 0.75),
    ("amazon_movies_tv", "mean_reciprocal_rank"): (0.50, 0.95),
    ("amazon_movies_tv", "recall_at_10"): (0.15, 0.75),
    # Amazon (Toys & Games)
    ("amazon_toys_games", "roc_auc"): (0.45, 0.85),
    ("amazon_toys_games", "precision_at_10"): (0.15, 0.60),
    ("amazon_toys_games", "ndcg_at_10"): (0.15, 0.65),
    ("amazon_toys_games", "mean_reciprocal_rank"): (0.50, 0.90),
    ("amazon_toys_games", "recall_at_10"): (0.15, 0.65),
    # Amazon (Digital Music)
    ("amazon_digital_music", "roc_auc"): (0.50, 1.00),
    ("amazon_digital_music", "precision_at_10"): (0.20, 0.75),
    ("amazon_digital_music", "ndcg_at_10"): (0.20, 0.85),
    ("amazon_digital_music", "mean_reciprocal_rank"): (0.50, 1.00),
    ("amazon_digital_music", "recall_at_10"): (0.20, 0.80),
}

# Fallback defaults when dataset/metric pair is not found
DEFAULT_METRIC_YLIM: dict[str, tuple[float, float]] = {
    "roc_auc": (0.50, 0.85),
    "precision_at_10": (0.15, 0.60),
    "balanced_accuracy": (0.45, 0.80),
    "ndcg_at_10": (0.15, 0.65),
    "mean_reciprocal_rank": (0.15, 0.65),
    "recall_at_10": (0.15, 0.65),
}

# Additional y-axis headroom when ensemble models are plotted
ENSEMBLE_YLIM_EXTENSION: float = 0.10


def has_ensemble_models(model_names: Iterable[str] | None) -> bool:
    """Check if any model names represent ensemble models.

    Ensemble models are identified by having a "+" in their name
    (e.g., "Text + Interactions", "Text + Interactions + Categorical").

    Parameters
    ----------
    model_names : iterable of str or None
        Model names to check.

    Returns
    -------
    bool
        True if any model name contains "+", indicating an ensemble.
    """
    if model_names is None:
        return False
    return any("+" in name for name in model_names)


def get_dataset_metric_ylim(
    dataset_name: str | None,
    metric_name: str,
    *,
    include_ensembles: bool = False,
) -> tuple[float, float] | None:
    """Look up the recommended y-axis limits for a dataset/metric pair.

    Parameters
    ----------
    dataset_name : str or None
        Dataset name (e.g., "goodreads_fantasy"). A trailing
        ``"_test"`` suffix is stripped before lookup so that test-split
        plots reuse the validation-split ranges.
    metric_name : str
        Metric name (e.g., "roc_auc").
    include_ensembles : bool, default=False
        If True, extends the upper y-axis limit by ENSEMBLE_YLIM_EXTENSION
        to accommodate typically higher ensemble performance.

    Returns
    -------
    tuple[float, float] or None
        (ymin, ymax) tuple if found, otherwise None.
    """
    ylim = None
    if dataset_name is not None:
        # Test-split keys (e.g. "amazon_toys_games_test") share the same
        # metric ranges as their validation siblings.
        canonical = dataset_name[:-5] if dataset_name.endswith("_test") else dataset_name
        key = (canonical, metric_name)
        if key in DATASET_METRIC_YLIM:
            ylim = DATASET_METRIC_YLIM[key]

    # Fall back to metric-only defaults
    if ylim is None:
        ylim = DEFAULT_METRIC_YLIM.get(metric_name)

    # Extend upper limit for ensemble models
    if ylim is not None and include_ensembles:
        ylim = (ylim[0], ylim[1] + ENSEMBLE_YLIM_EXTENSION)

    return ylim


def _visible_y_data(ax: plt.Axes) -> np.ndarray:
    """Y values of bar tops and line vertices (incl. seaborn error bars) inside the x-range of ``ax``.

    Only artists drawn in data coordinates count (``axhline`` and the like are skipped); bar bottoms are
    ignored because truncated bar axes are intended.
    """
    xmin, xmax = sorted(ax.get_xlim())
    values = []
    for patch in ax.patches:
        if not isinstance(patch, mpatches.Rectangle) or not patch.get_visible() or patch.get_height() == 0:
            continue
        if patch.get_data_transform() is ax.transData and xmin <= patch.get_x() + patch.get_width() / 2 <= xmax:
            values.append(patch.get_y() + patch.get_height())
    for line in ax.lines:
        if line.get_visible() and line.get_transform() is ax.transData:
            xy = np.asarray(line.get_xydata(), dtype=float).reshape(-1, 2)
            in_range = np.isfinite(xy).all(axis=1) & (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax)
            values.extend(xy[in_range, 1].tolist())
    return np.asarray(values, dtype=float)


def widen_ylim_to_fit_data(
    axes: Iterable[plt.Axes], *, edge_frac: float = 0.01, margin_frac: float = 0.04,
) -> None:
    """Widen, never narrow, y-limits so no bar top, curve or error bar is cut off by the frame.

    Hand-picked y-limits (``DATASET_METRIC_YLIM`` and the paper figures' fixed ylims) can clip
    error bars or curves once results change. Axes drawn with identical limits are widened
    together, so panels that share a y-range keep sharing it. Only a side whose data falls
    outside, or within ``edge_frac`` of the span from the frame (where a 1.5pt error-bar cap is
    partly hidden), is moved: it gets a ``margin_frac`` pad and is rounded outwards to a
    tick-friendly step, staying within [0, 1] when data and limits do. Limits that already fit
    are left untouched.
    """
    groups: dict[tuple[float, float], list[plt.Axes]] = {}
    for ax in axes:
        groups.setdefault(tuple(ax.get_ylim()), []).append(ax)
    for (ymin, ymax), group in groups.items():
        values = np.concatenate([_visible_y_data(ax) for ax in group])
        if values.size == 0:
            continue
        lo, hi = float(values.min()), float(values.max())
        edge = edge_frac * (ymax - ymin)
        widen_lo, widen_hi = lo < ymin + edge, hi > ymax - edge
        if not (widen_lo or widen_hi):
            continue
        span = max(ymax, hi) - min(ymin, lo)
        step = 10.0 ** np.floor(np.log10(span)) / 10
        new_min = round(np.floor((lo - margin_frac * span) / step) * step, 10) if widen_lo else ymin
        new_max = round(np.ceil((hi + margin_frac * span) / step) * step, 10) if widen_hi else ymax
        if lo >= 0 and ymin >= 0:
            new_min = max(new_min, 0.0)
        if hi <= 1 and ymax <= 1:
            new_max = min(new_max, 1.0)
        print(f"Note: widened y-limits ({ymin:g}, {ymax:g}) -> ({new_min:g}, {new_max:g}) on "
              f"{len(group)} panel(s); data spans {lo:.3f}-{hi:.3f}")
        for ax in group:
            ax.set_ylim(new_min, new_max)


@dataclass(slots=True)
class ResultsBundle:
    """Container for parsed results and plotting metadata.

    Parameters
    ----------
    dataset_name : str
        Logical dataset name, e.g. "goodreads_history".
    results_root_dir : pathlib.Path
        Directory containing the evaluation results for the dataset.
    results_base_dir : pathlib.Path
        Base directory that contains all result subfolders.
    images_dir : pathlib.Path
        Directory where plots should be saved.
    results_list : list[dict]
        Parsed evaluation stats payloads, one per model.
    model_results : dict[str, dict]
        Mapping from classifier class name to the stats dictionary.
    model_predictions : dict[str, pandas.DataFrame]
        Mapping from classifier class name to predictions DataFrame.
    eval_split : str or None
        Evaluation split identifier used in filenames, if available.
    llm_model_key : str or None
        Key in `model_results` that identifies the LLM classifier.
    llm_model_name : str or None
        Human-readable LLM model name.
    pretty_model_names : collections.OrderedDict
        Mapping from model key to pretty label.
    model_color : dict[str, tuple]
        Mapping from model key to matplotlib color.
    model_line_style : dict[str, str]
        Mapping from model key to line style.
    model_marker : dict[str, str]
        Mapping from model key to marker style.
    """

    dataset_name: str
    results_root_dir: Path
    results_base_dir: Path
    images_dir: Path
    results_list: list[dict]
    model_results: dict[str, dict]
    model_predictions: dict[str, pd.DataFrame]
    eval_split: str | None
    llm_model_key: str | None
    llm_model_name: str | None
    pretty_model_names: OrderedDict[str, str]
    model_color: dict[str, tuple]
    model_line_style: dict[str, str]
    model_marker: dict[str, str]


def resolve_results_base_dir(results_base_dir: str | Path | None = None) -> Path:
    """Resolve the base directory that stores results.

    Parameters
    ----------
    results_base_dir : str or pathlib.Path or None, default=None
        Path to the results base directory. If None, uses the default
        local results folder.

    Returns
    -------
    pathlib.Path
        Absolute path to the results base directory.
    """
    base_dir = default_results_root() if results_base_dir is None else Path(results_base_dir)
    return base_dir.expanduser().resolve()


def get_dataset_results_subdirs() -> dict[str, Path]:
    """Return the known dataset -> subdirectory mapping.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping from dataset keys to subdirectories under the results base.
    """
    return dict(DATASET_RESULTS_SUBDIRS)


def configure_results_layout(
    *,
    results_root: str | Path | None = None,
    imgs_root: str | Path | None = None,
    model_suffix: str | None = None,
    base_model_suffix: str = "gpt-5",
) -> None:
    """Point the module-level results/imgs roots and dataset map elsewhere.

    Used to run the paper tooling against another results tree (e.g. the
    trees of another LLM, ``<results>/<dataset>_gpt-6/``) without
    touching the defaults. All arguments are optional; ``None`` keeps the
    current value, so calling with no arguments is a no-op.

    Parameters
    ----------
    results_root : str or pathlib.Path or None
        New default results base dir (replaces ``DEFAULT_RESULTS_ROOT``).
    imgs_root : str or pathlib.Path or None
        New default images base dir (replaces ``DEFAULT_IMGS_ROOT``).
    model_suffix : str or None
        Dataset-dir suffix to swap in for ``base_model_suffix`` in every
        ``DATASET_RESULTS_SUBDIRS`` entry whose dataset dir ends with
        ``_<base_model_suffix>`` (e.g. ``gpt-6``:
        ``amazon_Movies_TV_gpt-5`` -> ``amazon_Movies_TV_gpt-6``). Entries
        with other suffixes are left as is.
    base_model_suffix : str, default="gpt-5"
        Suffix that ``model_suffix`` replaces.
    """
    global DEFAULT_RESULTS_ROOT, DEFAULT_IMGS_ROOT
    if results_root is not None:
        DEFAULT_RESULTS_ROOT = Path(results_root).expanduser().resolve()
    if imgs_root is not None:
        DEFAULT_IMGS_ROOT = Path(imgs_root).expanduser().resolve()
    if model_suffix is not None and model_suffix != base_model_suffix:
        old_tail = f"_{base_model_suffix}"
        for key, sub in list(DATASET_RESULTS_SUBDIRS.items()):
            head, *rest = sub.parts
            if head.endswith(old_tail):
                new_head = head[: -len(old_tail)] + f"_{model_suffix}"
                DATASET_RESULTS_SUBDIRS[key] = Path(new_head, *rest)


def resolve_results_dir(dataset_name: str | Path, *, results_base_dir: str | Path | None = None) -> Path:
    """Resolve the results directory for a dataset key or path.

    Parameters
    ----------
    dataset_name : str or pathlib.Path
        Dataset key (e.g., "goodreads_history") or a direct path.
        If a relative path is provided, it is resolved under
        `results_base_dir` when possible.
    results_base_dir : str or pathlib.Path or None, default=None
        Base directory for results. If None, uses the default base dir.

    Returns
    -------
    pathlib.Path
        Absolute path to the resolved results directory.
    """
    if isinstance(dataset_name, Path):
        return dataset_name.expanduser().resolve()

    dataset_name = str(dataset_name)
    base_dir = resolve_results_base_dir(results_base_dir)

    if "/" in dataset_name or dataset_name.startswith((".", "~")):
        candidate = Path(dataset_name).expanduser()
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        return candidate.resolve()

    subdirs = get_dataset_results_subdirs()
    if dataset_name not in subdirs:
        available = ", ".join(sorted(subdirs.keys()))
        raise ValueError(f"Unknown dataset '{dataset_name}'. Available keys: {available}")

    return (base_dir / subdirs[dataset_name]).resolve()


def infer_data_name_from_results_dir(results_root_dir: Path) -> str:
    """Infer a high-level dataset name from a results path.

    Parameters
    ----------
    results_root_dir : pathlib.Path
        Results directory path.

    Returns
    -------
    str
        Dataset name, e.g. "goodreads_fantasy" or "goodreads_history".

    Raises
    ------
    ValueError
        If no dataset name can be inferred.
    """
    path_lower = results_root_dir.as_posix().lower()
    if "goodreads" in path_lower:
        if "fantasy" in path_lower:
            return "goodreads_fantasy"
        if "history" in path_lower:
            return "goodreads_history"
        if "mystery" in path_lower or "thriller" in path_lower or "crime" in path_lower:
            return "goodreads_mystery"
    if "amazon" in path_lower:
        if "toys" in path_lower and "games" in path_lower:
            return "amazon_toys_games"
        if "movies" in path_lower and "tv" in path_lower:
            return "amazon_movies_tv"
        if "digital" in path_lower and "music" in path_lower:
            return "amazon_digital_music"
        return "amazon"
    raise ValueError(f"Could not infer dataset name from '{results_root_dir.as_posix()}'")


def get_dataset_display_name(dataset_name: str) -> str:
    """Return a human-readable dataset name.

    Parameters
    ----------
    dataset_name : str
        Dataset key, e.g. "goodreads_fantasy".

    Returns
    -------
    str
        Human-readable dataset label.
    """
    return dataset_name


def resolve_images_dir(
    results_root_dir: Path,
    *,
    images_base_dir: str | Path | None = None,
    results_base_dir: str | Path | None = None,
    create: bool = True,
) -> Path:
    """Resolve the images directory corresponding to a results folder.

    When ``results_root_dir`` is under the results base directory, the
    images path mirrors the relative structure::

        results/goodreads_mystery-thriller-crime_gpt-5/validation/all-selected-models/
        →  imgs/goodreads_mystery-thriller-crime_gpt-5/validation/all-selected-models/

    Otherwise, falls back to a flat ``imgs/<dataset_name>/`` layout.

    Parameters
    ----------
    results_root_dir : pathlib.Path
        Results directory path.
    images_base_dir : str or pathlib.Path or None, default=None
        Root folder for images. If None, uses the default images root.
    results_base_dir : str or pathlib.Path or None, default=None
        Root folder for results. Used to compute the relative path.
        If None, uses the default results root.
    create : bool, default=True
        Whether to create the images directory if missing.

    Returns
    -------
    pathlib.Path
        Resolved images directory.
    """
    imgs_base = default_imgs_root() if images_base_dir is None else Path(images_base_dir)
    imgs_base = imgs_base.expanduser().resolve()

    res_base = resolve_results_base_dir(results_base_dir)
    resolved = results_root_dir.resolve()

    # Mirror the results directory structure under imgs/
    try:
        rel = resolved.relative_to(res_base)
        imgs_dir = imgs_base / rel
    except ValueError:
        # results_root_dir is not under the results base — fall back
        dataset_name = infer_data_name_from_results_dir(results_root_dir)
        display_name = get_dataset_display_name(dataset_name)
        imgs_dir = imgs_base / display_name

    if create:
        imgs_dir.mkdir(parents=True, exist_ok=True)
    return imgs_dir


def _find_single_file(parent_dir: Path, pattern: str) -> Path:
    """Find exactly one file that matches a glob pattern.

    Parameters
    ----------
    parent_dir : pathlib.Path
        Directory to search in.
    pattern : str
        Glob pattern to match files.

    Returns
    -------
    pathlib.Path
        The single matched file path.

    Raises
    ------
    FileNotFoundError
        If no matching file is found.
    RuntimeError
        If more than one matching file is found.
    """
    matches = sorted(parent_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matching '{pattern}' in {parent_dir.as_posix()}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple files matching '{pattern}' in {parent_dir.as_posix()}: "
            f"{[m.name for m in matches]}"
        )
    return matches[0]


def find_and_parse_result_files(
    root_dir: Path,
    *,
    eval_stats_pattern: str = "**/*eval_stats.json",
    predictions_pattern: str = "*_predictions.csv",
) -> list[dict]:
    """Find and load all eval stats files under a directory: of a selection folder, the run each of its run folders
    holds directly (`selected_eval_stats`); of any other, every one below it.

    Parameters
    ----------
    root_dir : pathlib.Path
        Root directory to search.
    eval_stats_pattern : str, default="**/*eval_stats.json"
        Glob pattern for evaluation stats files.
    predictions_pattern : str, default="*_predictions.csv"
        Glob pattern for predictions CSV files in the same folder.

    Returns
    -------
    list[dict]
        List of result dictionaries augmented with prediction paths.
    """
    results: list[dict] = []
    import fnmatch
    import os
    eval_stats_paths = selected_eval_stats(root_dir)
    if eval_stats_paths is None:  # no selection: os.walk with followlinks=True traverses symlinked subdirectories
        eval_stats_paths = []
        for dirpath, _dirnames, filenames in os.walk(root_dir, followlinks=True):
            # Skip stale-DB symlinks: summarize_best_results.py tags run dirs with
            # an older db_hash via a "_STALE-DB-<hash>" suffix; those entries stay
            # listed in SUMMARY.md but must not feed plots when a fresh sibling run
            # exists, otherwise the plot caption picks up the wrong model name.
            if "_STALE-DB-" in Path(dirpath).name:
                continue
            for fname in filenames:
                if fnmatch.fnmatch(fname, "*eval_stats.json"):
                    eval_stats_paths.append(Path(dirpath) / fname)
    for file_path in eval_stats_paths:
        with file_path.open("r") as f:
            result_dict = json.load(f)

        try:
            preds_path = (find_predictions_csv(file_path) if predictions_pattern == "*_predictions.csv"
                          else _find_single_file(file_path.parent, predictions_pattern))
            result_dict["predictions_path"] = str(preds_path) if preds_path is not None else None
        except FileNotFoundError:
            result_dict["predictions_path"] = None
        result_dict["eval_stats_path"] = str(file_path)
        results.append(result_dict)

    return results


def _variant_id(classifier_details: Mapping) -> tuple:
    """Return a hashable variant identifier within a ``class_name``.

    Several classifier classes have multiple "variants" that the
    ``summarize_best_results.py`` script keeps as separate rows of the same
    ``class_name`` in the ``all-selected-models`` directory.  This helper
    returns the discriminator used to tell those variants apart, so that the
    plot loader can pick the right one (e.g. via cross-split val lookup).

    For ``SupervisedTabularClassifier`` the discriminator is
    ``scoring_function``; for any LLM classifier it is ``model_name``; for
    every other class there is conventionally only one variant per
    ``class_name`` so an empty tuple is returned.
    """
    cn = classifier_details.get("class_name", "")
    if cn == "SupervisedTabularClassifier":
        return (classifier_details.get("scoring_function"),)
    if "LLM" in cn:
        return (classifier_details.get("model_name"),)
    return ()


def _selection_metric(result: Mapping,
                      selection_metric: str = "user_wise_auc") -> float:
    """Return the model-selection metric for *result*.

    The default is mean per-user AUC. Ranking metrics such as the paper's
    selection criterion (``user_wise_ndcg_at_10``) are read from a sidecar
    JSON or computed from predictions by
    :func:`llms_for_md.utils.user_wise_metrics.load_aggregate_metric`.
    Results lacking the requested metric are excluded via ``-inf`` rather
    than falling back to a different metric.
    """
    if selection_metric == "user_wise_auc":
        em = result.get("eval_metrics") or {}
        metric = em.get("user_wise_auc")
        if metric is None:
            return float("-inf")
        return float(metric)
    es_path_str = result.get("eval_stats_path")
    if not es_path_str:
        return float("-inf")
    from llms_for_md.utils.user_wise_metrics import load_aggregate_metric  # local to avoid cycle
    value = load_aggregate_metric(Path(es_path_str), result, selection_metric)
    return float("-inf") if value is None else float(value)


def build_model_results(
    results_list: Sequence[dict],
    *,
    val_results_list: Sequence[dict] | None = None,
    selection_metric: str = "user_wise_auc",
) -> dict[str, dict]:
    """Build a model results mapping keyed by classifier class name.

    When multiple results share the same ``class_name`` (e.g. several
    ``SupervisedTabularClassifier`` runs with different ``scoring_function``
    variants, or several LLM runs with different ``model_name`` values), the
    "best" one is kept.

    "Best" is defined as the variant with the highest *validation*
    *selection_metric*. When loading a test bundle, pass
    ``val_results_list`` so that the variant chosen on validation is what
    gets loaded for test (avoids the bias of selecting on the same split
    that's about to be evaluated). When ``val_results_list`` is ``None``
    (e.g. when loading a validation bundle directly), the in-bundle
    metric is used as a fallback, which is equivalent.

    Parameters
    ----------
    results_list : sequence of dict
        Parsed evaluation stats dictionaries from the bundle being loaded.
    val_results_list : sequence of dict or None, default=None
        Parsed evaluation stats from the parallel validation directory, used
        only to look up validation metrics per ``(class_name, variant_id)``
        pair when *results_list* contains multiple variants of the same
        ``class_name``.
    selection_metric : str, default="user_wise_auc"
        Metric on which to pick the val-best variant. One of the
        ``SUPPORTED_METRICS`` defined in ``llms_for_md.utils.user_wise_metrics``.

    Returns
    -------
    dict[str, dict]
        Mapping from classifier class name to its (best) stats dictionary.
    """
    # Build val metric lookup: (class_name, variant_id) -> selection_metric
    val_metric: dict[tuple[str, tuple], float] = {}
    if val_results_list:
        for vr in val_results_list:
            cd = vr.get("classifier_details") or {}
            cn = cd.get("class_name")
            if not cn:
                continue
            key = (cn, _variant_id(cd))
            metric = _selection_metric(vr, selection_metric)
            # Keep the best per (class_name, variant_id) — defends against
            # duplicates if any are present in the val dir.
            if key not in val_metric or metric > val_metric[key]:
                val_metric[key] = metric

    grouped: dict[str, list[dict]] = {}
    for result in results_list:
        class_name = result["classifier_details"]["class_name"]
        grouped.setdefault(class_name, []).append(result)

    def selection_key(result: dict) -> tuple[float, str]:
        cd = result.get("classifier_details") or {}
        cn = cd.get("class_name", "")
        vid = _variant_id(cd)
        # Prefer the validation metric for this variant when available
        metric = val_metric.get((cn, vid))
        if metric is None:
            metric = _selection_metric(result, selection_metric)
        # Tie-break with results_file_prefix for stability
        return (metric, result.get("results_file_prefix", ""))

    model_results: dict[str, dict] = {}
    for class_name, candidates in grouped.items():
        model_results[class_name] = max(candidates, key=selection_key)
    return model_results


def _build_synthetic_predictions(result: dict) -> pd.DataFrame | None:
    """Build a per-user DataFrame from eval_stats.json when predictions CSV is missing.

    Uses ``user_wise_metrics`` and ``user_num_profile_interactions`` to
    construct a one-row-per-user DataFrame with pre-computed metric columns.

    Returns None if the required fields are not available.
    """
    user_metrics = result.get("user_wise_metrics")
    user_interactions = result.get("user_num_profile_interactions")
    if not user_metrics or not user_interactions:
        return None
    if len(user_metrics) != len(user_interactions):
        return None

    # Map eval_stats metric names → plotting metric names
    metric_mapping = {
        "auc": "roc_auc",
        "precision_at_10": "precision_at_10",
        "accuracy": "accuracy",
    }

    rows = []
    for i, (um, n_int) in enumerate(zip(user_metrics, user_interactions)):
        row: dict = {
            "user_id": f"_synthetic_user_{i}",
            "num_profile_interactions": n_int,
        }
        for src_key, dst_metric in metric_mapping.items():
            if src_key in um:
                row[f"_precomputed_{dst_metric}"] = um[src_key]
        rows.append(row)

    return pd.DataFrame(rows)


def load_model_predictions(model_results: Mapping[str, dict]) -> dict[str, pd.DataFrame]:
    """Load predictions CSVs for each model.

    When a predictions CSV is missing, falls back to constructing a
    per-user DataFrame from ``user_wise_metrics`` in the eval stats.

    Parameters
    ----------
    model_results : mapping
        Mapping from model name to the stats dictionary containing a
        `predictions_path` field.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Mapping from model name to predictions DataFrame.
    """
    model_preds: dict[str, pd.DataFrame] = {}
    for model_name, result in model_results.items():
        preds_path = result.get("predictions_path")
        if preds_path is not None:
            preds_path = Path(preds_path).expanduser()
            if preds_path.exists():
                model_preds[model_name] = pd.read_csv(preds_path, index_col=False)
                continue

        synthetic = _build_synthetic_predictions(result)
        if synthetic is not None:
            model_preds[model_name] = synthetic
        else:
            raise FileNotFoundError(
                f"Missing predictions file for {model_name} and cannot build "
                f"synthetic predictions from eval_stats.json"
            )
    return model_preds


def infer_eval_split(model_results: Mapping[str, dict]) -> str | None:
    """Infer the evaluation split from model results metadata.

    Parameters
    ----------
    model_results : mapping
        Mapping from model name to stats dictionary.

    Returns
    -------
    str or None
        The evaluation split if present, otherwise None.
    """
    for result in model_results.values():
        if "eval_split" in result:
            return result["eval_split"]
    return None


def infer_llm_model_details(
    model_results: Mapping[str, dict],
    *,
    llm_key_substring: str = "UserItemInteractionLLMClassifier",
) -> tuple[str | None, str | None]:
    """Infer the LLM model key and label from model results.

    Parameters
    ----------
    model_results : mapping
        Mapping from model name to stats dictionary.
    llm_key_substring : str, default="UserItemInteractionLLMClassifier"
        Substring used to identify the LLM classifier key.

    Returns
    -------
    tuple[str or None, str or None]
        (llm_model_key, llm_model_name) if found, otherwise (None, None).
    """
    for key in model_results:
        if llm_key_substring in key:
            model_name = model_results[key]["classifier_details"].get("model_name", "")
            if "/" in model_name:
                model_name = model_name.split("/", maxsplit=1)[1]
            return key, model_name or None
    return None, None


def normalize_llm_model_keys(
    model_results: Mapping[str, dict],
    model_preds: Mapping[str, pd.DataFrame],
    *,
    llm_key_suffix: str = "UserItemInteractionLLMClassifier",
    canonical_key: str = "UserItemInteractionLLMClassifier",
) -> tuple[dict[str, dict], dict[str, pd.DataFrame]]:
    """Normalize LLM model keys to a canonical name.

    Parameters
    ----------
    model_results : mapping
        Mapping from model name to stats dictionary.
    model_preds : mapping
        Mapping from model name to predictions DataFrame.
    llm_key_suffix : str, default="UserItemInteractionLLMClassifier"
        Suffix used to identify LLM classifier keys.
    canonical_key : str, default="UserItemInteractionLLMClassifier"
        Canonical key to assign to the matched LLM classifier.

    Returns
    -------
    tuple[dict[str, dict], dict[str, pandas.DataFrame]]
        Updated mappings with the canonical LLM key applied.
    """
    llm_candidates = [key for key in model_results if key.endswith(llm_key_suffix)]
    if not llm_candidates:
        return dict(model_results), dict(model_preds)

    # When several LLM classifier classes coexist (e.g. the base
    # UserItemInteractionLLMClassifier + a dataset-specific subclass like
    # GoodReadsUserItemInteractionLLMClassifier), prefer the run with the most
    # recent results_file_prefix so selection is deterministic and favors
    # fresher runs rather than depending on os.walk iteration order.
    llm_candidates.sort(
        key=lambda k: model_results[k].get("results_file_prefix", ""),
        reverse=True,
    )
    canonical_source = llm_candidates[0]
    updated_results = dict(model_results)
    updated_preds = dict(model_preds)

    # Dropping LLM runs would be silent otherwise: name what is kept and what is dropped.
    if len(llm_candidates) > 1:
        def _describe(key: str) -> str:
            details = model_results[key].get("classifier_details") or {}
            return (
                f"{key} (model_name={details.get('model_name', '?')}, "
                f"prefix={model_results[key].get('results_file_prefix', '')})"
            )

        dropped = "; ".join(_describe(key) for key in llm_candidates[1:])
        print(
            f"Warning: {len(llm_candidates)} LLM runs found; keeping "
            f"{_describe(canonical_source)}; dropping {dropped}"
        )

    if canonical_source != canonical_key:
        updated_results[canonical_key] = updated_results.pop(canonical_source)
        updated_preds[canonical_key] = updated_preds.pop(canonical_source)

    for extra_key in llm_candidates[1:]:
        if extra_key == canonical_key:
            continue
        updated_results.pop(extra_key, None)
        updated_preds.pop(extra_key, None)

    return updated_results, updated_preds


# ---------------------------------------------------------------------------
# Ensemble construction helpers
# ---------------------------------------------------------------------------

DEFAULT_ENSEMBLE_KEY_COLS: tuple[str, ...] = ("user_id", "item_id", "num_profile_interactions")


def _dedupe_for_merge(
    df: pd.DataFrame,
    *,
    key_cols: Sequence[str],
    keep: str = "last",
) -> pd.DataFrame:
    """Deduplicate predictions to one row per key for 1:1 merges.

    Parameters
    ----------
    df : pandas.DataFrame
        Predictions DataFrame.
    key_cols : sequence of str
        Columns that form the unique key.
    keep : str, default="last"
        Which duplicate to keep ('first' or 'last').

    Returns
    -------
    pandas.DataFrame
        Deduplicated DataFrame.
    """
    df = df.sort_values(list(key_cols)).drop_duplicates(subset=list(key_cols), keep=keep)
    return df.reset_index(drop=True)


def create_ensemble_predictions(
    model_preds: Mapping[str, pd.DataFrame],
    model_keys: Sequence[str],
    *,
    ensemble_name: str,
    key_cols: Sequence[str] = DEFAULT_ENSEMBLE_KEY_COLS,
) -> pd.DataFrame:
    """Create ensemble predictions by averaging scores from multiple models.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model name to predictions DataFrame.
    model_keys : sequence of str
        Model keys to include in the ensemble.
    ensemble_name : str
        Name for the resulting ensemble.
    key_cols : sequence of str, default=("user_id", "item_id", "num_profile_interactions")
        Columns that form the unique key for merging.

    Returns
    -------
    pandas.DataFrame
        Ensemble predictions DataFrame with averaged scores.
    """
    if len(model_keys) < 2:
        raise ValueError("Ensemble requires at least 2 models.")

    key_cols = list(key_cols)
    n_models = len(model_keys)
    weight = 1.0 / n_models

    # Prepare first model
    first_key = model_keys[0]
    merged_df = _dedupe_for_merge(model_preds[first_key].copy(), key_cols=key_cols)
    merged_df = merged_df.rename(columns={"score": f"score_{first_key.lower()}"})

    # Merge remaining models
    for model_key in model_keys[1:]:
        other_df = _dedupe_for_merge(model_preds[model_key].copy(), key_cols=key_cols)
        score_col = f"score_{model_key.lower()}"
        other_df = other_df[key_cols + ["score"]].rename(columns={"score": score_col})

        merged_df = pd.merge(
            merged_df,
            other_df,
            on=key_cols,
            how="outer",
            validate="one_to_one",
        )

    # Compute averaged score
    score_cols = [f"score_{mk.lower()}" for mk in model_keys]
    merged_df["score"] = sum(weight * merged_df[col] for col in score_cols)
    merged_df["class_pred"] = (merged_df["score"] >= 0.5).astype(int)

    return merged_df


def _get_short_model_label(
    model_key: str,
    llm_model_key: str | None,
    pretty_model_names: Mapping[str, str] | None,
) -> str:
    """Get short label for a model key used in ensemble naming.

    Parameters
    ----------
    model_key : str
        Internal model key.
    llm_model_key : str or None
        Key for the LLM classifier.
    pretty_model_names : mapping or None
        Pretty name mapping.

    Returns
    -------
    str
        Short label (e.g., "Text", "Interactions", "Categorical").
    """
    if model_key == "CollaborativeFilteringClassifier":
        return "Interactions"
    if model_key == "SupervisedTabularClassifier":
        return "Categorical"
    if model_key == "TabularClassifier":
        return "Unsupervised Tabular"
    if llm_model_key is not None and model_key == llm_model_key:
        return "Text"
    if pretty_model_names and model_key in pretty_model_names:
        label = pretty_model_names[model_key]
        # Strip parenthetical suffix like "Text (gpt-5)" -> "Text"
        if " (" in label:
            return label.split(" (")[0]
        return label
    return model_key


# Canonical order for ensemble naming: Text first, then Interactions, then Categorical, then alphabetical
ENSEMBLE_LABEL_ORDER: tuple[str, ...] = ("Text", "Interactions", "Categorical")


def _canonicalize_ensemble_name(labels: Sequence[str]) -> str:
    """Sort labels into canonical order for consistent ensemble naming.

    Parameters
    ----------
    labels : sequence of str
        Model labels to combine into an ensemble name.

    Returns
    -------
    str
        Canonical ensemble name with labels in consistent order.
    """
    def sort_key(label: str) -> tuple[int, str]:
        if label in ENSEMBLE_LABEL_ORDER:
            return (ENSEMBLE_LABEL_ORDER.index(label), label)
        return (len(ENSEMBLE_LABEL_ORDER), label)

    sorted_labels = sorted(labels, key=sort_key)
    return " + ".join(sorted_labels)


def build_ensembles(
    model_preds: Mapping[str, pd.DataFrame],
    *,
    llm_model_key: str | None = None,
    exclude_models: Sequence[str] = ("RandomClassifier", "PopularityClassifier"),
    key_cols: Sequence[str] = DEFAULT_ENSEMBLE_KEY_COLS,
    pretty_model_names: Mapping[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build all 2-way and 3-way ensembles from eligible base models.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model name to predictions DataFrame.
    llm_model_key : str or None, default=None
        Key for the LLM classifier.
    exclude_models : sequence of str, default=("RandomClassifier", "PopularityClassifier")
        Model keys to exclude from ensembling.
    key_cols : sequence of str, default=("user_id", "item_id", "num_profile_interactions")
        Columns that form the unique key for merging.
    pretty_model_names : mapping or None, default=None
        Pretty name mapping for labeling ensembles.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Mapping from ensemble name to predictions DataFrame.
    """
    from itertools import combinations

    # Filter eligible models (exclude Random, Popularity, and existing ensembles)
    eligible_keys = [
        key for key in model_preds
        if key not in exclude_models and "+" not in key
    ]

    ensembles: dict[str, pd.DataFrame] = {}

    # 2-way combinations
    for model_a, model_b in combinations(eligible_keys, 2):
        label_a = _get_short_model_label(model_a, llm_model_key, pretty_model_names)
        label_b = _get_short_model_label(model_b, llm_model_key, pretty_model_names)
        ensemble_name = _canonicalize_ensemble_name([label_a, label_b])

        try:
            ensemble_df = create_ensemble_predictions(
                model_preds,
                [model_a, model_b],
                ensemble_name=ensemble_name,
                key_cols=key_cols,
            )
            ensembles[ensemble_name] = ensemble_df
        except Exception as e:
            print(f"Warning: failed to create ensemble {ensemble_name}: {e}")

    # 3-way combinations
    for model_a, model_b, model_c in combinations(eligible_keys, 3):
        label_a = _get_short_model_label(model_a, llm_model_key, pretty_model_names)
        label_b = _get_short_model_label(model_b, llm_model_key, pretty_model_names)
        label_c = _get_short_model_label(model_c, llm_model_key, pretty_model_names)
        ensemble_name = _canonicalize_ensemble_name([label_a, label_b, label_c])

        try:
            ensemble_df = create_ensemble_predictions(
                model_preds,
                [model_a, model_b, model_c],
                ensemble_name=ensemble_name,
                key_cols=key_cols,
            )
            ensembles[ensemble_name] = ensemble_df
        except Exception as e:
            print(f"Warning: failed to create ensemble {ensemble_name}: {e}")

    return ensembles


def augment_bundle_with_ensembles(
    bundle: "ResultsBundle",
    *,
    exclude_models: Sequence[str] = ("RandomClassifier", "PopularityClassifier"),
) -> "ResultsBundle":
    """Augment a results bundle with ensemble predictions and styles.

    Parameters
    ----------
    bundle : ResultsBundle
        Existing results bundle.
    exclude_models : sequence of str, default=("RandomClassifier", "PopularityClassifier")
        Model keys to exclude from ensembling.

    Returns
    -------
    ResultsBundle
        Updated bundle with ensemble predictions and styles added.
    """
    ensembles = build_ensembles(
        bundle.model_predictions,
        llm_model_key=bundle.llm_model_key,
        exclude_models=exclude_models,
        pretty_model_names=bundle.pretty_model_names,
    )

    # Merge ensemble predictions into model_predictions
    for ensemble_name, ensemble_df in ensembles.items():
        bundle.model_predictions[ensemble_name] = ensemble_df

    # Update pretty_model_names for ensembles (ensemble name is already pretty)
    for ensemble_name in ensembles:
        bundle.pretty_model_names[ensemble_name] = ensemble_name

    # Update model styles for ensembles
    for ensemble_name in ensembles:
        # Color from palette
        if ensemble_name in DEFAULT_MODEL_PALETTE:
            bundle.model_color[ensemble_name] = to_rgb(DEFAULT_MODEL_PALETTE[ensemble_name])
        else:
            # Fallback to a default color
            bundle.model_color[ensemble_name] = to_rgb("#888888")

        # Line style
        if ensemble_name in DEFAULT_MODEL_LINESTYLES:
            bundle.model_line_style[ensemble_name] = DEFAULT_MODEL_LINESTYLES[ensemble_name]
        else:
            bundle.model_line_style[ensemble_name] = "--"

        # Marker
        if ensemble_name in DEFAULT_MODEL_MARKERS:
            bundle.model_marker[ensemble_name] = DEFAULT_MODEL_MARKERS[ensemble_name]
        else:
            bundle.model_marker[ensemble_name] = "+"

    return bundle


def build_pretty_model_names(
    *,
    llm_model_key: str | None,
    llm_model_name: str | None,
    extra_names: Mapping[str, str] | None = None,
) -> OrderedDict[str, str]:
    """Build a pretty-label mapping for common classifiers.

    Parameters
    ----------
    llm_model_key : str or None
        Classifier key for the LLM model.
    llm_model_name : str or None
        Human-readable model name for the LLM.
    extra_names : mapping or None, default=None
        Extra model labels to include or override.

    Returns
    -------
    collections.OrderedDict
        Ordered mapping from model key to pretty label.
    """
    pretty_names = OrderedDict(DEFAULT_PRETTY_MODEL_NAMES)

    if llm_model_key is not None:
        llm_label = f"Text ({llm_model_name})" if llm_model_name else "Text"
        pretty_names[llm_model_key] = llm_label

    if extra_names:
        for key, value in extra_names.items():
            pretty_names[key] = value

    return pretty_names


def normalize_pretty_model_names(
    model_names: Iterable[str],
    *,
    pretty_names: Mapping[str, str] | None = None,
) -> OrderedDict[str, str]:
    """Normalize pretty names to include all model keys.

    Parameters
    ----------
    model_names : iterable of str
        Model keys that must be present in the output mapping.
    pretty_names : mapping or None, default=None
        Optional mapping of model keys to labels.

    Returns
    -------
    collections.OrderedDict
        Ordered mapping that includes all model names.
    """
    normalized: OrderedDict[str, str] = OrderedDict()
    if pretty_names:
        normalized.update(pretty_names)
    for name in model_names:
        if name not in normalized:
            normalized[name] = name
    return normalized


def normalize_model_palette_label(  # noqa: C901  (ported plotting code)
    model_name: str,
    *,
    llm_model_key: str | None = None,
) -> str | None:
    """Normalize a model name into a default palette label.

    Parameters
    ----------
    model_name : str
        Model key name or ensemble name.
    llm_model_key : str or None, default=None
        Key for the LLM classifier, if available.

    Returns
    -------
    str or None
        Palette label if supported, otherwise None.
    """
    if model_name == "PopularityClassifier":
        return "Popularity"
    if model_name == "CollaborativeFilteringClassifier":
        return "Interactions"
    if model_name == "TabularClassifier":
        return "Unsupervised Tabular"
    if model_name == "SupervisedTabularClassifier":
        return "Categorical"
    if llm_model_key is not None and model_name == llm_model_key:
        return "Text"

    if "+" not in model_name:
        return None

    tokens = [token for token in model_name.replace(" ", "").split("+") if token]
    mapped_tokens: list[str] = []
    for token in tokens:
        if token in {"Interactions", "CF", "CollaborativeFilteringClassifier"}:
            mapped_tokens.append("Interactions")
        elif token in {"Categorical", "Tabular", "SupervisedTabularClassifier"}:
            mapped_tokens.append("Categorical")
        elif token in {"UnsupervisedTabular", "TabularClassifier"}:
            mapped_tokens.append("Unsupervised Tabular")
        elif token == "Text" or token == "LLM" or (llm_model_key is not None and token == llm_model_key):
            mapped_tokens.append("Text")
        else:
            return None

    label = " + ".join(mapped_tokens)
    return label if label in DEFAULT_MODEL_PALETTE else None


def resolve_model_style_label(
    model_name: str,
    *,
    pretty_model_names: Mapping[str, str] | None = None,
    llm_model_key: str | None = None,
) -> str:
    """Resolve a model name to the style label key.

    Parameters
    ----------
    model_name : str
        Model key name or ensemble name.
    pretty_model_names : mapping or None, default=None
        Mapping from model key to pretty label.
    llm_model_key : str or None, default=None
        Key for the LLM classifier, if available.

    Returns
    -------
    str
        Style label used for lookups in style dictionaries.
    """
    palette_label = normalize_model_palette_label(model_name, llm_model_key=llm_model_key)
    if palette_label is not None:
        return palette_label
    if pretty_model_names is not None and model_name in pretty_model_names:
        return pretty_model_names[model_name]
    return model_name


def filter_models_for_plotting(
    model_preds: Mapping[str, pd.DataFrame],
    model_results: Mapping[str, dict],
    *,
    llm_model_key: str | None = None,
    include_models: Iterable[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Filter model outputs to the default plotting set.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model name to predictions DataFrame.
    model_results : mapping
        Mapping from model name to evaluation results.
    llm_model_key : str or None, default=None
        Key for the LLM classifier, if available.
    include_models : iterable of str or None, default=None
        Explicit model keys to include. If None, uses the default palette
        allowlist.

    Returns
    -------
    tuple
        (filtered_model_preds, filtered_model_results).
    """
    if include_models is not None:
        selected = list(include_models)
        missing = [name for name in selected if name not in model_preds]
        if missing:
            raise KeyError(f"Missing models in predictions: {missing}")
    else:
        selected = [
            name
            for name in model_preds
            if normalize_model_palette_label(name, llm_model_key=llm_model_key) in DEFAULT_MODEL_PALETTE
        ]

    filtered_preds = {name: model_preds[name] for name in selected}
    filtered_results = {name: model_results[name] for name in selected if name in model_results}
    return filtered_preds, filtered_results


def build_model_style_maps(
    model_names: Iterable[str],
    *,
    pretty_model_names: Mapping[str, str] | None = None,
    llm_model_key: str | None = None,
    palette_name: str = "tab10",
) -> tuple[dict[str, tuple], dict[str, str]]:
    """Build default color and line-style mappings for models.

    Parameters
    ----------
    model_names : iterable of str
        Model keys used for plotting.
    pretty_model_names : mapping or None, default=None
        Optional ordered mapping used to prioritize colors.
    llm_model_key : str or None, default=None
        Key for the LLM classifier, if available.
    palette_name : str, default="tab10"
        Seaborn palette name to use.

    Returns
    -------
    tuple
        (model_color, model_line_style) dictionaries.
    """
    ordered_names = list(
        normalize_pretty_model_names(model_names, pretty_names=pretty_model_names).keys()
    )

    preferred_order = [
        llm_model_key,
        "CollaborativeFilteringClassifier",
        "SupervisedTabularClassifier",
        "RandomClassifier",
        "PopularityClassifier",
        "TabularClassifier",
    ]
    color_order = [name for name in preferred_order if name in ordered_names]
    color_order += [name for name in ordered_names if name not in color_order]

    model_color: dict[str, tuple] = {}
    for name in color_order:
        palette_label = normalize_model_palette_label(name, llm_model_key=llm_model_key)
        if palette_label is not None:
            model_color[name] = to_rgb(DEFAULT_MODEL_PALETTE[palette_label])

    palette = sns.color_palette(palette_name, n_colors=max(len(color_order), 5))
    palette_idx = 0
    for name in color_order:
        if name not in model_color:
            model_color[name] = palette[palette_idx % len(palette)]
            palette_idx += 1

    model_line_style: dict[str, str] = {}
    for idx, name in enumerate(color_order):
        style_label = resolve_model_style_label(
            name, pretty_model_names=pretty_model_names, llm_model_key=llm_model_key
        )
        if style_label in DEFAULT_MODEL_LINESTYLES and DEFAULT_MODEL_LINESTYLES[style_label] is not None:
            model_line_style[name] = DEFAULT_MODEL_LINESTYLES[style_label]
        else:
            model_line_style[name] = DEFAULT_LINESTYLES_LIST[idx % len(DEFAULT_LINESTYLES_LIST)]

    return model_color, model_line_style


def build_model_markers(
    model_names: Iterable[str],
    *,
    pretty_model_names: Mapping[str, str] | None = None,
    llm_model_key: str | None = None,
    markers: Sequence[str] | None = None,
) -> dict[str, str]:
    """Build a marker mapping for model names.

    Parameters
    ----------
    model_names : iterable of str
        Model keys.
    pretty_model_names : mapping or None, default=None
        Optional pretty label mapping used for marker lookups.
    llm_model_key : str or None, default=None
        Key for the LLM classifier, if available.
    markers : sequence of str or None, default=None
        Marker sequence to cycle through.

    Returns
    -------
    dict[str, str]
        Mapping from model name to marker.
    """
    marker_cycle = DEFAULT_MARKERS_LIST if markers is None else list(markers)
    model_markers: dict[str, str] = {}
    for name in model_names:
        style_label = resolve_model_style_label(
            name, pretty_model_names=pretty_model_names, llm_model_key=llm_model_key
        )
        if style_label in DEFAULT_MODEL_MARKERS:
            model_markers[name] = DEFAULT_MODEL_MARKERS[style_label]

    cycle_idx = 0
    for name in model_names:
        if name not in model_markers:
            model_markers[name] = marker_cycle[cycle_idx % len(marker_cycle)]
            cycle_idx += 1

    return model_markers


def ensure_style_maps(
    model_names: Iterable[str],
    *,
    pretty_model_names: Mapping[str, str] | None = None,
    llm_model_key: str | None = None,
    model_color: Mapping[str, tuple] | None = None,
    model_line_style: Mapping[str, str] | None = None,
    model_marker: Mapping[str, str] | None = None,
    palette_name: str = "tab10",
) -> tuple[dict[str, tuple], dict[str, str], dict[str, str]]:
    """Ensure style mappings cover all model names.

    Parameters
    ----------
    model_names : iterable of str
        Model keys.
    pretty_model_names : mapping or None, default=None
        Ordered mapping used to prioritize colors.
    llm_model_key : str or None, default=None
        Key for the LLM classifier, if available.
    model_color : mapping or None, default=None
        Existing color mapping.
    model_line_style : mapping or None, default=None
        Existing line-style mapping.
    model_marker : mapping or None, default=None
        Existing marker mapping.
    palette_name : str, default="tab10"
        Palette name to use when adding missing colors.

    Returns
    -------
    tuple
        (model_color, model_line_style, model_marker) with all keys covered.
    """
    model_names = list(model_names)
    base_colors, base_styles = build_model_style_maps(
        model_names, pretty_model_names=pretty_model_names, llm_model_key=llm_model_key, palette_name=palette_name
    )
    colors = dict(base_colors if model_color is None else model_color)
    styles = dict(base_styles if model_line_style is None else model_line_style)
    markers = dict(
        build_model_markers(
            model_names,
            pretty_model_names=pretty_model_names,
            llm_model_key=llm_model_key,
        )
        if model_marker is None
        else model_marker
    )

    palette = sns.color_palette(palette_name, n_colors=max(len(model_names), 5))
    for idx, name in enumerate(model_names):
        if name not in colors:
            colors[name] = palette[idx % len(palette)]
        if name not in styles:
            styles[name] = DEFAULT_LINESTYLES_LIST[idx % len(DEFAULT_LINESTYLES_LIST)]
        if name not in markers:
            markers[name] = DEFAULT_MARKERS_LIST[idx % len(DEFAULT_MARKERS_LIST)]

    return colors, styles, markers


def apply_plot_theme(
    *,
    style: str = "whitegrid",
    grid_linestyle: str = "--",
    grid_alpha: float = 0.7,
    rc: Mapping[str, object] | None = None,
) -> None:
    """Apply a consistent seaborn theme for plots.

    Parameters
    ----------
    style : str, default="whitegrid"
        Seaborn style name.
    grid_linestyle : str, default="--"
        Line style for grid lines.
    grid_alpha : float, default=0.7
        Alpha for grid lines.
    rc : mapping or None, default=None
        Extra rc parameters to pass to seaborn.

    Returns
    -------
    None
        This function mutates seaborn's global theme state.
    """
    rc_values = {"grid.linestyle": grid_linestyle, "grid.alpha": grid_alpha}
    if rc:
        rc_values.update(rc)
    sns.set_theme(style=style, rc=rc_values)


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """Sanitize a name for use in a figure file name: "_" becomes "-" and other characters "_" (unlike
    llms_for_md.pipeline.commons.sanitize_name, used for results file names)."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]

    name = re.sub("[_]", "-", name)
    name = re.sub(r"[^a-zA-Z0-9-]", "_", name.lower())
    return name


def save_fig(
    fig: plt.Figure,
    name: str,
    *,
    images_dir: Path,
    eval_split: str | None = None,
    prefix: str = "all-together",
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
    bbox_inches: str = "tight",
    verbose: bool = True,
) -> plt.Figure:
    """Save a figure to the images directory.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        Base name for the file.
    images_dir : pathlib.Path
        Output directory for plot files.
    eval_split : str or None, default=None
        Optional evaluation split suffix.
    prefix : str, default="all-together"
        Prefix to prepend to the filename.
    dpi : int, default=300
        Resolution for saved figures.
    formats : sequence of str, default=("png", "pdf")
        File formats to write.
    bbox_inches : str, default="tight"
        Matplotlib bbox_inches parameter.
    verbose : bool, default=True
        Whether to print saved file paths.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure object, for convenience.
    """
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_name(name)
    file_base = f"{prefix}_{safe_name}"
    if eval_split:
        file_base = f"{file_base}.{eval_split}"

    for fmt in formats:
        out_path = images_dir / f"{file_base}.{fmt}"
        fig.savefig(out_path, dpi=dpi, bbox_inches=bbox_inches)
        if verbose:
            print(f"Saved plot to {out_path.as_posix()}")

    return fig


def _load_parallel_val_results(results_root_dir: Path) -> list[dict] | None:
    """Locate the parallel ``validation/`` directory and parse its eval stats.

    Used by :func:`load_results_bundle` to enable cross-split (val→test)
    selection of the best SupTab/LLM variant inside
    :func:`build_model_results`.

    Walks up the path looking for an ancestor directory whose name is
    ``test`` (or ``train``); the parallel validation dir is the same path
    with that ancestor renamed to ``validation``.  When the bundle is
    already a validation bundle (or no parallel directory exists), returns
    ``None`` so that ``build_model_results`` falls back to using the
    in-bundle metric (which, for a validation bundle, *is* the validation
    metric).
    """
    p = Path(results_root_dir).resolve()
    parts = list(p.parts)
    # Walk down from the deepest ancestor so the closest "test" wins.
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in ("test", "train"):
            val_path = Path(*parts[:i], "validation", *parts[i + 1:])
            if val_path.is_dir():
                try:
                    return find_and_parse_result_files(val_path)
                except Exception:
                    return None
            return None
        if parts[i] == "validation":
            return None  # already a validation bundle
    return None


def load_results_bundle(
    *,
    dataset_name: str | Path,
    results_base_dir: str | Path | None = None,
    images_base_dir: str | Path | None = None,
    create_images_dir: bool = True,
    pretty_model_names: Mapping[str, str] | None = None,
    include_models: Iterable[str] | None = None,
    llm_key_substring: str = "UserItemInteractionLLMClassifier",
    selection_metric: str = "user_wise_auc",
) -> ResultsBundle:
    """Load results and metadata into a reusable bundle.

    Parameters
    ----------
    dataset_name : str or pathlib.Path
        Dataset key or results directory path.
    results_base_dir : str or pathlib.Path or None, default=None
        Base directory for results paths.
    images_base_dir : str or pathlib.Path or None, default=None
        Base directory for image outputs.
    create_images_dir : bool, default=True
        Whether to create the images directory.
    pretty_model_names : mapping or None, default=None
        Optional pretty label mapping to use.
    include_models : iterable of str or None, default=None
        Explicit model keys to include. If None, uses the default palette
        allowlist.
    llm_key_substring : str, default="UserItemInteractionLLMClassifier"
        Substring used to identify the LLM classifier.

    Returns
    -------
    ResultsBundle
        Populated results bundle for plotting.
    """
    results_base_dir = resolve_results_base_dir(results_base_dir)
    results_root_dir = resolve_results_dir(dataset_name, results_base_dir=results_base_dir)
    results_list = find_and_parse_result_files(results_root_dir)
    val_results_list = _load_parallel_val_results(results_root_dir)
    for result in [*results_list, *(val_results_list or [])]:  # SeveralRuns: a selection links run folders
        run_eval_stats(Path(result["eval_stats_path"]).parent)

    # When loading a non-validation bundle (e.g. test/all-selected-models),
    # also load the parallel validation directory's eval_stats so that
    # ``build_model_results`` can pick the SupTab/LLM variant whose
    # *validation* metric is best — instead of the variant whose own
    # in-bundle (test) metric happens to be best, which would bias
    # selection on the evaluation split.
    model_results = build_model_results(
        results_list,
        val_results_list=val_results_list,
        selection_metric=selection_metric,
    )
    model_preds = load_model_predictions(model_results)

    model_results, model_preds = normalize_llm_model_keys(
        model_results,
        model_preds,
        llm_key_suffix=llm_key_substring,
        canonical_key=llm_key_substring,
    )

    eval_split = infer_eval_split(model_results)
    inferred_dataset_name = infer_data_name_from_results_dir(results_root_dir)
    llm_model_key, llm_model_name = infer_llm_model_details(
        model_results, llm_key_substring=llm_key_substring
    )

    model_preds, model_results = filter_models_for_plotting(
        model_preds,
        model_results,
        llm_model_key=llm_model_key,
        include_models=include_models,
    )

    pretty_names = normalize_pretty_model_names(
        model_preds.keys(),
        pretty_names=pretty_model_names
        or build_pretty_model_names(
            llm_model_key=llm_model_key, llm_model_name=llm_model_name
        ),
    )

    model_color, model_line_style = build_model_style_maps(
        model_preds.keys(), pretty_model_names=pretty_names, llm_model_key=llm_model_key
    )
    model_marker = build_model_markers(
        model_preds.keys(),
        pretty_model_names=pretty_names,
        llm_model_key=llm_model_key,
    )
    images_dir = resolve_images_dir(
        results_root_dir,
        images_base_dir=images_base_dir,
        results_base_dir=results_base_dir,
        create=create_images_dir,
    )
    # imgs dir mirrors the results path, so the `_sel-<slug>` suffix on the
    # source dir (set by summarize_best_results.py / _auto_suffix_variants)
    # propagates automatically — no extra stamping needed here.

    return ResultsBundle(
        dataset_name=inferred_dataset_name,
        results_root_dir=results_root_dir,
        results_base_dir=results_base_dir,
        images_dir=images_dir,
        results_list=results_list,
        model_results=model_results,
        model_predictions=model_preds,
        eval_split=eval_split,
        llm_model_key=llm_model_key,
        llm_model_name=llm_model_name,
        pretty_model_names=pretty_names,
        model_color=model_color,
        model_line_style=model_line_style,
        model_marker=model_marker,
    )


def per_user_metric(df: pd.DataFrame, metric_name: str) -> pd.Series:
    """Compute per-user metric values.

    Parameters
    ----------
    df : pandas.DataFrame
        Predictions DataFrame with a `user_id` column.
    metric_name : str
        Metric name supported by `get_metric_fn`.

    Returns
    -------
    pandas.Series
        Series indexed by user id with metric scores.
    """
    metric_fn = get_metric_fn(metric_name)
    scores = {}
    for uid, group in df.groupby("user_id"):
        scores[uid] = metric_fn(group)
    return pd.Series(scores, name=metric_name)


def setup_dominance_axes(
    ax: plt.Axes,
    aligned: pd.DataFrame,
    ref_label: str,
    cmp_label: str,
    *,
    title: str = "Per-user dominance plot (ROC AUC)",
) -> list[float]:
    """Configure axes for the dominance plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to update.
    aligned : pandas.DataFrame
        DataFrame with `roc_ref` and `roc_cmp` columns.
    ref_label : str
        Label for the reference model.
    cmp_label : str
        Label for the comparison model.
    title : str, default="Per-user dominance plot (ROC AUC)"
        Plot title.

    Returns
    -------
    list[float]
        Axis limits [min, max].
    """
    lims = [
        min(aligned["roc_ref"].min(), aligned["roc_cmp"].min()),
        max(aligned["roc_ref"].max(), aligned["roc_cmp"].max()),
    ]
    ax.plot(lims, lims, color="gray", lw=1, linestyle="--")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", "box")
    ax.set_xlabel(ref_label)
    ax.set_ylabel(cmp_label)
    ax.set_title(title)
    return lims


def _order_model_preds(
    model_preds: Mapping[str, pd.DataFrame],
    pretty_model_names: Mapping[str, str],
    *,
    reverse: bool = False,
) -> list[tuple[str, pd.DataFrame]]:
    """Order model predictions by pretty name order then remaining.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model name to predictions DataFrame.
    pretty_model_names : mapping
        Ordered mapping of model names.
    reverse : bool, default=False
        Whether to reverse the resulting list.

    Returns
    -------
    list[tuple[str, pandas.DataFrame]]
        Ordered list of (model_name, preds_df).
    """
    sorted_models = [(name, model_preds[name]) for name in pretty_model_names.keys() if name in model_preds]
    remaining_models = [(name, model_preds[name]) for name in model_preds.keys() if name not in pretty_model_names]
    ordered = sorted_models + remaining_models
    return list(reversed(ordered)) if reverse else ordered


def plot_models_performance_by_number_of_interactions_moving_average(  # noqa: C901  (ported plotting code)
    model_preds: Mapping[str, pd.DataFrame],
    *,
    metric_name: str = "roc_auc",
    max_interactions: int = 50,
    plot_user_counts: bool = False,
    savefig: bool = True,
    fig_ax: tuple[plt.Figure, plt.Axes] | None = None,
    legend_loc: str = "lower right",
    window_size: int = 5,
    plot_scatter_line: bool = True,
    plot_scatter: bool = True,
    shade_between_models: tuple[str, str] | None = None,
    shade_color: str = "#f8d7da",
    shade_alpha: float = 0.35,
    shade_label: str | None = None,
    shade_zorder: int = 0,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = "Preference Predictability vs. User Profile Length",
    pretty_model_names: Mapping[str, str] | None = None,
    model_color: Mapping[str, tuple] | None = None,
    model_line_style: Mapping[str, str] | None = None,
    model_marker: Mapping[str, str] | None = None,
    tick_value_to_color: Mapping[float, tuple] | None = None,
    images_dir: Path | None = None,
    eval_split: str | None = None,
) -> tuple[plt.Axes, ...]:
    """Plot metric vs. number of interactions using a moving average.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model names to prediction DataFrames.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    max_interactions : int, default=50
        Maximum number of interactions to plot.
    plot_user_counts : bool, default=False
        Whether to plot user counts on a secondary axis.
    savefig : bool, default=True
        Whether to save the figure.
    fig_ax : tuple or None, default=None
        Existing (fig, ax) tuple to plot on.
    legend_loc : str, default="upper left"
        Legend location.
    window_size : int, default=5
        Size of the moving average window.
    plot_scatter_line : bool, default=True
        Whether to draw a line through scatter points.
    plot_scatter : bool, default=True
        Whether to draw scatter points.
    shade_between_models : tuple[str, str] or None, default=None
        Pair of model names to shade between using their moving-average
        curves. Uses model keys as provided in ``model_preds``.
    shade_color : str, default="#f8d7da"
        Fill color used for shading.
    shade_alpha : float, default=0.35
        Alpha value for the shaded region.
    shade_label : str or None, default=None
        Optional label for the shaded region. If None, the region is not
        added to the legend.
    shade_zorder : int, default=0
        Matplotlib z-order for the shaded region.
    ylim : tuple of float or None, default=None
        Y-axis limits.
    figsize : tuple of float or None, default=None
        Figure size.
    title : str, default="Preference Predictability vs. User Profile Length"
        Plot title. Use ``None`` to omit the title.
    pretty_model_names : mapping or None, default=None
        Mapping from model key to label.
    model_color : mapping or None, default=None
        Mapping from model key to color.
    model_line_style : mapping or None, default=None
        Mapping from model key to line style.
    model_marker : mapping or None, default=None
        Mapping from model key to marker.
    tick_value_to_color : mapping or None, default=None
        Mapping from tick values to colors.
    images_dir : pathlib.Path or None, default=None
        Directory for saving plots when savefig is True.
    eval_split : str or None, default=None
        Optional eval split suffix for saved plots.

    Returns
    -------
    tuple
        Axis objects (ax1,) or (ax1, ax2) if plot_user_counts is True.
    """
    metric_fn = get_metric_fn(metric_name)

    window_user_count_df = pd.concat(model_preds.values(), ignore_index=True)
    window_user_count_df = window_user_count_df.drop_duplicates(subset=["user_id", "num_profile_interactions"])

    window_half = window_size // 2
    unique_users_moving_avg = []
    for k in range(1, max_interactions + 1):
        window_start = max(1, k - window_half)
        window_end = min(max_interactions, k + window_half)
        window_users = window_user_count_df[
            (window_user_count_df["num_profile_interactions"] >= window_start)
            & (window_user_count_df["num_profile_interactions"] <= window_end)
        ]["user_id"].nunique()
        unique_users_moving_avg.append({"num_profile_interactions": k, "window_users": window_users})

    unique_users_df = pd.DataFrame(unique_users_moving_avg)

    if figsize is None:
        figsize = (6, 3.5) if len(model_preds) <= 8 else (7.5, 4)

    if fig_ax is None:
        fig, ax1 = plt.subplots(figsize=figsize, dpi=300)
    else:
        fig, ax1 = fig_ax

    pretty_model_names = normalize_pretty_model_names(model_preds.keys(), pretty_names=pretty_model_names)
    model_color, model_line_style, model_marker = ensure_style_maps(
        model_preds.keys(),
        pretty_model_names=pretty_model_names,
        model_color=model_color,
        model_line_style=model_line_style,
        model_marker=model_marker,
    )
    model_preds_list = _order_model_preds(model_preds, pretty_model_names, reverse=True)
    model_curve_data: dict[str, pd.DataFrame] = {}

    for model_name, df in model_preds_list:
        metric_list = []
        for _, group in df.groupby("user_id"):
            num_interactions = group["num_profile_interactions"].iloc[0]
            metric_value = metric_fn(group)
            metric_list.append((num_interactions, metric_value))

        if not metric_list:
            raise RuntimeError("Empty metric list for model predictions.")

        metric_df = pd.DataFrame(metric_list, columns=["num_profile_interactions", "metric_score"])

        scatter_agg_data = []
        for k in range(metric_df["num_profile_interactions"].min(), max_interactions + 1):
            window_start = max(metric_df["num_profile_interactions"].min(), k - window_half)
            window_end = min(max_interactions, k + window_half)
            window_data = metric_df[
                (metric_df["num_profile_interactions"] >= window_start)
                & (metric_df["num_profile_interactions"] <= window_end)
            ]
            if len(window_data) > 0:
                scatter_agg_data.append(
                    {
                        "num_profile_interactions": k,
                        "metric_score": window_data["metric_score"].mean(),
                        "weight": len(window_data),
                    }
                )

        scatter_agg_data = pd.DataFrame(scatter_agg_data)
        pretty_model_name = pretty_model_names.get(model_name, model_name)
        model_curve_data[model_name] = scatter_agg_data[["num_profile_interactions", "metric_score"]].copy()

        if plot_scatter:
            ax1.scatter(
                scatter_agg_data["num_profile_interactions"],
                scatter_agg_data["metric_score"],
                color=model_color[model_name],
                marker=model_marker[model_name],
                alpha=0.3,
                s=10 if plot_scatter_line else 30,
                label="_nolegend_",
            )

        if plot_scatter_line:
            ax1.plot(
                scatter_agg_data["num_profile_interactions"],
                scatter_agg_data["metric_score"],
                color=model_color[model_name],
                linestyle=model_line_style[model_name],
                label=pretty_model_name,
                linewidth=1 if plot_scatter else 2,
                alpha=0.8,
            )

    if shade_between_models is not None:
        missing = [name for name in shade_between_models if name not in model_curve_data]
        if missing:
            raise KeyError(f"Missing models required for shading: {missing}")

        model_a, model_b = shade_between_models
        curve_a = model_curve_data[model_a]
        curve_b = model_curve_data[model_b]
        merged = pd.merge(
            curve_a,
            curve_b,
            on="num_profile_interactions",
            how="inner",
            suffixes=("_a", "_b"),
        ).dropna(subset=["metric_score_a", "metric_score_b"])
        if not merged.empty:
            ax1.fill_between(
                merged["num_profile_interactions"],
                merged["metric_score_a"],
                merged["metric_score_b"],
                color=shade_color,
                alpha=shade_alpha,
                label=shade_label or "_nolegend_",
                zorder=shade_zorder,
            )

    ax1.set_xlabel("Profile interactions")
    ax1.set_ylabel(metric_name.replace("_", " ").title())
    if title is not None:
        ax1.set_title(title, y=1.00)

    if plot_user_counts:
        ax2 = ax1.twinx()
        ax2.bar(
            unique_users_df["num_profile_interactions"],
            unique_users_df["window_users"],
            color="gray",
            alpha=0.1,
            label="Users in window",
            width=0.4,
        )
        ax2.set_ylabel("# Users in Window")
        ax2.set_yscale("log")
        ax2.set_ylim(
            max(1, unique_users_df["window_users"].min() / 10),
            unique_users_df["window_users"].max(),
        )
        ax2.grid(False)

    ax1.set_xlim(5 - 0.5, max_interactions + 0.5)

    if metric_name == "roc_auc":
        ax1.set_ylabel("ROC AUC")
        ylim = ylim or (0.60, 0.83)
    elif metric_name == "precision_at_10":
        ax1.set_ylabel("Precision @10")
        ylim = ylim or (0.20, 0.55)
    elif metric_name == "balanced_accuracy":
        ax1.set_ylabel("Balanced Accuracy")
        ylim = ylim or (0.50, 0.75)
    elif metric_name == "ndcg_at_10":
        ax1.set_ylabel("NDCG @10")
        ylim = ylim or (0.20, 0.60)
    elif metric_name == "mean_reciprocal_rank":
        ax1.set_ylabel("MRR")
        ylim = ylim or (0.15, 0.65)
    elif metric_name == "recall_at_10":
        ax1.set_ylabel("Recall @10")
        ylim = ylim or (0.15, 0.65)

    if ylim is not None:
        ax1.set_ylim(*ylim)

    legend_handles = []
    legend_labels = []
    for model_name, _ in model_preds_list:
        color = model_color[model_name]
        linestyle = model_line_style[model_name]
        pretty_name = pretty_model_names.get(model_name, model_name)

        if plot_scatter_line:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle=linestyle,
                    marker=model_marker[model_name],
                    markersize=5,
                    lw=2,
                    label=pretty_name,
                )
            )
        else:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    marker=model_marker[model_name],
                    markersize=6,
                    linestyle="None",
                    label=pretty_name,
                )
            )
        legend_labels.append(pretty_name)

    if len(model_preds_list) > 6:
        plt.legend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper left",
            bbox_to_anchor=(1.15, 1.0),
            framealpha=0.8,
            borderaxespad=0,
        )
        if plot_user_counts:
            handles2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(
                handles2,
                labels2,
                loc="lower left",
                bbox_to_anchor=(1.15, 0.0),
                framealpha=0.8,
                borderaxespad=0,
            )
        plt.tight_layout()
    else:
        plt.legend(handles=legend_handles, labels=legend_labels, loc=legend_loc, framealpha=0.8)

    if savefig and images_dir is not None:
        sanitized_metric = metric_name.replace("_", "-")
        plot_name = (
            f"{len(model_preds_list)}-models_metric-{sanitized_metric}-by-interactions_"
            f"up-to-{max_interactions}-userwise-moving-avg-{window_size}"
        )
        save_fig(fig, plot_name, images_dir=images_dir, eval_split=eval_split)

    return (ax1,) if not plot_user_counts else (ax1, ax2)


def plot_models_performance_in_interaction_windows_barplots(  # noqa: C901  (ported plotting code)
    model_preds: Mapping[str, pd.DataFrame],
    *,
    metric_name: str = "roc_auc",
    windows: list[tuple[str, int, int | float]] | None = None,
    savefig: bool = True,
    fig_ax: tuple[plt.Figure, np.ndarray] | None = None,
    sort_bars: bool = True,
    annotate: bool = False,
    sharey: bool = True,
    ci: int | None = None,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    pretty_model_names: Mapping[str, str] | None = None,
    model_color: Mapping[str, tuple] | None = None,
    images_dir: Path | None = None,
    eval_split: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot barplots of model performance across interaction windows.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model names to prediction DataFrames.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    windows : list of tuple or None, default=None
        List of windows as (label, k_start, k_end). k_end can be np.inf.
    savefig : bool, default=True
        Whether to save the figure.
    fig_ax : tuple or None, default=None
        Existing (fig, axes) tuple to plot on.
    sort_bars : bool, default=True
        Whether to sort bars by performance in the first window.
    annotate : bool, default=False
        Whether to annotate bars with values.
    sharey : bool, default=True
        Whether subplots share the same y-axis.
    ci : int or None, default=None
        Confidence interval percentage for seaborn error bars.
    ylim : tuple of float or None, default=None
        Y-axis limits.
    figsize : tuple of float or None, default=None
        Figure size.
    title : str or None, default=None
        Optional figure title.
    pretty_model_names : mapping or None, default=None
        Mapping from model key to label.
    model_color : mapping or None, default=None
        Mapping from model key to color.
    images_dir : pathlib.Path or None, default=None
        Directory for saving plots when savefig is True.
    eval_split : str or None, default=None
        Optional eval split suffix for saved plots.

    Returns
    -------
    tuple
        (fig, axes) where axes is a 1D array of Axes, one per window.
    """
    if windows is None:
        raise ValueError("windows must be provided")

    metric_fn = get_metric_fn(metric_name)
    pretty_model_names = normalize_pretty_model_names(model_preds.keys(), pretty_names=pretty_model_names)
    ordered_model_preds = _order_model_preds(model_preds, pretty_model_names, reverse=True)
    model_color, _, _ = ensure_style_maps(
        model_preds.keys(),
        pretty_model_names=pretty_model_names,
        model_color=model_color,
    )

    per_model_user_metrics = {}
    for model_name, df in ordered_model_preds:
        rows = []
        for user_id, group in df.groupby("user_id"):
            k = group["num_profile_interactions"].iloc[0]
            score = metric_fn(group)
            rows.append((user_id, k, score))
        if rows:
            per_model_user_metrics[model_name] = pd.DataFrame(rows, columns=["user_id", "k", "metric_score"])

    long_rows = []
    for model_name, user_df in per_model_user_metrics.items():
        pretty_label = pretty_model_names.get(model_name, model_name)
        tmp = user_df.copy()
        tmp["model"] = model_name
        tmp["pretty_label"] = pretty_label
        long_rows.append(tmp)

    if not long_rows:
        raise RuntimeError("No per-user metrics available to plot.")
    long_df = pd.concat(long_rows, ignore_index=True)

    model_by_pretty = {pretty_model_names.get(m, m): m for m, _ in ordered_model_preds}

    if sort_bars and len(windows) > 0:
        _, k0_start, k0_end = windows[0]
        if np.isfinite(k0_end):
            first_msk = (long_df["k"] >= k0_start) & (long_df["k"] <= k0_end)
        else:
            first_msk = long_df["k"] >= k0_start
        first_win = long_df.loc[first_msk & long_df["metric_score"].notna(), ["pretty_label", "metric_score"]]

        means_first = first_win.groupby("pretty_label")["metric_score"].mean().sort_values(ascending=True)
        all_labels = long_df["pretty_label"].drop_duplicates().tolist()

        baseline_labels = [lbl for lbl in means_first.index if "baseline" in lbl.lower()]
        non_baseline_labels = [lbl for lbl in means_first.index if "baseline" not in lbl.lower()]
        global_order = baseline_labels + non_baseline_labels + [
            lbl for lbl in all_labels if lbl not in means_first.index
        ]
    else:
        all_labels = long_df["pretty_label"].drop_duplicates().tolist()
        baseline_labels = [lbl for lbl in all_labels if "baseline" in lbl.lower()]
        non_baseline_labels = [lbl for lbl in all_labels if "baseline" not in lbl.lower()]
        global_order = baseline_labels + non_baseline_labels

    if fig_ax is None:
        if figsize is None:
            figsize = (9, 3) if len(ordered_model_preds) <= 7 else (12, 3.5)
        fig, axes = plt.subplots(1, len(windows), figsize=figsize, dpi=300, sharey=sharey)
    else:
        fig, axes = fig_ax
    if len(windows) == 1:
        axes = np.array([axes])

    ymin, ymax = (0.0, 1.0)
    if ylim is not None:
        ymin, ymax = ylim
    elif metric_name == "roc_auc":
        ymin, ymax = (0.66, 0.75)

    for ax, (window_label, k_start, k_end) in zip(axes, windows):
        if np.isfinite(k_end):
            msk = (long_df["k"] >= k_start) & (long_df["k"] <= k_end)
        else:
            msk = long_df["k"] >= k_start
        win_sub = long_df.loc[msk & long_df["metric_score"].notna()].copy()

        if win_sub.empty:
            ax.set_title(f"{window_label} (no data)")
            ax.set_axis_off()
            continue

        if sort_bars:
            present = set(win_sub["pretty_label"].unique())
            order = [lbl for lbl in global_order if lbl in present]
        else:
            original_order = [m for m, _ in ordered_model_preds]
            label_by_model = (
                win_sub[["model", "pretty_label"]].drop_duplicates().set_index("model")["pretty_label"]
            )
            order = [label_by_model[m] for m in original_order if m in label_by_model.index]

        first_model_for_label = (
            win_sub[["pretty_label", "model"]].drop_duplicates("pretty_label").set_index("pretty_label")["model"]
        )
        palette = {
            lbl: model_color.get(first_model_for_label.get(lbl, model_by_pretty.get(lbl, None)), "C0")
            for lbl in order
        }

        # Visual styling for bars
        bar_kws = {
            "edgecolor": "0.3",
            "linewidth": 0.8,
            "alpha": 0.9,
        }
        err_kws = {
            "linewidth": 1.5,
            "color": "0.2",
        }

        try:
            sns.barplot(
                data=win_sub,
                x="pretty_label",
                y="metric_score",
                hue="pretty_label",
                hue_order=order,
                order=order,
                palette=palette,
                estimator=np.mean,
                errorbar=("ci", ci) if ci is not None else None,
                dodge=False,
                ax=ax,
                capsize=0.2,
                err_kws=err_kws,
                **bar_kws,
            )
        except TypeError:
            sns.barplot(
                data=win_sub,
                x="pretty_label",
                y="metric_score",
                hue="pretty_label",
                hue_order=order,
                order=order,
                palette=palette,
                estimator=np.mean,
                ci=ci,
                dodge=False,
                ax=ax,
                capsize=0.2,
                err_kws=err_kws,
                **bar_kws,
            )

        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8)
        ax.set_axisbelow(True)  # Grid behind bars
        ax.set_title(window_label, fontsize=11, fontweight="medium")
        ax.set_xlabel("")

        if metric_name == "roc_auc":
            ax.set_ylabel("ROC AUC")
        elif metric_name == "balanced_accuracy":
            ax.set_ylabel("Balanced Accuracy")
        elif metric_name == "precision_at_10":
            ax.set_ylabel("Precision @ 10")
        elif metric_name == "ndcg_at_10":
            ax.set_ylabel("NDCG @ 10")
        elif metric_name == "mean_reciprocal_rank":
            ax.set_ylabel("MRR")
        elif metric_name == "recall_at_10":
            ax.set_ylabel("Recall @ 10")

        if annotate:
            means = win_sub.groupby("pretty_label")["metric_score"].mean().reindex(order)
            for idx, (lbl, val) in enumerate(means.items()):
                ax.text(idx, val + 0.001, f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    profile_lengths = []
    for _, lo, hi in windows:
        if np.isfinite(hi):
            profile_lengths.append((lo + hi) // 2)
        else:
            profile_lengths.append(float(lo))
    if title is None:
        fig.suptitle(
            "Predictability of User Preferences by Profile Length",
            y=0.98,
            fontsize=12,
            fontweight="semibold",
        )
    else:
        fig.suptitle(title, y=0.98, fontsize=12, fontweight="semibold")

    legend_handles = []
    legend_labels = []
    for lbl in reversed([lbl for lbl in global_order if lbl in model_by_pretty]):
        model_name = model_by_pretty[lbl]
        col = (model_color or {}).get(model_name, "C0")
        legend_handles.append(mpatches.Patch(facecolor=col, edgecolor="0.3", linewidth=0.8, label=lbl))
        legend_labels.append(lbl)

    fig.tight_layout(rect=[0, 0, 0.82, 0.94])  # Leave space for legend and title
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        ncol=1,
        bbox_to_anchor=(0.99, 0.5),
        loc="center left",
        frameon=True,
        framealpha=0.9,
        edgecolor="0.8",
        fontsize=9,
    )

    if savefig and images_dir is not None:
        labels = []
        for _, s, e in windows:
            if np.isfinite(e):
                labels.append(f"{int(s)}-{int(e)}")
            else:
                labels.append(f"{int(s)}-plus")
        plot_name = (
            f"barplots_{len(ordered_model_preds)}-models_metric-"
            f"{metric_name.replace('_', '-')}_windows_"
            + "_".join(labels)
        )
        save_fig(fig, plot_name, images_dir=images_dir, eval_split=eval_split)

    return fig, axes
