"""Plotting entrypoints that reuse llms_for_md.figures.plotting helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

from llms_for_md.figures import plotting


DEFAULT_MODEL_PLOT_ORDER: list[str] = [
    "Popularity",
    "Interactions",
    "Unsupervised Tabular",
    "Text",
    "Categorical",
    "Text + Interactions",
    "Text + Categorical",
    "Interactions + Categorical",
    "Text + Interactions + Categorical",
]

# Optional score discretization. When enabled (via --discretize-scores),
# per-model "score" columns are rounded to the nearest 1/DISCRETIZATION_LEVELS
# at bundle-load time. This is a `num_thresholds=10`
# step (11 bins: 0.0, 0.1, ..., 1.0) used to avoid disadvantaging the LLM
# when it emits coarse probabilities.
DISCRETIZE_SCORES: bool = False
DISCRETIZATION_LEVELS: int = 10

# Optional override for the imgs/ base directory (used e.g. to stash the
# --discretize-scores re-render under imgs/discretized_scores/ without
# touching the canonical imgs/ tree).
IMAGES_BASE_DIR_OVERRIDE: Path | None = None

# Legend relabels applied by the paper plots: the zero-shot LLM row is
# shown as plain "Text". gpt-5 is the default; ``register_text_llm_names``
# (CLI ``--llm-model-names``) adds other LLMs, e.g. ``bifrost/gpt-6.1-sol``.
TEXT_LABEL_OVERRIDES: dict[str, str] = {"Text (gpt-5)": "Text"}


def register_text_llm_names(model_names: Iterable[str] | None) -> None:
    """Relabel ``Text (<model>)`` as ``Text`` for each LLM ``model_name``.

    Accepts full model names (``bifrost/gpt-6.1-sol``) or the short form
    shown in labels (``gpt-6.1-sol``); the provider prefix is stripped the
    same way ``plotting.infer_llm_model_details`` does.
    """
    for name in model_names or ():
        short = name.split("/", maxsplit=1)[1] if "/" in name else name
        TEXT_LABEL_OVERRIDES[f"Text ({short})"] = "Text"


# The standalone plotting helpers default to AUC. The paper reproduction
# script selects by validation NDCG@10 via --selection-metric.
SELECTION_METRIC_OVERRIDE: str = "user_wise_auc"

# Display labels for the per-user metric columns rendered on y-axes.
_METRIC_YLABELS: dict[str, str] = {
    "roc_auc": "ROC AUC",
    "balanced_accuracy": "Balanced Accuracy",
    "ndcg_at_10": "NDCG@10",
    "precision_at_10": "Precision@10",
    "mean_reciprocal_rank": "MRR",
    "recall_at_10": "Recall@10",
}


def _metric_ylabel(metric_name: str, eval_split: str | None = None) -> str:
    """Y-axis label for ``metric_name``, prefixed with the eval split
    ("Test NDCG@10" / "Validation ROC AUC") when ``eval_split`` is given."""
    label = _METRIC_YLABELS.get(metric_name, metric_name.replace("_", " ").title())
    prefix = {"test": "Test ", "validation": "Validation "}.get(eval_split or "", "")
    return f"{prefix}{label}"


def _apply_score_discretization(
    bundle: plotting.ResultsBundle,
    *,
    only_keys: Iterable[str] | None = None,
) -> plotting.ResultsBundle:
    targets = set(only_keys) if only_keys is not None else None
    for model_name, df in bundle.model_predictions.items():
        if targets is not None and model_name not in targets:
            continue
        if "score" not in df.columns:
            continue
        df["score_continuous"] = df["score"]
        df["score"] = (df["score"] * DISCRETIZATION_LEVELS).round() / DISCRETIZATION_LEVELS
        df["class_pred"] = (df["score"] >= 0.5).astype(int)
    return bundle


def _augment_bundle_with_ensembles(bundle: plotting.ResultsBundle) -> plotting.ResultsBundle:
    """Wrap plotting.augment_bundle_with_ensembles to also discretize the
    newly-created ensemble scores when --discretize-scores is active."""
    pre_keys = set(bundle.model_predictions.keys())
    bundle = plotting.augment_bundle_with_ensembles(bundle)
    if DISCRETIZE_SCORES:
        new_keys = set(bundle.model_predictions.keys()) - pre_keys
        if new_keys:
            _apply_score_discretization(bundle, only_keys=new_keys)
    return bundle


def load_results_bundle(
    *,
    dataset_name: str | Path,
    results_base_dir: str | Path | None = None,
    images_base_dir: str | Path | None = None,
    create_images_dir: bool = True,
    include_models: Iterable[str] | None = None,
    selection_metric: str | None = None,
) -> plotting.ResultsBundle:
    """Load results bundle using the shared helpers.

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
    include_models : iterable of str or None, default=None
        Explicit model keys to include. If None, uses the default palette
        allowlist.

    Returns
    -------
    ResultsBundle
        Parsed results bundle object.
    """
    if images_base_dir is None and IMAGES_BASE_DIR_OVERRIDE is not None:
        images_base_dir = IMAGES_BASE_DIR_OVERRIDE
    effective_selection = (selection_metric
                           if selection_metric is not None
                           else SELECTION_METRIC_OVERRIDE)
    bundle = plotting.load_results_bundle(
        dataset_name=dataset_name,
        results_base_dir=results_base_dir,
        images_base_dir=images_base_dir,
        create_images_dir=create_images_dir,
        include_models=include_models,
        selection_metric=effective_selection,
    )
    if DISCRETIZE_SCORES:
        bundle = _apply_score_discretization(bundle)
    return bundle


def _apply_variant(dataset: str, variant: str | None) -> str | Path:
    """Rewrite a dataset shorthand to point at a specific results variant
    (e.g. ``all-selected-models_sel-mrr`` or
    ``all-selected-models-cf-train-interactions-1M_sel-auc``).

    Returns the dataset key unchanged when ``variant`` is falsy (lets
    ``resolve_results_dir`` use the dict's default suffix). Otherwise
    constructs an absolute Path under the dataset's ``<split>/<variant>/``
    subfolder, bypassing the dict's default variant component.
    """
    if not variant:
        return dataset
    dataset_key = dataset
    split = "validation"
    if dataset.endswith("_test"):
        dataset_key = dataset[:-5]
        split = "test"
    subdirs = plotting.get_dataset_results_subdirs()
    if dataset_key not in subdirs:
        return dataset
    base_path = subdirs[dataset_key]
    ds_full_name = base_path.parts[0]
    base_dir = plotting.resolve_results_base_dir()
    return base_dir / ds_full_name / split / variant


def _auto_suffix_variants(variants: Sequence[str],
                          selection_metric: str) -> list[str]:
    """Stamp ``_sel-<slug>`` onto each variant name based on selection metric.

    Idempotent: variants that already end with the matching ``_sel-<slug>``
    pass through unchanged, so users may pass either the bare base name
    (``all-selected-models-cf-train-interactions-1M``) or the already-stamped
    form (``all-selected-models-cf-train-interactions-1M_sel-mrr``).

    The same convention drives ``scripts/results/summarize_best_results.py``
    (auto-suffixes ``--symlinks-dir`` by ``--metric``) so the symlink dirs
    on disk and the variant names this script asks for stay in sync.
    """
    from llms_for_md.utils.user_wise_metrics import selected_models_dirname
    return [selected_models_dirname(v, selection_metric) for v in variants]


def _warn_if_inferred_selection_mismatch(
    helper_name: str, *datasets: str
) -> None:
    """Print an ERROR when a caveat helper's default sub-dir for any of
    ``datasets`` has a ``_sel-<slug>`` suffix that disagrees with
    ``SELECTION_METRIC_OVERRIDE``.

    Some plot helpers, including the dominance comparisons, call
    ``load_results_bundle(dataset_name=<key>)`` directly without threading
    ``variant=`` through ``_apply_variant``, so they always resolve via
    ``plotting.get_dataset_results_subdirs()`` -- whose entries are pinned
    to ``_sel-auc/`` by default. When the user passes
    ``--selection-metric user_wise_ndcg_at_10`` (or any non-AUC choice)
    this silently produces an AUC-selected render. Surface the mismatch
    loudly so the inconsistency isn't missed.
    """
    from llms_for_md.utils.user_wise_metrics import (
        SUPPORTED_METRICS,
        _SEL_SUFFIX_RE,
        metric_filename_slug,
    )
    subdirs = plotting.get_dataset_results_subdirs()
    target_slug = metric_filename_slug(SELECTION_METRIC_OVERRIDE)
    for raw_key in datasets:
        key = raw_key[:-5] if raw_key.endswith("_test") else raw_key
        if key not in subdirs:
            continue
        subdir = subdirs[key]
        last = Path(subdir).name
        match = _SEL_SUFFIX_RE.search(last)
        if match is None:
            inferred_slug = metric_filename_slug("user_wise_auc")
            origin = "no _sel-<slug> suffix; defaulting to AUC"
        else:
            inferred_slug = match.group(1)
            origin = f"_sel-{inferred_slug}"
        if inferred_slug == target_slug:
            continue
        inferred_metric = next(
            (m for m in SUPPORTED_METRICS
             if metric_filename_slug(m) == inferred_slug),
            f"<unknown:{inferred_slug}>",
        )
        print(
            f"ERROR: helper {helper_name!r} resolved {raw_key!r} via "
            f"{subdir} ({origin} -> {inferred_metric}) but "
            f"--selection-metric={SELECTION_METRIC_OVERRIDE} "
            f"(slug={target_slug}); this plot will reflect the inferred "
            f"selection metric, not the requested one."
        )


def _multi_dataset_images_dir(
    bundle: plotting.ResultsBundle, combined_name: str
) -> Path:
    """Return an images dir shared by multi-dataset plots.

    Replaces the per-dataset segment of ``bundle.images_dir`` with
    ``combined_name`` so that plots spanning several datasets land in a
    common parent folder (e.g. ``imgs/amazon_and_goodreads_all/validation/
    all-selected-models/``) instead of the first dataset's folder.
    """
    imgs_dir = Path(bundle.images_dir)
    parts = imgs_dir.parts
    # Normal layout: <imgs_base>/<dataset>/<split>/<variant>
    if len(parts) >= 3:
        new_dir = imgs_dir.parents[2] / combined_name / imgs_dir.parent.name / imgs_dir.name
    else:
        new_dir = imgs_dir.parent / combined_name
    new_dir.mkdir(parents=True, exist_ok=True)
    return new_dir


def _select_model_preds(
    model_preds: Mapping[str, pd.DataFrame],
    model_names: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Select a subset of models from the predictions mapping.

    Parameters
    ----------
    model_preds : mapping
        Mapping from model name to predictions DataFrame.
    model_names : iterable of str or None, default=None
        Model names to include. If None, all models are used.
    Returns
    -------
    dict[str, pandas.DataFrame]
        Filtered model predictions mapping.
    """
    if model_names is None:
        return dict(model_preds)

    resolved: list[str] = []
    for name in model_names:
        if name is None:
            continue

        if name in model_preds:
            resolved.append(name)
            continue

        if name.endswith("UserItemInteractionLLMClassifier"):
            candidates = [
                key for key in model_preds.keys()
                if key.endswith("UserItemInteractionLLMClassifier")
            ]
            if len(candidates) == 1:
                resolved.append(candidates[0])
                continue

        resolved.append(name)

    missing = [name for name in resolved if name not in model_preds]
    if missing:
        print(f"Warning: skipping missing models in predictions: {missing}")
        resolved = [name for name in resolved if name not in missing]
    return {name: model_preds[name] for name in resolved}


def _resolve_plot_order(
    bundle: plotting.ResultsBundle,
    *,
    model_names: Iterable[str] | None,
    label_overrides: Mapping[str, str],
) -> list[str]:
    """Resolve the plotting order for pretty labels.

    Parameters
    ----------
    bundle : ResultsBundle
        Results bundle containing pretty label mappings.
    model_names : iterable of str or None
        Model keys to plot. If None, falls back to default ordering.
    label_overrides : mapping of str to str
        Label overrides applied after resolving pretty labels.

    Returns
    -------
    list[str]
        Ordered list of pretty labels to plot.
    """
    if model_names is None:
        return list(DEFAULT_MODEL_PLOT_ORDER)

    ordered_labels: list[str] = []
    for model_name in model_names:
        pretty_label = bundle.pretty_model_names.get(model_name, model_name)
        pretty_label = label_overrides.get(pretty_label, pretty_label)
        if pretty_label not in ordered_labels:
            ordered_labels.append(pretty_label)

    return ordered_labels


def build_profile_windows(
    *,
    split_k: int = 20,
    min_k: int = 1,
    include_labels: Sequence[str] | None = None,
) -> list[tuple[str, int, int | float]]:
    """Build default interaction windows for short vs long profiles.

    Parameters
    ----------
    split_k : int, default=20
        Split point for short vs long profiles.
    min_k : int, default=1
        Minimum interaction count to include in the first window.
    include_labels : sequence of str or None, default=None
        Optional labels to override the defaults. Must have length 2.

    Returns
    -------
    list[tuple[str, int, int | float]]
        Window definitions for barplot grouping.
    """
    if include_labels is None:
        include_labels = (f"k < {split_k}", f"k >= {split_k}")
    if len(include_labels) != 2:
        raise ValueError("include_labels must have length 2.")
    return [
        (include_labels[0], min_k, split_k - 1),
        (include_labels[1], split_k, np.inf),
    ]


def plot_dominance(
    bundle: plotting.ResultsBundle,
    *,
    ref_model: str,
    cmp_model: str,
    metric_name: str = "roc_auc",
    plot_type: str = "contour",
    savefig: bool = True,
    fig_ax: tuple[plt.Figure, plt.Axes] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot dominance of one model vs another across users.

    Parameters
    ----------
    bundle : ResultsBundle
        Loaded results bundle.
    ref_model : str
        Reference model key.
    cmp_model : str
        Comparison model key.
    metric_name : str, default="roc_auc"
        Metric used for per-user scoring.
    plot_type : str, default="contour"
        One of {"scatter", "density", "contour"}.
    savefig : bool, default=True
        Whether to save the plot.
    fig_ax : tuple or None, default=None
        Optional (fig, ax) to plot on.

    Returns
    -------
    tuple
        (fig, ax) for the dominance plot.
    """
    plotting.apply_plot_theme()

    model_preds = bundle.model_predictions
    if ref_model not in model_preds or cmp_model not in model_preds:
        raise KeyError("Reference or comparison model not found in predictions.")

    ref_scores = plotting.per_user_metric(model_preds[ref_model], metric_name)
    cmp_scores = plotting.per_user_metric(model_preds[cmp_model], metric_name)

    aligned = pd.concat(
        [ref_scores.rename("roc_ref"), cmp_scores.rename("roc_cmp")],
        axis=1,
    ).dropna()
    aligned["delta"] = aligned["roc_cmp"] - aligned["roc_ref"]

    if fig_ax is None:
        fig, ax = plt.subplots(figsize=(3, 3))
    else:
        fig, ax = fig_ax

    artist = None
    cbar_label = None

    if plot_type == "scatter":
        point_colors = np.where(aligned["delta"] >= 0, "tab:green", "tab:red")
        artist = ax.scatter(
            aligned["roc_ref"],
            aligned["roc_cmp"],
            c=point_colors,
            s=18,
            alpha=0.4,
            edgecolors="none",
        )
        cbar_label = None
    elif plot_type == "density":
        artist = ax.hexbin(
            aligned["roc_ref"],
            aligned["roc_cmp"],
            gridsize=40,
            cmap="viridis",
            mincnt=1,
        )
        cbar_label = "User count per bin"
    elif plot_type == "contour":
        sns.kdeplot(
            data=aligned,
            x="roc_ref",
            y="roc_cmp",
            levels=5,
            linewidths=1,
            fill=True,
            ax=ax,
        )
    else:
        raise ValueError("plot_type must be one of {'scatter', 'density', 'contour'}.")

    ref_label = bundle.pretty_model_names.get(ref_model, ref_model)
    cmp_label = bundle.pretty_model_names.get(cmp_model, cmp_model)
    plotting.setup_dominance_axes(ax, aligned, ref_label, cmp_label)

    if plot_type == "contour":
        ax.legend(frameon=False)

    if artist is not None:
        cbar = plt.colorbar(artist, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label)

    if savefig:
        plot_name = f"dominance-plot-{metric_name.replace('_', '-')}_{plot_type}"
        plotting.save_fig(fig, plot_name, images_dir=bundle.images_dir, eval_split=bundle.eval_split)

    return fig, ax


def plot_metric_by_profile_groups(
    bundle: plotting.ResultsBundle,
    *,
    metric_name: str = "roc_auc",
    windows: list[tuple[str, int, int | float]] | None = None,
    model_names: Iterable[str] | None = None,
    savefig: bool = True,
    fig_ax: tuple[plt.Figure, np.ndarray] | None = None,
    sort_bars: bool = True,
    annotate: bool = False,
    sharey: bool = True,
    ci: int | None = None,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot barplots by interaction windows (e.g., short vs long profiles).

    Parameters
    ----------
    bundle : ResultsBundle
        Loaded results bundle.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    windows : list of tuple or None, default=None
        Window list; if None, defaults to short (<20) vs long (>=20).
    model_names : iterable of str or None, default=None
        Optional subset of models to plot.
    savefig : bool, default=True
        Whether to save the plot.
    fig_ax : tuple or None, default=None
        Existing (fig, axes) tuple.
    sort_bars : bool, default=True
        Whether to sort bars by first-window performance.
    annotate : bool, default=False
        Whether to annotate bars with values.
    sharey : bool, default=True
        Whether subplots share a y-axis.
    ci : int or None, default=None
        Confidence interval percentage for error bars.
    ylim : tuple of float or None, default=None
        Y-axis limits. If None, uses dataset/metric-specific defaults.
    figsize : tuple of float or None, default=None
        Figure size.
    title : str or None, default=None
        Optional figure title.

    Returns
    -------
    tuple
        (fig, axes) for the barplots.
    """
    plotting.apply_plot_theme()

    if windows is None:
        windows = build_profile_windows()

    model_preds = _select_model_preds(bundle.model_predictions, model_names)

    # Resolve ylim from dataset/metric defaults if not provided
    if ylim is None:
        include_ensembles = plotting.has_ensemble_models(model_preds.keys())
        ylim = plotting.get_dataset_metric_ylim(
            bundle.dataset_name, metric_name, include_ensembles=include_ensembles
        )

    return plotting.plot_models_performance_in_interaction_windows_barplots(
        model_preds,
        metric_name=metric_name,
        windows=windows,
        savefig=savefig,
        fig_ax=fig_ax,
        sort_bars=sort_bars,
        annotate=annotate,
        sharey=sharey,
        ci=ci,
        ylim=ylim,
        figsize=figsize,
        title=title,
        pretty_model_names=bundle.pretty_model_names,
        model_color=bundle.model_color,
        images_dir=bundle.images_dir,
        eval_split=bundle.eval_split,
    )


def plot_dominance_two_datasets(
    *,
    dataset_a: str,
    dataset_b: str,
    ref_model: str,
    cmp_model: str,
    metric_name: str = "roc_auc",
    plot_type: str = "contour",
    savefig: bool = True,
    figsize: tuple[float, float] = (7, 3),
    images_dir: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot dominance side-by-side for two datasets.

    Parameters
    ----------
    dataset_a : str
        Dataset key for the left subplot.
    dataset_b : str
        Dataset key for the right subplot.
    ref_model : str
        Reference model key.
    cmp_model : str
        Comparison model key.
    metric_name : str, default="roc_auc"
        Metric used for per-user scoring.
    plot_type : str, default="contour"
        One of {"scatter", "density", "contour"}.
    savefig : bool, default=True
        Whether to save the figure.
    figsize : tuple of float, default=(7, 3)
        Figure size.
    images_dir : pathlib.Path or None, default=None
        Optional override for output directory.

    Returns
    -------
    tuple
        (fig, axes) for the two-panel dominance plot.
    """
    _warn_if_inferred_selection_mismatch(
        "plot_dominance_two_datasets", dataset_a, dataset_b
    )
    bundle_a = load_results_bundle(dataset_name=dataset_a)
    bundle_b = load_results_bundle(dataset_name=dataset_b)

    for dataset_name, bundle in ((dataset_a, bundle_a), (dataset_b, bundle_b)):
        if ref_model not in bundle.model_predictions or cmp_model not in bundle.model_predictions:
            raise ValueError(
                f"Missing ref/cmp model in {dataset_name}. "
                f"Found: {sorted(bundle.model_predictions.keys())}"
            )

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=300)
    plot_dominance(
        bundle_a,
        ref_model=ref_model,
        cmp_model=cmp_model,
        metric_name=metric_name,
        plot_type=plot_type,
        savefig=False,
        fig_ax=(fig, axes[0]),
    )
    axes[0].set_title(dataset_a.replace("_", " ").title())

    plot_dominance(
        bundle_b,
        ref_model=ref_model,
        cmp_model=cmp_model,
        metric_name=metric_name,
        plot_type=plot_type,
        savefig=False,
        fig_ax=(fig, axes[1]),
    )
    axes[1].set_title(dataset_b.replace("_", " ").title())

    fig.tight_layout()
    if savefig:
        output_dir = images_dir or bundle_a.images_dir
        plot_name = (
            f"dominance-plot-{metric_name.replace('_', '-')}_{plot_type}_{dataset_a}_vs_{dataset_b}"
        )
        plotting.save_fig(fig, plot_name, images_dir=output_dir, eval_split=bundle_a.eval_split)

    return fig, axes


def plot_metric_moving_average(
    bundle: plotting.ResultsBundle,
    *,
    metric_name: str = "roc_auc",
    max_interactions: int = 80,
    window_size: int = 20,
    model_names: Iterable[str] | None = None,
    plot_user_counts: bool = False,
    savefig: bool = True,
    fig_ax: tuple[plt.Figure, plt.Axes] | None = None,
    legend_loc: str = "lower right",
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
) -> tuple[plt.Axes, ...]:
    """Plot metric performance as a rolling average over profile lengths.

    Parameters
    ----------
    bundle : ResultsBundle
        Loaded results bundle.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    max_interactions : int, default=80
        Maximum number of interactions to plot.
    window_size : int, default=20
        Rolling window size for averaging.
    model_names : iterable of str or None, default=None
        Optional subset of models to plot.
    plot_user_counts : bool, default=False
        Whether to show user counts on secondary axis.
    savefig : bool, default=True
        Whether to save the plot.
    fig_ax : tuple or None, default=None
        Existing (fig, ax) tuple.
    legend_loc : str, default="upper left"
        Legend location.
    plot_scatter_line : bool, default=True
        Whether to draw line through scatter points.
    plot_scatter : bool, default=True
        Whether to draw scatter points.
    shade_between_models : tuple[str, str] or None, default=None
        Pair of model names to shade between using their moving-average
        curves.
    shade_color : str, default="#f8d7da"
        Fill color used for shading.
    shade_alpha : float, default=0.35
        Alpha value for the shaded region.
    shade_label : str or None, default=None
        Optional label for the shaded region.
    shade_zorder : int, default=0
        Matplotlib z-order for the shaded region.
    ylim : tuple of float or None, default=None
        Y-axis limits. If None, uses dataset/metric-specific defaults.
    figsize : tuple of float or None, default=None
        Figure size.
    title : str or None, default="Preference Predictability vs. User Profile Length"
        Plot title. Use ``None`` to omit the title.

    Returns
    -------
    tuple
        Axis objects for the plot.
    """
    plotting.apply_plot_theme()

    model_preds = _select_model_preds(bundle.model_predictions, model_names)

    # Resolve ylim from dataset/metric defaults if not provided
    if ylim is None:
        include_ensembles = plotting.has_ensemble_models(model_preds.keys())
        ylim = plotting.get_dataset_metric_ylim(
            bundle.dataset_name, metric_name, include_ensembles=include_ensembles
        )

    return plotting.plot_models_performance_by_number_of_interactions_moving_average(
        model_preds,
        metric_name=metric_name,
        max_interactions=max_interactions,
        plot_user_counts=plot_user_counts,
        savefig=savefig,
        fig_ax=fig_ax,
        legend_loc=legend_loc,
        window_size=window_size,
        plot_scatter_line=plot_scatter_line,
        plot_scatter=plot_scatter,
        shade_between_models=shade_between_models,
        shade_color=shade_color,
        shade_alpha=shade_alpha,
        shade_label=shade_label,
        shade_zorder=shade_zorder,
        ylim=ylim,
        figsize=figsize,
        title=title,
        pretty_model_names=bundle.pretty_model_names,
        model_color=bundle.model_color,
        model_line_style=bundle.model_line_style,
        model_marker=bundle.model_marker,
        images_dir=bundle.images_dir,
        eval_split=bundle.eval_split,
    )


CF_SWEEP_DEFAULT_FACTORS: list[int] = [10, 50, 100, 250, 1000]
CF_SWEEP_DEFAULT_ALPHAS: list[float] = [0.4, 1.0, 4.0, 10.0, 40.0, 100.0]
CF_SWEEP_FIXED_ALPHA: float = 100.0
CF_SWEEP_FIXED_FACTORS: int = 100
CF_SWEEP_FIXED_REGULARIZATION: float = 0.1
CF_SWEEP_FIXED_ITERATIONS: int = 100


def _load_cf_grid_predictions(
    split_dir: Path,
    *,
    sweep: str,
    sweep_values: Sequence[float | int],
    fixed_alpha: float | None,
    fixed_factors: int | None,
    fixed_regularization: float,
    fixed_iterations: int,
) -> dict[float | int, pd.DataFrame]:
    """Load CF-variant predictions from ``split_dir`` for a factors or alpha sweep.

    Walks ``split_dir`` recursively for CF eval stats, filters to configs
    matching the fixed parameters, keeps only those whose swept parameter
    is in ``sweep_values``, excludes training-set ablation runs
    (``n_train_users`` set), and loads predictions into a mapping keyed by
    the swept-parameter value.
    """
    results = plotting.find_and_parse_result_files(split_dir)
    seen_tuples: set[tuple] = set()
    model_preds: dict[float | int, pd.DataFrame] = {}
    sweep_values_set = set(sweep_values)

    for r in results:
        cd = r.get("classifier_details", {})
        if cd.get("class_name") != "CollaborativeFilteringClassifier":
            continue
        if r.get("data_details", {}).get("n_train_users") is not None:
            continue
        mk = cd.get("model_kwargs", {})
        if mk.get("regularization") != fixed_regularization:
            continue
        if mk.get("iterations") != fixed_iterations:
            continue
        if sweep == "factors":
            if mk.get("alpha") != fixed_alpha:
                continue
            sweep_val = mk.get("factors")
        elif sweep == "alpha":
            if mk.get("factors") != fixed_factors:
                continue
            sweep_val = mk.get("alpha")
        else:
            raise ValueError(f"Unknown sweep: {sweep!r}")

        if sweep_val not in sweep_values_set:
            continue

        cfg_tuple = (mk.get("factors"), mk.get("alpha"),
                     mk.get("regularization"), mk.get("iterations"))
        if cfg_tuple in seen_tuples:
            continue
        seen_tuples.add(cfg_tuple)

        preds_path = r.get("predictions_path")
        if not preds_path or not Path(preds_path).exists():
            continue
        model_preds[sweep_val] = pd.read_csv(preds_path, index_col=False)

    return dict(sorted(model_preds.items()))


def plot_cf_variants_moving_average(
    *,
    results_dir: Path,
    sweep: str,
    images_dir: Path | None = None,
    eval_split: str | None = None,
    fixed_alpha: float = CF_SWEEP_FIXED_ALPHA,
    fixed_factors: int = CF_SWEEP_FIXED_FACTORS,
    fixed_regularization: float = CF_SWEEP_FIXED_REGULARIZATION,
    fixed_iterations: int = CF_SWEEP_FIXED_ITERATIONS,
    sweep_values: Sequence[float | int] | None = None,
    metric_name: str = "roc_auc",
    max_interactions: int = 80,
    window_size: int = 20,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    savefig: bool = True,
    legend_loc: str = "lower right",
    plot_scatter: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot CF variants' metric vs. profile length along a factors or alpha sweep.

    Sweeps over CF ``factors`` with ``alpha`` fixed, or over ``alpha`` with
    ``factors`` fixed. Walks the split directory (``results_dir.parent``)
    for all CF grid-search runs, filters to the requested sweep, and draws
    one curve per variant with a ``viridis`` palette ordered by sweep value.
    """
    if sweep == "factors":
        values = list(sweep_values or CF_SWEEP_DEFAULT_FACTORS)
    elif sweep == "alpha":
        values = list(sweep_values or CF_SWEEP_DEFAULT_ALPHAS)
    else:
        raise ValueError(f"Unknown sweep: {sweep!r}")

    split_dir = Path(results_dir).parent
    model_preds = _load_cf_grid_predictions(
        split_dir,
        sweep=sweep,
        sweep_values=values,
        fixed_alpha=fixed_alpha if sweep == "factors" else None,
        fixed_factors=fixed_factors if sweep == "alpha" else None,
        fixed_regularization=fixed_regularization,
        fixed_iterations=fixed_iterations,
    )

    if len(model_preds) < 2:
        raise RuntimeError(
            f"Not enough CF variants for {sweep} sweep under {split_dir} "
            f"(need ≥2, found {len(model_preds)}): "
            f"fixed reg={fixed_regularization}, iters={fixed_iterations}, "
            f"{'alpha=' + str(fixed_alpha) if sweep == 'factors' else 'factors=' + str(fixed_factors)}"
        )

    # Stringify keys for compatibility with the underlying helper.
    str_keys = {v: f"cf_{sweep}_{v}" for v in model_preds}
    preds_str: dict[str, pd.DataFrame] = {
        str_keys[v]: df for v, df in model_preds.items()
    }

    palette = sns.color_palette("viridis", len(preds_str))
    model_color = {k: palette[i] for i, k in enumerate(preds_str)}
    model_line_style = {k: "-" for k in preds_str}
    model_marker = {k: "o" for k in preds_str}
    if sweep == "factors":
        pretty = {str_keys[v]: f"factors = {int(v)}" for v in model_preds}
    else:
        pretty = {str_keys[v]: f"α = {v:g}" for v in model_preds}

    plotting.apply_plot_theme()
    fig, ax = plt.subplots(figsize=figsize or (6, 3.5), dpi=300)

    plotting.plot_models_performance_by_number_of_interactions_moving_average(
        preds_str,
        metric_name=metric_name,
        max_interactions=max_interactions,
        window_size=window_size,
        savefig=False,
        fig_ax=(fig, ax),
        legend_loc=legend_loc,
        plot_scatter=plot_scatter,
        plot_scatter_line=True,
        pretty_model_names=pretty,
        model_color=model_color,
        model_line_style=model_line_style,
        model_marker=model_marker,
        ylim=ylim,
        title=None,
    )

    if savefig and images_dir is not None:
        if sweep == "factors":
            sweep_tag = (
                f"factors-sweep_alpha-{fixed_alpha:g}"
                f"_reg-{fixed_regularization:g}"
            )
        else:
            sweep_tag = (
                f"alpha-sweep_factors-{fixed_factors}"
                f"_reg-{fixed_regularization:g}"
            )
        plot_name = (
            f"cf-variants_{sweep_tag}"
            f"_metric-{metric_name.replace('_', '-')}"
            f"_up-to-{max_interactions}_window-{window_size}"
        )
        plotting.save_fig(
            fig, plot_name, images_dir=images_dir, eval_split=eval_split
        )

    return fig, ax


def plot_metric_moving_average_multiple_datasets(
    *,
    datasets: Sequence[str],
    dataset_labels: Sequence[str] | None = None,
    metric_name: str = "roc_auc",
    max_interactions: int = 80,
    window_size: int = 20,
    model_names: Iterable[str] | None = None,
    include_ensembles: bool = False,
    plot_user_counts: bool = False,
    savefig: bool = True,
    legend_loc: str = "lower right",
    legend_outside: bool = False,
    legend_outside_ncol: int | None = None,
    plot_scatter_line: bool = True,
    plot_scatter: bool = True,
    shade_between_models: tuple[str, str] | None = None,
    shade_color: str = "#f8d7da",
    shade_alpha: float = 0.35,
    shade_label: str | None = None,
    shade_zorder: int = 0,
    ylim: tuple[float, float] | None = None,
    fixed_ylim: tuple[float, float] | None = None,
    sharey: bool = False,
    include_user_counts: bool = False,
    plot_name_suffix: str | None = None,
    figsize: tuple[float, float] | None = None,
    images_dir: Path | None = None,
    variant: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot rolling averages for multiple datasets in a single row.

    Parameters
    ----------
    datasets : sequence of str
        Dataset keys to plot, in the order they should appear.
    dataset_labels : sequence of str or None, default=None
        Display labels for the datasets. If None, uses the dataset keys.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    max_interactions : int, default=80
        Maximum number of interactions to plot.
    window_size : int, default=20
        Rolling window size for averaging.
    model_names : iterable of str or None, default=None
        Optional subset of models to plot.
    include_ensembles : bool, default=False
        If True, augment each dataset bundle with ensemble models (e.g.,
        "Text + Interactions + Categorical") before selecting ``model_names``.
    plot_user_counts : bool, default=False
        Whether to show user counts on secondary axis.
    savefig : bool, default=True
        Whether to save the plot.
    legend_loc : str, default="upper left"
        Legend location for the final panel.
    legend_outside : bool, default=False
        If True, draw a single figure-level legend below all subplots and
        center it under the full row of panels.
    legend_outside_ncol : int or None, default=None
        Number of legend columns when ``legend_outside`` is True. If None,
        uses a single row (``ncol == number of entries``).
    plot_scatter_line : bool, default=True
        Whether to draw line through scatter points.
    plot_scatter : bool, default=True
        Whether to draw scatter points.
    shade_between_models : tuple[str, str] or None, default=None
        Pair of model names to shade between using their moving-average
        curves.
    shade_color : str, default="#f8d7da"
        Fill color used for shading.
    shade_alpha : float, default=0.35
        Alpha value for the shaded region.
    shade_label : str or None, default=None
        Optional label for the shaded region.
    shade_zorder : int, default=0
        Matplotlib z-order for the shaded region.
    ylim : tuple of float or None, default=None
        Y-axis limits. If None, uses dataset/metric-specific defaults.
    fixed_ylim : tuple of float or None, default=None
        Hard-coded y-axis limits to apply across all subplots. Overrides
        ``ylim`` and dataset-specific defaults when provided.
    sharey : bool, default=False
        Whether to share y-axis limits across datasets.
    include_user_counts : bool, default=False
        Whether to add a final subplot showing total user counts per
        interaction bin across all datasets.
    plot_name_suffix : str or None, default=None
        Optional suffix appended to the saved plot filename.
    figsize : tuple of float or None, default=None
        Figure size.
    images_dir : pathlib.Path or None, default=None
        Optional override for output directory.

    Returns
    -------
    tuple
        (fig, axes) where axes is a 1D array of length ``len(datasets)``
        (or ``len(datasets) + 1`` when ``include_user_counts`` is True).
    """
    if not datasets:
        raise ValueError("datasets must contain at least one dataset key.")

    if dataset_labels is None:
        dataset_labels = list(datasets)
    if len(dataset_labels) != len(datasets):
        raise ValueError("dataset_labels must match the length of datasets.")

    plotting.apply_plot_theme()

    bundles = [
        load_results_bundle(dataset_name=_apply_variant(dataset, variant))
        for dataset in datasets
    ]
    if include_ensembles:
        bundles = [_augment_bundle_with_ensembles(bundle) for bundle in bundles]
    n_datasets = len(datasets)
    total_panels = n_datasets + (1 if include_user_counts else 0)

    if figsize is None:
        figsize = (4.2 * total_panels, 3)

    fig = plt.figure(figsize=figsize, dpi=300)
    if include_user_counts:
        spacer_ratio = 0.35
        width_ratios = [1.0] * n_datasets + [spacer_ratio, 1.0]
        grid = fig.add_gridspec(1, n_datasets + 2, width_ratios=width_ratios, wspace=0.07)
    else:
        grid = fig.add_gridspec(1, n_datasets, wspace=0.07)
    axes: list[plt.Axes] = []
    for idx in range(n_datasets):
        if sharey and axes:
            axes.append(fig.add_subplot(grid[0, idx], sharey=axes[0]))
        else:
            axes.append(fig.add_subplot(grid[0, idx]))

    count_ax: plt.Axes | None = None
    if include_user_counts:
        count_ax = fig.add_subplot(grid[0, n_datasets + 1])

    ylims_default = [
        plotting.get_dataset_metric_ylim(bundle.dataset_name, metric_name, include_ensembles=include_ensembles)
        for bundle in bundles
    ]
    if fixed_ylim is not None:
        ylims = [fixed_ylim for _ in datasets]
    elif ylim is not None:
        ylims = [ylim for _ in datasets]
    elif sharey:
        available = [pair for pair in ylims_default if pair is not None]
        if available:
            ymin = min(pair[0] for pair in available)
            ymax = max(pair[1] for pair in available)
            ylims = [(ymin, ymax) for _ in datasets]
        else:
            ylims = [None for _ in datasets]
    else:
        ylims = ylims_default

    for idx, (bundle, label, panel_ylim) in enumerate(zip(bundles, dataset_labels, ylims)):
        plot_metric_moving_average(
            bundle,
            metric_name=metric_name,
            max_interactions=max_interactions,
            window_size=window_size,
            model_names=model_names,
            plot_user_counts=plot_user_counts,
            savefig=False,
            fig_ax=(fig, axes[idx]),
            legend_loc=legend_loc,
            plot_scatter_line=plot_scatter_line,
            plot_scatter=plot_scatter,
            shade_between_models=shade_between_models,
            shade_color=shade_color,
            shade_alpha=shade_alpha,
            shade_label=shade_label,
            shade_zorder=shade_zorder,
            ylim=panel_ylim,
            title=label,
        )

        if idx > 0:
            axes[idx].set_ylabel("")
            axes[idx].tick_params(axis="y", left=False, labelleft=False)

        legend = axes[idx].get_legend()
        if legend is not None:
            legend.remove()
    plotting.widen_ylim_to_fit_data(axes)

    if axes:
        axes[0].set_ylabel(_metric_ylabel(metric_name, bundles[0].eval_split))

    if include_user_counts and count_ax is not None:
        user_rows = []
        for bundle in bundles:
            combined = pd.concat(bundle.model_predictions.values(), ignore_index=True)
            combined = combined.drop_duplicates(subset=["user_id", "num_profile_interactions"])
            combined["dataset"] = bundle.dataset_name
            user_rows.append(combined[["dataset", "user_id", "num_profile_interactions"]])

        if not user_rows:
            raise RuntimeError("No user interaction data available for user-count subplot.")

        users_df = pd.concat(user_rows, ignore_index=True)
        users_df = users_df.loc[users_df["num_profile_interactions"] >= 5]

        last_bin_start = ((max_interactions - 5) // 5) * 5 + 5
        clipped_interactions = users_df["num_profile_interactions"].clip(upper=max_interactions)
        bin_start = ((clipped_interactions - 5) // 5) * 5 + 5
        bin_start = np.where(users_df["num_profile_interactions"] > max_interactions, last_bin_start, bin_start)
        bin_end = np.where(bin_start == last_bin_start, max_interactions, bin_start + 4)
        users_df = users_df.assign(bin_start=bin_start, bin_end=bin_end)

        counts = users_df.groupby(["bin_start", "bin_end"])["user_id"].nunique().sort_index()
        total_users = counts.sum()
        if total_users > 0:
            counts = counts / total_users

        bin_centers = np.array([start + 2 for start, _ in counts.index])

        count_ax.bar(
            bin_centers,
            counts.values,
            color="0.7",
            edgecolor="0.3",
            linewidth=0.8,
            alpha=0.9,
            width=4.2,
        )
        count_ax.set_title("User density")
        count_ax.set_ylabel("User density")
        count_ax.set_xlabel("Profile interactions")
        count_ax.set_xlim(5 - 0.5, max_interactions + 5 - 0.5)
        count_ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8)
        count_ax.set_axisbelow(True)

    if axes:
        legend_handles, legend_labels = axes[0].get_legend_handles_labels()
        # The zero-shot LLM row is shown as plain "Text" in both legend
        # layouts, matching the barplots (e.g. "Text (gpt-5)" -> "Text").
        label_overrides = {
            lbl: "Text" for lbl in bundles[0].pretty_model_names.values() if lbl.startswith("Text (")
        }
        if legend_handles and legend_labels:
            if legend_outside:
                # Reorder legend to match barplot ordering, then reverse it.
                # Barplots use `_resolve_plot_order` which follows `model_names`
                # (or DEFAULT_MODEL_PLOT_ORDER when model_names is None).
                desired_labels = _resolve_plot_order(
                    bundles[0],
                    model_names=model_names,
                    label_overrides=label_overrides,
                )

                handle_by_label: dict[str, object] = {}
                for h, lbl in zip(legend_handles, legend_labels):
                    normalized = label_overrides.get(lbl, lbl)
                    handle_by_label.setdefault(normalized, h)

                ordered_labels = [lbl for lbl in desired_labels if lbl in handle_by_label]
                ordered_handles = [handle_by_label[lbl] for lbl in ordered_labels]

                ncol = len(ordered_handles) if legend_outside_ncol is None else legend_outside_ncol
                fig.legend(
                    handles=ordered_handles,
                    labels=ordered_labels,
                    ncol=ncol,
                    columnspacing=1.2,
                    bbox_to_anchor=(0.5, -0.10),
                    loc="upper center",
                    frameon=True,
                    framealpha=0.9,
                    edgecolor="0.8",
                )
            else:
                axes[0].legend(
                    handles=legend_handles,
                    labels=[label_overrides.get(lbl, lbl) for lbl in legend_labels],
                    loc=legend_loc,
                    framealpha=0.8,
                    borderaxespad=0.0,
                )
    if count_ax is not None:
        legend = count_ax.get_legend()
        if legend is not None:
            legend.remove()

    if legend_outside:
        # Reserve extra bottom space for an outside legend.
        fig.tight_layout(rect=[0, 0.18, 1, 1])
    else:
        fig.tight_layout()

    if savefig:
        output_dir = images_dir or bundles[0].images_dir

        def _shorten_dataset_name(name: str) -> str:
            if name.startswith("goodreads_"):
                return name.replace("goodreads_", "", 1)
            if name.startswith("amazon_"):
                return name.replace("amazon_", "", 1)
            return name

        datasets_slug = "_vs_".join(_shorten_dataset_name(name) for name in datasets)
        plot_name = (
            f"moving-average_multi-datasets_{datasets_slug}_"
            f"metric-{metric_name.replace('_', '-')}_"
            f"up-to-{max_interactions}_window-{window_size}"
        )
        if plot_name_suffix:
            plot_name = f"{plot_name}_{plotting.sanitize_name(plot_name_suffix)}"
        plotting.save_fig(fig, plot_name, images_dir=output_dir, eval_split=bundles[0].eval_split)

    all_axes = axes + ([count_ax] if count_ax is not None else [])
    return fig, np.array(all_axes)


def plot_metric_moving_average_text_vs_tabular(
    *,
    datasets: Sequence[str],
    dataset_labels: Sequence[str] | None = None,
    metric_name: str = "roc_auc",
    max_interactions: int = 80,
    window_size: int = 20,
    sharey: bool = False,
    fixed_ylim: tuple[float, float] | None = None,
    savefig: bool = True,
    images_dir: Path | None = None,
    figsize: tuple[float, float] | None = None,
    include_user_counts: bool = False,
    variant: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot rolling averages comparing text vs categorical models across datasets.

    Parameters
    ----------
    datasets : sequence of str
        Dataset keys to plot, in the order they should appear.
    dataset_labels : sequence of str or None, default=None
        Display labels for the datasets. If None, uses the dataset keys.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    max_interactions : int, default=80
        Maximum number of interactions to plot.
    window_size : int, default=20
        Rolling window size for averaging.
    sharey : bool, default=False
        Whether to share y-axis limits across datasets.
    fixed_ylim : tuple of float or None, default=None
        Hard-coded y-axis limits to apply across all subplots.
    savefig : bool, default=True
        Whether to save the plot.
    images_dir : pathlib.Path or None, default=None
        Optional override for output directory.
    figsize : tuple of float or None, default=None
        Figure size.
    include_user_counts : bool, default=False
        Whether to include a final subplot with user density.

    Returns
    -------
    tuple
        (fig, axes) for the plot panels.
    """
    if not datasets:
        raise ValueError("datasets must contain at least one dataset key.")

    first_bundle = load_results_bundle(
        dataset_name=_apply_variant(datasets[0], variant)
    )
    pretty_to_key = {label: key for key, label in first_bundle.pretty_model_names.items()}
    llm_key = first_bundle.llm_model_key
    if llm_key is None:
        raise RuntimeError("No LLM model key found in bundle.")
    tabular_key = pretty_to_key.get("Categorical", "SupervisedTabularClassifier")
    popularity_key = pretty_to_key.get("Popularity", "PopularityClassifier")

    return plot_metric_moving_average_multiple_datasets(
        datasets=datasets,
        dataset_labels=dataset_labels,
        metric_name=metric_name,
        max_interactions=max_interactions,
        window_size=window_size,
        model_names=[popularity_key, tabular_key, llm_key],
        shade_between_models=(llm_key, tabular_key),
        shade_color="#f8d7da",
        variant=variant,
        plot_scatter=False,
        sharey=sharey,
        fixed_ylim=fixed_ylim,
        include_user_counts=include_user_counts,
        plot_name_suffix="text-vs-tabular",
        savefig=savefig,
        images_dir=images_dir,
        figsize=figsize,
        legend_loc="lower right",
    )


def plot_barplots_two_datasets(
    *,
    dataset_a: str = "goodreads_history",
    dataset_b: str = "goodreads_fantasy",
    dataset_a_label: str = "History & Biography",
    dataset_b_label: str = "Fantasy & Paranormal",
    metric_name: str = "roc_auc",
    split_short: int = 20,
    split_long: int | None = None,
    model_names: Iterable[str] | None = None,
    include_ensembles: bool = False,
    ci: int = 95,
    ylim: tuple[float, float] | None = None,
    sharey: bool = False,
    figsize: tuple[float, float] | None = None,
    savefig: bool = True,
    images_dir: Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot 1x4 barplots comparing two datasets with short/long profile splits.

    Creates a figure with 4 subplots in a single row:
    - Col 0: Dataset A Short profiles
    - Col 1: Dataset A Long profiles
    - Col 2: Dataset B Short profiles
    - Col 3: Dataset B Long profiles

    Parameters
    ----------
    dataset_a : str, default="goodreads_history"
        First dataset key (columns 0-1).
    dataset_b : str, default="goodreads_fantasy"
        Second dataset key (columns 2-3).
    dataset_a_label : str, default="History & Biography"
        Display label for dataset A.
    dataset_b_label : str, default="Fantasy & Paranormal"
        Display label for dataset B.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    split_short : int, default=20
        Profile length upper bound for short profiles (strictly below).
    split_long : int or None, default=None
        Profile length lower bound for long profiles (strictly above). If None,
        defaults to ``split_short``.
    model_names : iterable of str or None, default=None
        Optional subset of models to plot.
    include_ensembles : bool, default=False
        If True, augment bundles with ensemble models (e.g., "Text + Interactions").
    ci : int, default=90
        Confidence interval percentage for error bars.
    ylim : tuple of float or None, default=None
        Y-axis limits. If None, uses dataset/metric-specific defaults.
    sharey : bool, default=False
        If True, use the same y-axis range for all plots (computed as the
        min/max of both datasets' ranges). If False, each dataset pair uses
        its own range.
    figsize : tuple of float or None, default=None
        Figure size.
    savefig : bool, default=True
        Whether to save the figure.
    images_dir : pathlib.Path or None, default=None
        Optional override for output directory.

    Returns
    -------
    tuple
        (fig, axes) where axes is a 1D array of length 4.
    """
    import matplotlib.patches as mpatches

    plotting.apply_plot_theme()

    _warn_if_inferred_selection_mismatch(
        "plot_barplots_two_datasets", dataset_a, dataset_b
    )
    # Load both bundles
    bundle_a = load_results_bundle(dataset_name=dataset_a)
    bundle_b = load_results_bundle(dataset_name=dataset_b)

    # Optionally augment with ensemble models
    if include_ensembles:
        bundle_a = _augment_bundle_with_ensembles(bundle_a)
        bundle_b = _augment_bundle_with_ensembles(bundle_b)

    split_long = split_short if split_long is None else split_long

    # Define windows
    window_short = ("Short Profiles", 1, split_short - 1)
    window_long = ("Long Profiles", split_long + 1, np.inf)

    # Figure setup - 1x4 layout with smaller individual plots
    if figsize is None:
        figsize = (12, 3)
    fig, axes = plt.subplots(1, 4, figsize=figsize, dpi=300)

    # Get dataset-specific ylims
    ylim_a_default = plotting.get_dataset_metric_ylim(dataset_a, metric_name, include_ensembles=False)
    ylim_b_default = plotting.get_dataset_metric_ylim(dataset_b, metric_name, include_ensembles=False)

    if ylim is not None:
        # Explicit ylim overrides everything
        ylim_a = ylim
        ylim_b = ylim
    elif sharey:
        # Shared y-axis: use min/max of both dataset ranges
        if ylim_a_default and ylim_b_default:
            shared_ylim = (
                min(ylim_a_default[0], ylim_b_default[0]),
                max(ylim_a_default[1], ylim_b_default[1]),
            )
        else:
            shared_ylim = ylim_a_default or ylim_b_default
        ylim_a = shared_ylim
        ylim_b = shared_ylim
    else:
        # Each dataset pair uses its own range
        ylim_a = ylim_a_default
        ylim_b = ylim_b_default

    # Helper to plot a single barplot panel
    def _plot_single_panel(
        ax: plt.Axes,
        bundle: plotting.ResultsBundle,
        window: tuple[str, int, int | float],
        show_ylabel: bool = True,
        panel_ylim: tuple[float, float] | None = None,
        show_yticks: bool = True,
    ) -> None:
        model_preds = _select_model_preds(bundle.model_predictions, model_names)
        metric_fn = plotting.get_metric_fn(metric_name)

        # Label overrides for this plot (e.g., "Text (gpt-5)" -> "Text")
        label_overrides = dict(TEXT_LABEL_OVERRIDES)

        # Compute per-user metrics
        rows = []
        for model_name, df in model_preds.items():
            pretty_label = bundle.pretty_model_names.get(model_name, model_name)
            pretty_label = label_overrides.get(pretty_label, pretty_label)
            for user_id, group in df.groupby("user_id"):
                k = group["num_profile_interactions"].iloc[0]
                score = metric_fn(group)
                rows.append({
                    "model": model_name,
                    "pretty_label": pretty_label,
                    "k": k,
                    "metric_score": score,
                })

        if not rows:
            ax.set_title(f"{window[0]} (no data)")
            return

        long_df = pd.DataFrame(rows)

        # Filter by window
        _, k_start, k_end = window
        if np.isfinite(k_end):
            msk = (long_df["k"] >= k_start) & (long_df["k"] <= k_end)
        else:
            msk = long_df["k"] >= k_start
        win_sub = long_df.loc[msk & long_df["metric_score"].notna()].copy()

        if win_sub.empty:
            ax.set_title(f"{window[0]} (no data)")
            return

        order_candidates = _resolve_plot_order(
            bundle,
            model_names=model_names,
            label_overrides=label_overrides,
        )
        available_labels = set(win_sub["pretty_label"].unique())
        order = [lbl for lbl in order_candidates if lbl in available_labels]

        # Filter data to only include models in order_candidates
        win_sub = win_sub[win_sub["pretty_label"].isin(order_candidates)]

        # Build palette - apply same label overrides for color lookup
        model_by_pretty = {}
        for m in model_preds.keys():
            lbl = bundle.pretty_model_names.get(m, m)
            lbl = label_overrides.get(lbl, lbl)
            model_by_pretty[lbl] = m

        palette = {
            lbl: bundle.model_color.get(model_by_pretty.get(lbl), "C0")
            for lbl in order
        }

        # Visual styling
        bar_kws = {"edgecolor": "0.3", "linewidth": 0.8, "alpha": 0.9}
        err_kws = {"linewidth": 1.5, "color": "0.2"}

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
                seed=0,  # reproducible bootstrap CIs across re-renders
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
                seed=0,
                dodge=False,
                ax=ax,
                capsize=0.2,
                err_kws=err_kws,
                **bar_kws,
            )

        # Remove legend from individual panels
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

        # Styling
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)
        if panel_ylim:
            ax.set_ylim(*panel_ylim)
        ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("")

        if not show_yticks:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_ylabel(
            _metric_ylabel(metric_name, bundle.eval_split) if show_ylabel else ""
        )

    # Plot all 4 panels in a single row
    # Dataset A: Short and Long (use ylim_a)
    _plot_single_panel(axes[0], bundle_a, window_short, show_ylabel=True,
                       panel_ylim=ylim_a, show_yticks=True)
    axes[0].set_title("Short history")

    _plot_single_panel(axes[1], bundle_a, window_long, show_ylabel=False,
                       panel_ylim=ylim_a, show_yticks=False)
    axes[1].set_title("Long history")

    # Dataset B: Short and Long (use ylim_b)
    # When sharey=True, hide y-ticks/label on 3rd plot since it shares range with 1st
    _plot_single_panel(axes[2], bundle_b, window_short, show_ylabel=not sharey,
                       panel_ylim=ylim_b, show_yticks=not sharey)
    axes[2].set_title("Short history")

    _plot_single_panel(axes[3], bundle_b, window_long, show_ylabel=False,
                       panel_ylim=ylim_b, show_yticks=False)
    axes[3].set_title("Long history")

    # Build legend from one of the bundles
    model_preds = _select_model_preds(bundle_a.model_predictions, model_names)

    # Label overrides for this plot (e.g., "Text (gpt-5)" -> "Text")
    label_overrides = dict(TEXT_LABEL_OVERRIDES)

    # Build mapping from pretty label (with overrides) to model key
    model_by_pretty = {}
    for m in model_preds.keys():
        lbl = bundle_a.pretty_model_names.get(m, m)
        lbl = label_overrides.get(lbl, lbl)
        model_by_pretty[lbl] = m

    order_candidates = _resolve_plot_order(
        bundle_a,
        model_names=model_names,
        label_overrides=label_overrides,
    )
    available_labels = set(model_by_pretty.keys())
    legend_order = [lbl for lbl in order_candidates if lbl in available_labels]

    legend_handles = []
    legend_labels = []
    for lbl in legend_order:
        model_name = model_by_pretty[lbl]
        col = bundle_a.model_color.get(model_name, "C0")
        legend_handles.append(mpatches.Patch(facecolor=col, edgecolor="0.3", linewidth=0.8, label=lbl))
        legend_labels.append(lbl)

    # Layout first to get proper axis positions
    fig.tight_layout(rect=[0, 0.12, 1, 0.88])

    # Manually adjust positions for different spacing:
    # - Small gap within each dataset pair (0-1 and 2-3)
    # - Larger gap between dataset groups (1-2)
    pos0 = axes[0].get_position()
    pos1 = axes[1].get_position()
    pos2 = axes[2].get_position()
    pos3 = axes[3].get_position()

    # Define spacing parameters
    small_gap = 0.01  # Gap within dataset pairs (where y-ticks are hidden)
    # Gap between dataset groups: smaller when sharey (no y-ticks on 3rd plot)
    large_gap = 0.03 if sharey else 0.08

    # Calculate plot widths (use average width)
    plot_width = (pos0.width + pos1.width + pos2.width + pos3.width) / 4

    # Calculate total width needed
    total_width = 4 * plot_width + 2 * small_gap + large_gap
    # Left margin to center everything
    left_margin = (1.0 - total_width) / 2

    # Reposition each axes
    y0, height = pos0.y0, pos0.height

    # Axes 0: leftmost
    axes[0].set_position([left_margin, y0, plot_width, height])
    # Axes 1: small gap after axes 0
    axes[1].set_position([left_margin + plot_width + small_gap, y0, plot_width, height])
    # Axes 2: large gap after axes 1
    axes[2].set_position([left_margin + 2 * plot_width + small_gap + large_gap, y0, plot_width, height])
    # Axes 3: small gap after axes 2
    axes[3].set_position([left_margin + 3 * plot_width + 2 * small_gap + large_gap, y0, plot_width, height])

    # Update positions for title placement
    pos0 = axes[0].get_position()
    pos1 = axes[1].get_position()
    pos2 = axes[2].get_position()
    pos3 = axes[3].get_position()

    # Dataset A title: centered above axes[0] and axes[1]
    center_a = (pos0.x0 + pos1.x1) / 2
    fig.text(center_a, 0.83, dataset_a_label, ha="center", va="bottom", fontweight="bold")

    # Dataset B title: centered above axes[2] and axes[3]
    center_b = (pos2.x0 + pos3.x1) / 2
    fig.text(center_b, 0.83, dataset_b_label, ha="center", va="bottom", fontweight="bold")

    # Legend - horizontal, closer to the plots
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        ncol=len(legend_handles),
        bbox_to_anchor=(0.5, 0.05),
        loc="lower center",
        frameon=True,
        framealpha=0.9,
        edgecolor="0.8",
    )

    if savefig:
        output_dir = images_dir or bundle_a.images_dir
        split_suffix = (
            f"{split_short}" if split_long == split_short else f"{split_short}-short_{split_long}-long"
        )
        plot_name = (
            f"barplots_two-datasets_{dataset_a}_vs_{dataset_b}_"
            f"metric-{metric_name.replace('_', '-')}_split-{split_suffix}"
        )
        plotting.save_fig(fig, plot_name, images_dir=output_dir, eval_split=bundle_a.eval_split)

    return fig, axes


def plot_barplots_multiple_datasets(
    *,
    datasets: Sequence[str],
    dataset_labels: Sequence[str] | None = None,
    metric_name: str = "roc_auc",
    split_short: int = 20,
    split_long: int | None = None,
    model_names: Iterable[str] | None = None,
    include_ensembles: bool = False,
    ci: int = 95,
    ylim: tuple[float, float] | None = None,
    fixed_ylim: tuple[float, float] | None = None,
    sharey: bool = False,
    figsize: tuple[float, float] | None = None,
    savefig: bool = True,
    images_dir: Path | None = None,
    plot_name_suffix: str | None = None,
    legend_exclude_labels: Iterable[str] | None = None,
    variant: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot barplots comparing multiple datasets with short/long profile splits.

    Each dataset contributes two panels: short profiles (left) and long
    profiles (right). For ``n`` datasets, the figure contains ``2n`` panels
    laid out in a single row.

    Parameters
    ----------
    datasets : sequence of str
        Dataset keys to plot, in the order they should appear.
    dataset_labels : sequence of str or None, default=None
        Display labels for the datasets. If None, uses the dataset keys.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    split_short : int, default=20
        Profile length upper bound for short profiles (strictly below).
    split_long : int or None, default=None
        Profile length lower bound for long profiles (strictly above). If None,
        defaults to ``split_short``.
    model_names : iterable of str or None, default=None
        Optional subset of models to plot.
    include_ensembles : bool, default=False
        If True, augment bundles with ensemble models.
    ci : int, default=90
        Confidence interval percentage for error bars.
    ylim : tuple of float or None, default=None
        Y-axis limits. If None, uses dataset/metric-specific defaults.
    fixed_ylim : tuple of float or None, default=None
        Hard-coded y-axis limits to apply across all subplots. Overrides
        ``ylim`` and dataset-specific defaults when provided.
    sharey : bool, default=False
        If True, use a shared y-axis across all datasets.
    figsize : tuple of float or None, default=None
        Figure size.
    savefig : bool, default=True
        Whether to save the figure.
    images_dir : pathlib.Path or None, default=None
        Optional override for output directory.
    plot_name_suffix : str or None, default=None
        Optional suffix appended to the saved plot filename.
    legend_exclude_labels : iterable of str or None, default=None
        Legend labels to omit from the figure legend.

    Returns
    -------
    tuple
        (fig, axes) where axes is a 1D array of length ``2 * len(datasets)``.
    """
    import matplotlib.patches as mpatches

    if not datasets:
        raise ValueError("datasets must contain at least one dataset key.")

    if dataset_labels is None:
        dataset_labels = list(datasets)
    if len(dataset_labels) != len(datasets):
        raise ValueError("dataset_labels must match the length of datasets.")

    plotting.apply_plot_theme()

    bundles = [
        load_results_bundle(dataset_name=_apply_variant(dataset, variant))
        for dataset in datasets
    ]
    if include_ensembles:
        bundles = [_augment_bundle_with_ensembles(bundle) for bundle in bundles]

    split_long = split_short if split_long is None else split_long

    window_short = ("Short Profiles", 1, split_short - 1)
    window_long = ("Long Profiles", split_long + 1, np.inf)

    n_datasets = len(datasets)
    n_axes = 2 * n_datasets
    if figsize is None:
        figsize = (6 * n_datasets, 3)

    fig, axes = plt.subplots(1, n_axes, figsize=figsize, dpi=300)
    if n_axes == 1:
        axes = np.array([axes])

    # Dataset-specific ylims
    ylims_default = [
        plotting.get_dataset_metric_ylim(dataset, metric_name, include_ensembles=False)
        for dataset in datasets
    ]

    if fixed_ylim is not None:
        ylims = [fixed_ylim for _ in datasets]
    elif ylim is not None:
        ylims = [ylim for _ in datasets]
    elif sharey:
        available = [pair for pair in ylims_default if pair is not None]
        if available:
            ymin = min(pair[0] for pair in available)
            ymax = max(pair[1] for pair in available)
            ylims = [(ymin, ymax) for _ in datasets]
        else:
            ylims = [None for _ in datasets]
    else:
        ylims = ylims_default

    def _plot_single_panel(
        ax: plt.Axes,
        bundle: plotting.ResultsBundle,
        window: tuple[str, int, int | float],
        *,
        show_ylabel: bool = True,
        panel_ylim: tuple[float, float] | None = None,
        show_yticks: bool = True,
    ) -> None:
        model_preds = _select_model_preds(bundle.model_predictions, model_names)
        metric_fn = plotting.get_metric_fn(metric_name)

        label_overrides = dict(TEXT_LABEL_OVERRIDES)

        rows = []
        for model_name, df in model_preds.items():
            pretty_label = bundle.pretty_model_names.get(model_name, model_name)
            pretty_label = label_overrides.get(pretty_label, pretty_label)
            for user_id, group in df.groupby("user_id"):
                k = group["num_profile_interactions"].iloc[0]
                score = metric_fn(group)
                rows.append({
                    "model": model_name,
                    "pretty_label": pretty_label,
                    "k": k,
                    "metric_score": score,
                })

        if not rows:
            ax.set_title(f"{window[0]} (no data)")
            return

        long_df = pd.DataFrame(rows)

        _, k_start, k_end = window
        if np.isfinite(k_end):
            msk = (long_df["k"] >= k_start) & (long_df["k"] <= k_end)
        else:
            msk = long_df["k"] >= k_start
        win_sub = long_df.loc[msk & long_df["metric_score"].notna()].copy()

        if win_sub.empty:
            ax.set_title(f"{window[0]} (no data)")
            return

        order_candidates = _resolve_plot_order(
            bundle,
            model_names=model_names,
            label_overrides=label_overrides,
        )
        available_labels = set(win_sub["pretty_label"].unique())
        order = [lbl for lbl in order_candidates if lbl in available_labels]

        win_sub = win_sub[win_sub["pretty_label"].isin(order_candidates)]

        model_by_pretty = {}
        for m in model_preds.keys():
            lbl = bundle.pretty_model_names.get(m, m)
            lbl = label_overrides.get(lbl, lbl)
            model_by_pretty[lbl] = m

        palette = {
            lbl: bundle.model_color.get(model_by_pretty.get(lbl), "C0")
            for lbl in order
        }

        bar_kws = {"edgecolor": "0.3", "linewidth": 0.8, "alpha": 0.9}
        err_kws = {"linewidth": 1.5, "color": "0.2"}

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
                seed=0,  # reproducible bootstrap CIs across re-renders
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
                seed=0,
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
        if panel_ylim:
            ax.set_ylim(*panel_ylim)
        ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("")

        if not show_yticks:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_ylabel(
            _metric_ylabel(metric_name, bundle.eval_split) if show_ylabel else ""
        )

    for idx, (bundle, panel_ylim) in enumerate(zip(bundles, ylims)):
        short_idx = 2 * idx
        long_idx = short_idx + 1
        show_left_axis = idx == 0 or not sharey

        _plot_single_panel(
            axes[short_idx],
            bundle,
            window_short,
            show_ylabel=show_left_axis,
            panel_ylim=panel_ylim,
            show_yticks=show_left_axis,
        )
        axes[short_idx].set_title("Short history", fontsize=10)

        _plot_single_panel(
            axes[long_idx],
            bundle,
            window_long,
            show_ylabel=False,
            panel_ylim=panel_ylim,
            show_yticks=False,
        )
        axes[long_idx].set_title("Long history", fontsize=10)

    model_preds = _select_model_preds(bundles[0].model_predictions, model_names)
    label_overrides = dict(TEXT_LABEL_OVERRIDES)
    model_by_pretty = {}
    for m in model_preds.keys():
        lbl = bundles[0].pretty_model_names.get(m, m)
        lbl = label_overrides.get(lbl, lbl)
        model_by_pretty[lbl] = m

    order_candidates = _resolve_plot_order(
        bundles[0],
        model_names=model_names,
        label_overrides=label_overrides,
    )
    available_labels = set(model_by_pretty.keys())
    legend_order = [lbl for lbl in order_candidates if lbl in available_labels]

    exclude_labels = set(legend_exclude_labels or [])
    legend_handles = []
    legend_labels = []
    for lbl in legend_order:
        if lbl in exclude_labels:
            continue
        model_name = model_by_pretty[lbl]
        col = bundles[0].model_color.get(model_name, "C0")
        legend_handles.append(mpatches.Patch(facecolor=col, edgecolor="0.3", linewidth=0.8, label=lbl))
        legend_labels.append(lbl)

    fig.tight_layout(rect=[0, 0.12, 1, 0.88])

    pos0 = axes[0].get_position()
    y0, height = pos0.y0, pos0.height

    small_gap = 0.01
    large_gap = 0.03 if sharey else 0.08
    plot_width = np.mean([ax.get_position().width for ax in axes])
    total_width = n_axes * plot_width + n_datasets * small_gap + max(0, n_datasets - 1) * large_gap
    left_margin = (1.0 - total_width) / 2

    current_x = left_margin
    for idx in range(n_datasets):
        axes[2 * idx].set_position([current_x, y0, plot_width, height])
        axes[2 * idx + 1].set_position([current_x + plot_width + small_gap, y0, plot_width, height])
        current_x += 2 * plot_width + small_gap + large_gap

    for idx, dataset_label in enumerate(dataset_labels):
        pos_left = axes[2 * idx].get_position()
        pos_right = axes[2 * idx + 1].get_position()
        center_x = (pos_left.x0 + pos_right.x1) / 2
        fig.text(center_x, 0.815, dataset_label, ha="center", va="bottom", fontweight="bold")

    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        ncol=len(legend_handles),
        bbox_to_anchor=(0.5, 0.05),
        loc="lower center",
        frameon=True,
        framealpha=0.9,
        edgecolor="0.8",
        columnspacing=1.2,
        handletextpad=0.5,
        borderpad=0.3,
    )

    if savefig:
        output_dir = images_dir or bundles[0].images_dir

        def _shorten_dataset_name(name: str) -> str:
            if name.startswith("goodreads_"):
                return name.replace("goodreads_", "", 1)
            if name.startswith("amazon_"):
                return name.replace("amazon_", "", 1)
            return name

        datasets_slug = "_vs_".join(_shorten_dataset_name(name) for name in datasets)
        split_suffix = (
            f"{split_short}" if split_long == split_short else f"{split_short}-short_{split_long}-long"
        )
        plot_name = (
            f"barplots_multi-datasets_{datasets_slug}_"
            f"metric-{metric_name.replace('_', '-')}_split-{split_suffix}"
        )
        if plot_name_suffix:
            plot_name = f"{plot_name}_{plotting.sanitize_name(plot_name_suffix)}"
        plotting.save_fig(fig, plot_name, images_dir=output_dir, eval_split=bundles[0].eval_split)

    return fig, axes


def plot_barplots_all_users_multiple_datasets(
    *,
    datasets: Sequence[str],
    dataset_labels: Sequence[str] | None = None,
    metric_name: str = "roc_auc",
    model_names: Iterable[str] | None = None,
    include_ensembles: bool = False,
    ci: int = 95,
    ylim: tuple[float, float] | None = None,
    fixed_ylim: tuple[float, float] | None = None,
    sharey: bool = False,
    figsize: tuple[float, float] | None = None,
    savefig: bool = True,
    images_dir: Path | None = None,
    plot_name_suffix: str | None = None,
    legend_exclude_labels: Iterable[str] | None = None,
    dataset_group_sizes: Sequence[int] | None = None,
    fixed_ylim_per_group: Sequence[tuple[float, float]] | None = None,
    legend_ncol: int | None = None,
    stacked_groups: bool = False,
    legend_label_replacements: Mapping[str, str] | None = None,
    profile_windows: Sequence[tuple[str, float, float]] | None = None,
    variant: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot barplots comparing multiple datasets using all users (no profile split).

    Each dataset contributes one panel. For ``n`` datasets, the figure
    contains ``n`` panels laid out in a single row, or — when
    ``stacked_groups`` is set — one row per entry in
    ``dataset_group_sizes`` (e.g. ``[3, 3]`` gives a 2x3 grid with the
    first 3 datasets on the top row).

    Parameters
    ----------
    datasets : sequence of str
        Dataset keys to plot, in the order they should appear.
    dataset_labels : sequence of str or None, default=None
        Display labels for the datasets. If None, uses the dataset keys.
    metric_name : str, default="roc_auc"
        Metric name to compute.
    model_names : iterable of str or None, default=None
        Optional subset of models to plot.
    include_ensembles : bool, default=False
        If True, augment bundles with ensemble models.
    ci : int, default=90
        Confidence interval percentage for error bars.
    ylim : tuple of float or None, default=None
        Y-axis limits. If None, uses dataset/metric-specific defaults.
    fixed_ylim : tuple of float or None, default=None
        Hard-coded y-axis limits to apply across all subplots. Overrides
        ``ylim`` and dataset-specific defaults when provided.
    sharey : bool, default=False
        If True, use a shared y-axis across all datasets.
    figsize : tuple of float or None, default=None
        Figure size.
    savefig : bool, default=True
        Whether to save the figure.
    images_dir : pathlib.Path or None, default=None
        Optional override for output directory.
    plot_name_suffix : str or None, default=None
        Optional suffix appended to the saved plot filename.
    legend_exclude_labels : iterable of str or None, default=None
        Legend labels to omit from the figure legend.
    dataset_group_sizes : sequence of int or None, default=None
        Optional grouping of datasets for visual spacing. For example,
        ``[3, 3]`` places a larger gap between the 3rd and 4th panels.
        Must sum to ``len(datasets)``.
    stacked_groups : bool, default=False
        If True, lay out each dataset group on its own row instead of a
        single row of panels (requires ``dataset_group_sizes``). The
        shared legend is centered below the bottom row.
    legend_label_replacements : mapping of str to str or None, default=None
        Optional substring replacements applied to legend labels only
        (e.g. ``{"Categorical": "Categ."}`` to shrink a wide legend).
        Bar ordering/colors still key off the unabbreviated labels.
    profile_windows : sequence of (label, min_k, max_k) or None, default=None
        Optional per-user profile-interaction windows. When set, each
        dataset contributes one panel per window (filtered to users with
        ``min_k <= num_profile_interactions <= max_k``) instead of a
        single all-users panel. Window labels become small per-panel
        titles and the dataset label is centered above each window pair.
        Not supported together with ``stacked_groups``.

    Returns
    -------
    tuple
        (fig, axes) where axes is a 1D array of length
        ``len(datasets) * max(1, len(profile_windows))``.
    """
    import matplotlib.patches as mpatches

    if not datasets:
        raise ValueError("datasets must contain at least one dataset key.")

    if dataset_labels is None:
        dataset_labels = list(datasets)
    if len(dataset_labels) != len(datasets):
        raise ValueError("dataset_labels must match the length of datasets.")

    if dataset_group_sizes is not None:
        if sum(dataset_group_sizes) != len(datasets):
            raise ValueError(
                f"dataset_group_sizes must sum to {len(datasets)}, "
                f"got {sum(dataset_group_sizes)}."
            )
    if stacked_groups and dataset_group_sizes is None:
        raise ValueError("stacked_groups requires dataset_group_sizes to be set.")
    if profile_windows is not None and stacked_groups:
        raise ValueError("profile_windows is not supported with stacked_groups.")
    if profile_windows is not None and not profile_windows:
        raise ValueError("profile_windows must be non-empty when provided.")

    plotting.apply_plot_theme()

    bundles = [
        load_results_bundle(dataset_name=_apply_variant(dataset, variant))
        for dataset in datasets
    ]
    if include_ensembles:
        bundles = [_augment_bundle_with_ensembles(bundle) for bundle in bundles]

    n_datasets = len(datasets)
    n_windows = len(profile_windows) if profile_windows is not None else 1
    n_panels = n_datasets * n_windows
    if stacked_groups:
        n_rows = len(dataset_group_sizes)
        n_cols = max(dataset_group_sizes)
        if figsize is None:
            figsize = (2.0 * n_cols, 2.5 * n_rows)
        fig, axes_grid = plt.subplots(
            n_rows, n_cols, figsize=figsize, dpi=300, squeeze=False,
        )
        # Flatten group-by-group so panel index == dataset index; hide
        # unused trailing axes on rows shorter than the widest group.
        flat_axes = []
        for row, group_size in enumerate(dataset_group_sizes):
            for col in range(n_cols):
                if col < group_size:
                    flat_axes.append(axes_grid[row, col])
                else:
                    axes_grid[row, col].set_visible(False)
        axes = np.array(flat_axes)
    else:
        if figsize is None:
            figsize = (2.0 * n_panels, 2.5)
        fig, axes = plt.subplots(1, n_panels, figsize=figsize, dpi=300)
        if n_panels == 1:
            axes = np.array([axes])

    # Dataset-specific ylims
    ylims_default = [
        plotting.get_dataset_metric_ylim(dataset, metric_name, include_ensembles=False)
        for dataset in datasets
    ]

    if fixed_ylim_per_group is not None:
        if dataset_group_sizes is None:
            raise ValueError(
                "fixed_ylim_per_group requires dataset_group_sizes to be set."
            )
        if len(fixed_ylim_per_group) != len(dataset_group_sizes):
            raise ValueError(
                "fixed_ylim_per_group must have one entry per group in "
                "dataset_group_sizes."
            )
        ylims = []
        for size, group_ylim in zip(dataset_group_sizes, fixed_ylim_per_group):
            ylims.extend([group_ylim] * size)
    elif fixed_ylim is not None:
        ylims = [fixed_ylim for _ in datasets]
    elif ylim is not None:
        ylims = [ylim for _ in datasets]
    elif sharey:
        available = [pair for pair in ylims_default if pair is not None]
        if available:
            ymin = min(pair[0] for pair in available)
            ymax = max(pair[1] for pair in available)
            ylims = [(ymin, ymax) for _ in datasets]
        else:
            ylims = [None for _ in datasets]
    else:
        ylims = ylims_default

    group_start_indices: set[int] = {0}
    if dataset_group_sizes is not None:
        cum = 0
        for size in dataset_group_sizes:
            group_start_indices.add(cum)
            cum += size
    # Same group starts in panel coordinates (panels = datasets x windows).
    panel_group_start_indices = {i * n_windows for i in group_start_indices}

    label_overrides = dict(TEXT_LABEL_OVERRIDES)

    def _build_user_metric_df(bundle: plotting.ResultsBundle) -> pd.DataFrame:
        """Per-user metric scores for one dataset (built once per dataset)."""
        model_preds = _select_model_preds(bundle.model_predictions, model_names)
        metric_fn = plotting.get_metric_fn(metric_name)

        rows = []
        for model_name_inner, df in model_preds.items():
            pretty_label = bundle.pretty_model_names.get(model_name_inner, model_name_inner)
            pretty_label = label_overrides.get(pretty_label, pretty_label)
            for user_id, group in df.groupby("user_id"):
                k = group["num_profile_interactions"].iloc[0]
                score = metric_fn(group)
                rows.append({
                    "model": model_name_inner,
                    "pretty_label": pretty_label,
                    "k": k,
                    "metric_score": score,
                })
        return pd.DataFrame(rows)

    def _plot_single_panel(
        ax: plt.Axes,
        bundle: plotting.ResultsBundle,
        long_df: pd.DataFrame,
        *,
        show_ylabel: bool = True,
        panel_ylim: tuple[float, float] | None = None,
        show_yticks: bool = True,
        k_range: tuple[float, float] = (1, np.inf),
    ) -> None:
        model_preds = _select_model_preds(bundle.model_predictions, model_names)

        if long_df.empty:
            ax.set_title("(no data)")
            return

        k_min, k_max = k_range
        win_sub = long_df.loc[
            (long_df["k"] >= k_min)
            & (long_df["k"] <= k_max)
            & long_df["metric_score"].notna()
        ].copy()

        if win_sub.empty:
            ax.set_title("(no data)")
            return

        order_candidates = _resolve_plot_order(
            bundle,
            model_names=model_names,
            label_overrides=label_overrides,
        )
        available_labels = set(win_sub["pretty_label"].unique())
        order = [lbl for lbl in order_candidates if lbl in available_labels]

        win_sub = win_sub[win_sub["pretty_label"].isin(order_candidates)]

        model_by_pretty = {}
        for m in model_preds.keys():
            lbl = bundle.pretty_model_names.get(m, m)
            lbl = label_overrides.get(lbl, lbl)
            model_by_pretty[lbl] = m

        palette = {
            lbl: bundle.model_color.get(model_by_pretty.get(lbl), "C0")
            for lbl in order
        }

        bar_kws = {"edgecolor": "0.3", "linewidth": 0.8, "alpha": 0.9}
        err_kws = {"linewidth": 1.5, "color": "0.2"}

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
                seed=0,  # reproducible bootstrap CIs across re-renders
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
                seed=0,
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
        if panel_ylim:
            ax.set_ylim(*panel_ylim)
        ax.grid(axis="y", alpha=0.4, linestyle="--", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("")

        if not show_yticks:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        else:
            ax.tick_params(axis="y", pad=1.5)

        ax.set_ylabel(
            _metric_ylabel(metric_name, bundle.eval_split) if show_ylabel else ""
        )

    # Render each panel (one per dataset, or one per dataset x window)
    per_group_ylim_active = fixed_ylim_per_group is not None
    windows = (
        list(profile_windows) if profile_windows is not None
        else [(None, 1, np.inf)]
    )
    for ds_idx, (bundle, panel_ylim, label) in enumerate(
        zip(bundles, ylims, dataset_labels)
    ):
        long_df = _build_user_metric_df(bundle)
        for win_idx, (win_label, k_min, k_max) in enumerate(windows):
            idx = ds_idx * n_windows + win_idx
            if stacked_groups:
                # Each group is a row: its first panel is the row's leftmost.
                show_yticks = idx in panel_group_start_indices
                show_ylabel = show_yticks
            elif per_group_ylim_active:
                show_yticks = idx in panel_group_start_indices
                show_ylabel = idx == 0
            else:
                show_yticks = idx == 0 or not sharey
                show_ylabel = show_yticks

            _plot_single_panel(
                axes[idx],
                bundle,
                long_df,
                show_ylabel=show_ylabel,
                panel_ylim=panel_ylim,
                show_yticks=show_yticks,
                k_range=(k_min, k_max),
            )
            if profile_windows is not None:
                # Window label as a small per-panel title; the bold dataset
                # label is drawn later, centered above the window pair.
                axes[idx].set_title(win_label, fontsize=8)
            else:
                axes[idx].set_title(label, fontsize=10, fontweight="bold")
    plotting.widen_ylim_to_fit_data(axes)

    # Build shared legend from first bundle
    model_preds_legend = _select_model_preds(bundles[0].model_predictions, model_names)
    label_overrides = dict(TEXT_LABEL_OVERRIDES)
    model_by_pretty = {}
    for m in model_preds_legend.keys():
        lbl = bundles[0].pretty_model_names.get(m, m)
        lbl = label_overrides.get(lbl, lbl)
        model_by_pretty[lbl] = m

    order_candidates = _resolve_plot_order(
        bundles[0],
        model_names=model_names,
        label_overrides=label_overrides,
    )
    available_labels = set(model_by_pretty.keys())
    legend_order = [lbl for lbl in order_candidates if lbl in available_labels]

    exclude_labels = set(legend_exclude_labels or [])
    legend_handles = []
    legend_labels = []
    for lbl in legend_order:
        if lbl in exclude_labels:
            continue
        mn = model_by_pretty[lbl]
        col = bundles[0].model_color.get(mn, "C0")
        display_lbl = lbl
        for old, new in (legend_label_replacements or {}).items():
            display_lbl = display_lbl.replace(old, new)
        legend_handles.append(
            mpatches.Patch(
                facecolor=col, edgecolor="0.3", linewidth=0.8, label=display_lbl,
            )
        )
        legend_labels.append(display_lbl)

    effective_ncol = legend_ncol if legend_ncol is not None else len(legend_handles)
    n_legend_rows = max(1, -(-len(legend_handles) // max(effective_ncol, 1)))
    legend_anchor_x = 0.5
    if stacked_groups:
        bottom_rect = 0.06 + 0.045 * (n_legend_rows - 1)
        fig.tight_layout(rect=[0, bottom_rect, 1, 1.0])
        fig.subplots_adjust(wspace=0.06)
        legend_anchor_y = 0.0
        # Center the legend on the panel span, not the figure: the y-axis
        # ticks/labels shift the panel grid right of figure center.
        x_left = min(ax.get_position().x0 for ax in axes)
        x_right = max(ax.get_position().x1 for ax in axes)
        legend_anchor_x = (x_left + x_right) / 2
    else:
        bottom_rect = 0.15 + 0.06 * (n_legend_rows - 1)
        # Windowed panels need extra headroom for the bold dataset labels
        # drawn above the small per-panel window titles.
        top_rect = 0.86 if profile_windows is not None else 0.92
        fig.tight_layout(rect=[0, bottom_rect, 1, top_rect])
        legend_anchor_y = 0.05

    # Reposition panels with optional group spacing (single-row layout only;
    # the stacked layout keeps the subplots-grid positions).
    if stacked_groups:
        pass
    elif dataset_group_sizes is not None:
        pos0 = axes[0].get_position()
        y0, height = pos0.y0, pos0.height
        plot_width = np.mean([ax.get_position().width for ax in axes])
        # Three-level gap hierarchy: window pair < dataset < dataset family.
        if profile_windows is not None:
            pair_gap = 0.003
            within_gap = 0.012
            between_gap = 0.030
        else:
            pair_gap = 0.0
            within_gap = 0.005
            between_gap = 0.045 if per_group_ylim_active else 0.015
        n_pair_gaps = n_datasets * (n_windows - 1)
        n_within_gaps = n_datasets - len(dataset_group_sizes)
        n_between_gaps = len(dataset_group_sizes) - 1
        total_width = (
            n_panels * plot_width + n_pair_gaps * pair_gap
            + n_within_gaps * within_gap + n_between_gaps * between_gap
        )
        left_margin = (1.0 - total_width) / 2

        current_x = left_margin
        panel_idx = 0
        for group_idx, group_size in enumerate(dataset_group_sizes):
            for i in range(group_size):
                for w in range(n_windows):
                    axes[panel_idx].set_position(
                        [current_x, y0, plot_width, height]
                    )
                    current_x += plot_width
                    if w < n_windows - 1:
                        current_x += pair_gap
                    panel_idx += 1
                if i < group_size - 1:
                    current_x += within_gap
            if group_idx < len(dataset_group_sizes) - 1:
                current_x += between_gap
    else:
        pos0 = axes[0].get_position()
        y0, height = pos0.y0, pos0.height
        plot_width = np.mean([ax.get_position().width for ax in axes])
        uniform_gap = 0.01
        total_width = n_panels * plot_width + (n_panels - 1) * uniform_gap
        left_margin = (1.0 - total_width) / 2

        current_x = left_margin
        for idx in range(n_panels):
            axes[idx].set_position([current_x, y0, plot_width, height])
            current_x += plot_width + uniform_gap

    # Bold dataset labels centered above each dataset's window pair.
    if profile_windows is not None:
        for ds_idx, label in enumerate(dataset_labels):
            first = axes[ds_idx * n_windows].get_position()
            last = axes[ds_idx * n_windows + n_windows - 1].get_position()
            fig.text(
                (first.x0 + last.x1) / 2,
                max(first.y1, last.y1) + 0.085,
                label,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        ncol=effective_ncol,
        bbox_to_anchor=(legend_anchor_x, legend_anchor_y),
        loc="lower center",
        frameon=True,
        framealpha=0.9,
        edgecolor="0.8",
        columnspacing=1.2,
        handletextpad=0.5,
        borderpad=0.3,
    )

    if savefig:
        output_dir = images_dir or bundles[0].images_dir

        def _shorten_dataset_name(name: str) -> str:
            if name.startswith("goodreads_"):
                return name.replace("goodreads_", "", 1)
            if name.startswith("amazon_"):
                return name.replace("amazon_", "", 1)
            return name

        datasets_slug = "_vs_".join(
            _shorten_dataset_name(name) for name in datasets
        )
        plot_name = (
            f"barplots_all-users_{datasets_slug}_"
            f"metric-{metric_name.replace('_', '-')}"
        )
        if plot_name_suffix:
            plot_name = f"{plot_name}_{plotting.sanitize_name(plot_name_suffix)}"
        plotting.save_fig(
            fig, plot_name, images_dir=output_dir,
            eval_split=bundles[0].eval_split,
        )

    return fig, axes


def _resolve_main_keys(
    initial_dataset: str,
    *,
    omit_unsupervised_tabular: bool,
    variant: str | None = None,
) -> tuple[
    plotting.ResultsBundle, str, str, str | None, str, list[str], list[str],
]:
    """Resolve standard model keys from a starter dataset bundle.

    Returns
    -------
    tuple
        ``(bundle, popularity_key, cf_key, llm_key, tabular_key,
        model_names, model_names_with_all_ensembles)``.
    """
    bundle = load_results_bundle(
        dataset_name=_apply_variant(initial_dataset, variant)
    )
    available_models = list(bundle.model_predictions.keys())
    if not available_models:
        raise RuntimeError(f"No models available in bundle for {initial_dataset}.")

    # Augment bundle with ensembles (2-way and 3-way, excluding Random and Popularity)
    bundle = _augment_bundle_with_ensembles(bundle)

    pretty_to_key = {label: key for key, label in bundle.pretty_model_names.items()}
    llm_key = bundle.llm_model_key
    if llm_key is None:
        print(
            f"Warning: No LLM model key found in {initial_dataset} bundle; "
            "LLM-dependent plots may be skipped."
        )
    cf_key = pretty_to_key.get("Interactions", "CollaborativeFilteringClassifier")
    popularity_key = pretty_to_key.get("Popularity", "PopularityClassifier")
    tabular_key = pretty_to_key.get("Categorical", "SupervisedTabularClassifier")
    unsup_tabular_key = pretty_to_key.get("Unsupervised Tabular", "TabularClassifier")

    # Build model list: base models + selected ensemble
    model_names = [
        popularity_key,
        cf_key,
        llm_key,
        tabular_key,
        "Text + Interactions + Categorical",
    ]
    model_names_with_all_ensembles = [
        llm_key,
        "Text + Categorical",
        "Text + Interactions",
        "Interactions + Categorical",
        "Text + Interactions + Categorical",
    ]

    # Remove None entries (e.g. when llm_key is not available)
    model_names = [m for m in model_names if m is not None]
    model_names_with_all_ensembles = [
        m for m in model_names_with_all_ensembles if m is not None
    ]

    # Optionally omit Unsupervised Tabular from all model lists
    if omit_unsupervised_tabular:
        model_names = [m for m in model_names if m != unsup_tabular_key]
        model_names_with_all_ensembles = [
            m for m in model_names_with_all_ensembles if m != unsup_tabular_key
        ]

    missing_models = [
        name for name in model_names if name not in bundle.model_predictions
    ]
    if missing_models:
        print(
            f"Warning: missing models in {initial_dataset} predictions; "
            f"skipping {missing_models}."
        )
        model_names = [name for name in model_names if name in bundle.model_predictions]

    missing_ensemble_models = [
        name for name in model_names_with_all_ensembles
        if name not in bundle.model_predictions
    ]
    if missing_ensemble_models:
        print(
            f"Warning: missing models in {initial_dataset} predictions; "
            f"skipping {missing_ensemble_models}."
        )
        model_names_with_all_ensembles = [
            name for name in model_names_with_all_ensembles
            if name in bundle.model_predictions
        ]

    print(f"[{initial_dataset}] Plotting with models: {model_names}")
    return (
        bundle, popularity_key, cf_key, llm_key, tabular_key,
        model_names, model_names_with_all_ensembles,
    )


def run_goodreads_plots(
    *, omit_unsupervised_tabular: bool, variant: str | None = None,
    metric_name: str = "roc_auc",
) -> None:
    """Generate the Goodreads paper plots (3 Goodreads dataset subplots).

    Generates plots for both the validation and test splits. ``metric_name``
    is the average per-user metric driving the "main" plots (first-page,
    all-ensembles, moving averages, dominance). The hardcoded NDCG@10 /
    Precision@10 / MRR / Recall@10 barplot calls inside this suite are
    left alone — their filenames already carry their own metric slug.
    """
    # The hand-picked `fixed_ylim` / `ylim` values below are tuned for
    # ROC AUC ranges. When the user picks NDCG@10 or MRR, drop them so the
    # plotting helpers auto-scale to whatever range the metric lives in.
    def _auc_only(rng):
        return rng if metric_name == "roc_auc" else None

    base_datasets = ["goodreads_history", "goodreads_fantasy", "goodreads_mystery"]
    dataset_labels = ["GR History", "GR Fantasy", "GR Thriller"]

    for split_suffix in ("", "_test"):
        split_label = "test" if split_suffix == "_test" else "validation"
        print(f"\n=== Goodreads: generating {split_label} split plots ===")

        datasets = [d + split_suffix for d in base_datasets]

        (
            _bundle, popularity_key, cf_key, llm_key, tabular_key,
            model_names, model_names_with_all_ensembles,
        ) = _resolve_main_keys(
            datasets[0], omit_unsupervised_tabular=omit_unsupervised_tabular,
            variant=variant,
        )
        multi_images_dir = _multi_dataset_images_dir(_bundle, "goodreads_all")

        def _try_plot(label, fn, *args, **kwargs):
            """Run a plot function, catching and reporting errors."""
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                print(f"WARNING: {split_label} plot '{label}' failed: {exc}")

        # ### PAPER PLOTS ###
        # ## BAR PLOTS ##
        # 1st page plot: barplots comparing Fantasy vs History vs Mystery with short/long profile splits
        _try_plot(
            "first-page barplots", plot_barplots_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            split_short=10,
            split_long=40,
            model_names=model_names,
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="first-page",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Barplot with all ensembles
        _try_plot(
            "all-ensembles barplots", plot_barplots_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            split_short=10,
            split_long=40,
            model_names=model_names_with_all_ensembles,
            ci=95,
            fixed_ylim=_auc_only((0.70, 0.86)),
            savefig=True,
            figsize=(8.7, 2.5),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="all-ensembles",
            legend_exclude_labels=["Text"],
            images_dir=multi_images_dir,
            variant=variant,
        )

        # NDCG@10 barplots: Interactions vs Categorical vs Text vs full ensemble
        _try_plot(
            "ndcg-at-10 barplots", plot_barplots_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="ndcg_at_10",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.10, 0.65),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="ndcg-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Precision@10 barplots
        _try_plot(
            "precision-at-10 barplots", plot_barplots_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="precision_at_10",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.10, 0.60),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="precision-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # MRR barplots
        _try_plot(
            "mrr barplots", plot_barplots_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="mean_reciprocal_rank",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.25, 0.90),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="mrr",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Recall @ 10
        _try_plot(
            "recall-at-10 barplots", plot_barplots_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="recall_at_10",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.10, 0.60),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="recall_at_10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # ### ### ###
        # ### ### ###

        # 2nd page plot: moving averages across datasets (LLM vs Interactions + Popularity)
        _try_plot(
            "text-vs-interactions moving avg", plot_metric_moving_average_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            model_names=[popularity_key, cf_key, llm_key],
            shade_between_models=(llm_key, cf_key),
            shade_color="#f8d7da",
            plot_scatter=False,
            sharey=True,
            fixed_ylim=_auc_only((0.52, 0.80)),
            legend_loc="lower right",
            include_user_counts=True,
            plot_name_suffix="text-vs-interactions",
            savefig=True,
            figsize=(9, 2.2),
            images_dir=multi_images_dir,
            variant=variant,
        )

        # 3rd page plot: moving averages across datasets (LLM vs Categorical + Popularity)
        _try_plot(
            "text-vs-tabular moving avg", plot_metric_moving_average_text_vs_tabular,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            sharey=True,
            fixed_ylim=_auc_only((0.52, 0.80)),
            include_user_counts=False,
            savefig=True,
            figsize=(7, 2),
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Longer horizon plot
        _try_plot(
            "all-models long-horizon moving avg", plot_metric_moving_average_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=100,
            window_size=30,
            model_names=[popularity_key, cf_key, tabular_key, llm_key, "Text + Interactions + Categorical"],
            include_ensembles=True,
            plot_scatter=False,
            sharey=True,
            fixed_ylim=_auc_only((0.55, 0.88)),
            legend_outside=True,
            legend_outside_ncol=5,
            include_user_counts=False,
            plot_name_suffix="all-models_long-horizon",
            savefig=True,
            figsize=(9, 2.2),
            images_dir=multi_images_dir,
            variant=variant,
        )


def run_amazon_plots(
    *, omit_unsupervised_tabular: bool, variant: str | None = None,
    metric_name: str = "roc_auc",
) -> None:
    """Generate the Amazon paper plots (3 Amazon dataset subplots).

    Mirrors :func:`run_goodreads_plots` but with Amazon datasets and without
    fixed ``ylim`` overrides — Amazon metric ranges differ markedly across
    sub-categories, so each plot relies on the per-dataset defaults from
    ``plotting.YLIMS`` (combined via ``sharey=True``). Generates plots for
    both the validation and test splits.
    """
    base_datasets = ["amazon_toys_games", "amazon_movies_tv", "amazon_digital_music"]
    dataset_labels = ["AZ Toys&Games", "AZ Movies&TV", "AZ Music"]

    for split_suffix in ("", "_test"):
        split_label = "test" if split_suffix == "_test" else "validation"
        print(f"\n=== Amazon: generating {split_label} split plots ===")

        datasets = [d + split_suffix for d in base_datasets]

        (
            _bundle, popularity_key, cf_key, llm_key, tabular_key,
            model_names, model_names_with_all_ensembles,
        ) = _resolve_main_keys(
            datasets[0], omit_unsupervised_tabular=omit_unsupervised_tabular,
            variant=variant,
        )
        multi_images_dir = _multi_dataset_images_dir(_bundle, "amazon_all")

        # ### BAR PLOTS ###
        # 1st page plot (Amazon): barplots comparing Digital Music vs Movies & TV vs Toys & Games
        plot_barplots_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            split_short=10,
            split_long=40,
            model_names=model_names,
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="first-page",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Barplot with all ensembles (Amazon)
        plot_barplots_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            split_short=10,
            split_long=40,
            model_names=model_names_with_all_ensembles,
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="all-ensembles",
            legend_exclude_labels=["Text"],
            images_dir=multi_images_dir,
            variant=variant,
        )

        # NDCG@10 barplots (Amazon)
        plot_barplots_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="ndcg_at_10",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                llm_key,
                tabular_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.10, 0.85),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="ndcg-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Precision@10 barplots (Amazon)
        plot_barplots_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="precision_at_10",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                llm_key,
                tabular_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.10, 0.75),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="precision-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # MRR barplots (Amazon)
        plot_barplots_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="mean_reciprocal_rank",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                llm_key,
                tabular_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.25, 1.00),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="mrr",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Recall @ 10 (Amazon)
        plot_barplots_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="recall_at_10",
            split_short=10,
            split_long=40,
            model_names=[
                popularity_key,
                cf_key,
                llm_key,
                tabular_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=(8.7, 2.5),
            fixed_ylim=(0.10, 0.80),
            sharey=True,
            include_ensembles=True,
            plot_name_suffix="recall_at_10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # ### ### ###
        # ### ### ###

        # 2nd page plot (Amazon): moving averages across Amazon datasets
        plot_metric_moving_average_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            model_names=[popularity_key, cf_key, llm_key],
            shade_between_models=(llm_key, cf_key),
            shade_color="#f8d7da",
            plot_scatter=False,
            sharey=True,
            legend_loc="lower right",
            include_user_counts=False,
            plot_name_suffix="text-vs-interactions",
            savefig=True,
            figsize=(9, 2.2),
            images_dir=multi_images_dir,
            variant=variant,
        )

        # 3rd page plot (Amazon): moving averages across Amazon datasets
        # Direct call (instead of plot_metric_moving_average_text_vs_tabular) so
        # the model order can be customized: Text comes before Categorical per the
        # Amazon-specific plotting order.
        plot_metric_moving_average_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            model_names=[popularity_key, llm_key, tabular_key],
            shade_between_models=(llm_key, tabular_key),
            shade_color="#f8d7da",
            plot_scatter=False,
            sharey=True,
            include_user_counts=False,
            plot_name_suffix="text-vs-tabular",
            savefig=True,
            figsize=(7, 2),
            legend_loc="lower right",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Longer horizon plot (Amazon)
        plot_metric_moving_average_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=100,
            window_size=30,
            model_names=[popularity_key, cf_key, llm_key, tabular_key, "Text + Interactions + Categorical"],
            include_ensembles=True,
            plot_scatter=False,
            sharey=True,
            legend_outside=True,
            legend_outside_ncol=5,
            include_user_counts=False,
            plot_name_suffix="all-models_long-horizon",
            savefig=True,
            figsize=(9, 2.2),
            images_dir=multi_images_dir,
            variant=variant,
        )


def run_combined_plots(
    *, omit_unsupervised_tabular: bool, variant: str | None = None,
    metric_name: str = "roc_auc", paper_only: bool = False, main_only: bool = False,
) -> None:
    """Generate the combined AZ+GR all-users plots (6 datasets, 1 panel each).

    Mirrors the plot suites from :func:`run_goodreads_plots` and
    :func:`run_amazon_plots` but with all 6 datasets side-by-side, using
    all users (no short/long profile split) for barplots.

    The paper and main-only modes use test users. The full suite processes both splits.
    """
    def _auc_only(rng):
        return rng if metric_name == "roc_auc" else None

    base_datasets = [
        "amazon_toys_games",
        "amazon_movies_tv",
        "amazon_digital_music",
        "goodreads_history",
        "goodreads_fantasy",
        "goodreads_mystery",
    ]
    dataset_labels = [
        "AZ Toys&Games",
        "AZ Movies&TV",
        "AZ Music",
        "GR History",
        "GR Fantasy",
        "GR Thriller",
    ]
    group_sizes = [3, 3]
    # Match the width of Figure 1 in plot_cf_scaling_curve.py.
    barplot_figsize = (17.0, 2.5)
    barplot_ensembles_figsize = (17.0, 2.5)
    moving_avg_figsize = (17.0, 2.2)
    moving_avg_narrow_figsize = (17.0, 2.2)

    for split_suffix in (("_test",) if paper_only or main_only else ("", "_test")):
        split_label = "test" if split_suffix == "_test" else "validation"
        print(f"\n=== Combined AZ+GR: generating {split_label} split plots ===")

        datasets = [d + split_suffix for d in base_datasets]

        (
            _bundle, popularity_key, cf_key, llm_key, tabular_key,
            model_names, model_names_with_all_ensembles,
        ) = _resolve_main_keys(
            datasets[0], omit_unsupervised_tabular=omit_unsupervised_tabular,
            variant=variant,
        )
        multi_images_dir = _multi_dataset_images_dir(
            _bundle, "amazon_and_goodreads_all"
        )

        def _try_plot(label, fn, *args, **kwargs):
            """Run a plot function, catching and reporting errors."""
            if main_only or paper_only:
                suffix = kwargs["plot_name_suffix"]
                main = suffix in {"all-ensembles-ndcg-at-10-stacked", "all-ensembles-ndcg-at-10"}
                supplement = suffix.endswith("-cold-warm") or suffix == "text-vs-tabular"
                if main or (supplement and not main_only):
                    fn(*args, **kwargs)
                return
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                print(f"WARNING: {split_label} plot '{label}' failed: {exc}")

        # ### BAR PLOTS (all-users, 6 panels) ###
        # Base models + 3-way ensemble (ROC AUC)
        _try_plot(
            "combined base-models barplots",
            plot_barplots_all_users_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            model_names=model_names,
            ci=95,
            savefig=True,
            figsize=barplot_figsize,
            fixed_ylim=_auc_only((0.50, 0.95)),
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            plot_name_suffix="base-models",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # All ensembles (ROC AUC)
        _try_plot(
            "combined all-ensembles barplots",
            plot_barplots_all_users_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            model_names=model_names_with_all_ensembles,
            ci=95,
            savefig=True,
            figsize=barplot_ensembles_figsize,
            fixed_ylim_per_group=[(0.725, 0.95), (0.70, 0.84)],
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            legend_ncol=3,
            plot_name_suffix="all-ensembles",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # NDCG@10
        _try_plot(
            "combined ndcg-at-10 barplots",
            plot_barplots_all_users_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="ndcg_at_10",
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=barplot_figsize,
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            plot_name_suffix="ndcg-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Precision@10
        _try_plot(
            "combined precision-at-10 barplots",
            plot_barplots_all_users_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="precision_at_10",
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=barplot_figsize,
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            plot_name_suffix="precision-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # MRR
        _try_plot(
            "combined mrr barplots",
            plot_barplots_all_users_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="mean_reciprocal_rank",
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=barplot_figsize,
            fixed_ylim=(0.40, 1.00),
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            plot_name_suffix="mrr",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Recall@10
        _try_plot(
            "combined recall-at-10 barplots",
            plot_barplots_all_users_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="recall_at_10",
            model_names=[
                popularity_key,
                cf_key,
                tabular_key,
                llm_key,
                "Text + Interactions + Categorical",
            ],
            ci=95,
            savefig=True,
            figsize=barplot_figsize,
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            plot_name_suffix="recall-at-10",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Cold-start vs warm-start variants of the per-metric barplots:
        # each dataset splits into two panels (cold: k < 10 profile
        # interactions; warm: k > 40). Users in between are excluded.
        cold_warm_windows = [
            ("Cold (k<10)", 1, 9),
            ("Warm (k>40)", 41, np.inf),
        ]
        # Fixed ylims: warm-start Popularity means drop far below the
        # all-users defaults (e.g. ~0.13 NDCG@10, ~0.43 AUC), so the
        # floors are lower than the unsplit per-metric barplots'.
        # Renders narrower than the 17in page width (~2/3) so fonts stay
        # legible when scaled to \linewidth in the paper appendix.
        for _metric, _suffix, _fixed_ylim in [
            ("ndcg_at_10", "ndcg-at-10", (0.08, 0.85)),
            ("mean_reciprocal_rank", "mrr", (0.20, 1.00)),
            ("roc_auc", "roc-auc", (0.35, 0.97)),
            ("recall_at_10", "recall-at-10", (0.08, 0.82)),
        ]:
            _try_plot(
                f"combined cold-warm barplots ({_suffix})",
                plot_barplots_all_users_multiple_datasets,
                datasets=datasets,
                dataset_labels=dataset_labels,
                metric_name=_metric,
                model_names=[
                    popularity_key,
                    cf_key,
                    tabular_key,
                    llm_key,
                    "Text + Interactions + Categorical",
                ],
                ci=95,
                savefig=True,
                figsize=(12.0, 2.4),
                fixed_ylim=_fixed_ylim,
                sharey=True,
                include_ensembles=True,
                dataset_group_sizes=group_sizes,
                profile_windows=cold_warm_windows,
                plot_name_suffix=f"{_suffix}-cold-warm",
                images_dir=multi_images_dir,
                variant=variant,
            )

        # All ensembles for the additional metrics (precision/recall/mrr),
        # at page width. NDCG@10 is the paper figure, rendered below.
        # Ensembles exclude popularity, so ymin can be fairly high.
        for _metric, _suffix, _ylim_per_group in [
            ("precision_at_10", "precision-at-10", [(0.42, 0.75), (0.42, 0.58)]),
            ("recall_at_10", "recall-at-10", [(0.42, 0.75), (0.42, 0.58)]),
            ("mean_reciprocal_rank", "mrr", [(0.78, 0.96), (0.70, 0.91)]),
        ]:
            _try_plot(
                f"combined all-ensembles barplots ({_suffix})",
                plot_barplots_all_users_multiple_datasets,
                datasets=datasets,
                dataset_labels=dataset_labels,
                metric_name=_metric,
                model_names=model_names_with_all_ensembles,
                ci=95,
                savefig=True,
                figsize=barplot_ensembles_figsize,
                fixed_ylim_per_group=_ylim_per_group,
                sharey=True,
                include_ensembles=True,
                dataset_group_sizes=group_sizes,
                legend_ncol=3,
                plot_name_suffix=f"all-ensembles-{_suffix}",
                images_dir=multi_images_dir,
                variant=variant,
            )

        # Both Figure 5 layouts use the same data, axes and labels.
        _ndcg_ensembles_kwargs = dict(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name="ndcg_at_10",
            model_names=model_names_with_all_ensembles,
            ci=95,
            savefig=True,
            # Equal 0.30 spans so a given NDCG gap looks the same in both
            # families; each family's bars sit mid-range.
            fixed_ylim_per_group=[(0.50, 0.80), (0.40, 0.70)],
            sharey=True,
            include_ensembles=True,
            dataset_group_sizes=group_sizes,
            legend_label_replacements={
                "Categorical": "Categ.", "Interactions": "Inter.",
            },
            images_dir=multi_images_dir,
            variant=variant,
        )
        # Stack Amazon above Goodreads to fit one column.
        _try_plot(
            "combined all-ensembles barplots (ndcg-at-10, stacked)",
            plot_barplots_all_users_multiple_datasets,
            figsize=(6.0, 4.6),
            stacked_groups=True,
            legend_ncol=3,
            plot_name_suffix="all-ensembles-ndcg-at-10-stacked",
            **_ndcg_ensembles_kwargs,
        )
        # The wide layout keeps all six panels in one row at a similar height.
        _try_plot(
            "combined all-ensembles barplots (ndcg-at-10, 1x6 row)",
            plot_barplots_all_users_multiple_datasets,
            figsize=(12.15, 2.52),
            legend_ncol=5,
            plot_name_suffix="all-ensembles-ndcg-at-10",
            **_ndcg_ensembles_kwargs,
        )

        # ### MOVING AVERAGE PLOTS (6 panels) ###
        # Text vs Interactions (+ Popularity)
        _try_plot(
            "combined text-vs-interactions moving avg",
            plot_metric_moving_average_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            model_names=[popularity_key, cf_key, llm_key],
            shade_between_models=(llm_key, cf_key),
            shade_color="#f8d7da",
            plot_scatter=False,
            sharey=True,
            legend_loc="lower right",
            include_user_counts=False,
            plot_name_suffix="text-vs-interactions",
            savefig=True,
            figsize=moving_avg_figsize,
            images_dir=multi_images_dir,
            variant=variant,
        )

        # Text vs Categorical (+ Popularity)
        _try_plot(
            "combined text-vs-tabular moving avg",
            plot_metric_moving_average_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            model_names=[popularity_key, llm_key, tabular_key],
            shade_between_models=(llm_key, tabular_key),
            shade_color="#f8d7da",
            plot_scatter=False,
            sharey=True,
            include_user_counts=False,
            plot_name_suffix="text-vs-tabular",
            savefig=True,
            figsize=moving_avg_narrow_figsize,
            legend_loc="lower right",
            images_dir=multi_images_dir,
            variant=variant,
        )

        # All models long horizon
        _try_plot(
            "combined all-models long-horizon moving avg",
            plot_metric_moving_average_multiple_datasets,
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=100,
            window_size=30,
            model_names=[popularity_key, cf_key, tabular_key, llm_key, "Text + Interactions + Categorical"],
            include_ensembles=True,
            plot_scatter=False,
            sharey=True,
            legend_outside=True,
            legend_outside_ncol=5,
            include_user_counts=False,
            plot_name_suffix="all-models_long-horizon",
            savefig=True,
            figsize=moving_avg_figsize,
            images_dir=multi_images_dir,
            variant=variant,
        )


if __name__ == "__main__":
    import argparse as _argparse

    _parser = _argparse.ArgumentParser(description="Generate main paper plots.")
    _parser.add_argument(
        "--goodreads",
        action="store_true",
        help="Generate the Goodreads plot suite (Fantasy / History / Mystery).",
    )
    _parser.add_argument(
        "--amazon",
        action="store_true",
        help="Generate the Amazon plot suite (Toys & Games / Movies & TV / Digital Music).",
    )
    _parser.add_argument(
        "--main-only", action="store_true",
        help="With --combined, render just the two test layouts of Fig. 5. Fail on plot errors.",
    )
    _parser.add_argument(
        "--paper-only", action="store_true",
        help="With --combined, render just the test plots included in the paper. Fail on plot errors.",
    )
    _parser.add_argument(
        "--combined",
        action="store_true",
        help="Generate the combined GR+AZ all-users barplot (6 panels, one per dataset).",
    )
    _parser.add_argument(
        "--omit-unsupervised-tabular",
        action="store_true",
        help="Omit the Unsupervised Tabular model from all rendered plots.",
    )
    _parser.add_argument(
        "--variants",
        nargs="+",
        default=["all-selected-models"],
        help=(
            "Selection-variant subdirectory base name(s) to render (one "
            "plot suite per variant). The `--selection-metric` value is "
            "auto-appended as `_sel-<slug>` (e.g. default "
            "'all-selected-models' + 'user_wise_auc' -> "
            "'all-selected-models_sel-auc'). Pass already-stamped names "
            "(e.g. 'all-selected-models-cf-train-interactions-1M_sel-mrr') "
            "and the suffix is added idempotently."
        ),
    )
    _parser.add_argument(
        "--discretize-scores",
        action="store_true",
        help=(
            "Round per-model 'score' columns to 11 bins (0.0, 0.1, ..., 1.0) "
            "at load time (num_thresholds=10). "
            "Off by default."
        ),
    )
    _parser.add_argument(
        "--images-base-dir", "--imgs-root",
        default=None,
        help=(
            "Override the imgs/ base directory. Pass e.g. "
            "'imgs/discretized_scores' to stash the render elsewhere "
            "without touching the canonical imgs/ tree."
        ),
    )
    _parser.add_argument(
        "--metric",
        default="roc_auc",
        choices=["roc_auc", "ndcg_at_10", "mean_reciprocal_rank", "recall_at_10"],
        help=(
            "Average per-user metric to render the main paper plots for "
            "(default: roc_auc). The chosen metric appears in every "
            "output filename, so `--metric ndcg_at_10`, `--metric "
            "mean_reciprocal_rank`, and `--metric recall_at_10` produce "
            "parallel sets of plots alongside the AUC ones."
        ),
    )
    _parser.add_argument(
        "--selection-metric",
        default="user_wise_auc",
        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
        help=(
            "Model-selection metric used to pick the val-best variant per "
            "(class_name, variant_id) when the source results directory "
            "contains multiple candidates. For the paper use user_wise_ndcg_at_10. "
            "Standalone helpers that load the default directory directly use "
            "AUC selection and report a warning on a metric mismatch."
        ),
    )
    _parser.add_argument(
        "--results-root",
        default=None,
        help=(
            "Override the results/ base directory that dataset keys resolve "
            "under (default: the repo's results/)."
        ),
    )
    _parser.add_argument(
        "--model-suffix",
        default="gpt-5",
        help=(
            "Dataset-dir suffix: dataset keys resolve to "
            "<dataset>_<suffix>/ (default: gpt-5). E.g. gpt-6 for the trees "
            "of another LLM. Only the '_gpt-5' datasets are renamed."
        ),
    )
    _parser.add_argument(
        "--llm-model-names",
        nargs="+",
        default=None,
        help=(
            "Extra LLM model_name(s) whose 'Text (<model>)' label is "
            "rendered as plain 'Text' (gpt-5 always is). E.g. "
            "bifrost/gpt-6.1-sol bifrost/gpt-6-luna"
        ),
    )
    _args = _parser.parse_args()
    if (_args.paper_only or _args.main_only) and (not _args.combined or _args.amazon or _args.goodreads):
        _parser.error("Use --paper-only or --main-only with --combined alone.")
    plotting.configure_results_layout(
        results_root=_args.results_root, model_suffix=_args.model_suffix)
    register_text_llm_names(_args.llm_model_names)
    DISCRETIZE_SCORES = _args.discretize_scores
    SELECTION_METRIC_OVERRIDE = _args.selection_metric
    # Stamp the selection metric onto each variant name so the variant dir
    # matches the on-disk symlink dir written by summarize_best_results.py.
    # Idempotent — already-stamped variants pass through unchanged.
    _args.variants = _auto_suffix_variants(_args.variants, _args.selection_metric)
    if _args.images_base_dir is not None:
        IMAGES_BASE_DIR_OVERRIDE = Path(_args.images_base_dir).resolve()

    # If no flag is set, run all suites (preserves prior default behavior).
    _any_flag = _args.goodreads or _args.amazon or _args.combined
    _run_goodreads = _args.goodreads or not _any_flag
    _run_amazon = _args.amazon or not _any_flag
    _run_combined = _args.combined or not _any_flag

    for _variant in _args.variants:
        print(f"\n########## Variant: {_variant}  metric={_args.metric} ##########")
        if _run_goodreads:
            run_goodreads_plots(
                omit_unsupervised_tabular=_args.omit_unsupervised_tabular,
                variant=_variant,
                metric_name=_args.metric,
            )
        if _run_amazon:
            run_amazon_plots(
                omit_unsupervised_tabular=_args.omit_unsupervised_tabular,
                variant=_variant,
                metric_name=_args.metric,
            )
        if _run_combined:
            run_combined_plots(
                paper_only=_args.paper_only,
                main_only=_args.main_only,
                omit_unsupervised_tabular=_args.omit_unsupervised_tabular,
                variant=_variant,
                metric_name=_args.metric,
            )
