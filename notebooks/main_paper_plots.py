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


def _load_bundle(dataset: str, variant: str | None) -> plotting.ResultsBundle:
    """Results bundle of a dataset key in the given variant, selected by the CLI's selection metric."""
    return plotting.load_results_bundle(dataset_name=_apply_variant(dataset, variant),
                                        selection_metric=SELECTION_METRIC_OVERRIDE)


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


def _shorten_dataset_name(name: str) -> str:
    for prefix in ("goodreads_", "amazon_"):
        if name.startswith(prefix):
            return name.replace(prefix, "", 1)
    return name


def plot_metric_moving_average_multiple_datasets(
    *,
    datasets: Sequence[str],
    dataset_labels: Sequence[str] | None = None,
    metric_name: str = "roc_auc",
    max_interactions: int = 80,
    window_size: int = 20,
    model_names: Iterable[str] | None = None,
    savefig: bool = True,
    shade_between_models: tuple[str, str] | None = None,
    plot_name_suffix: str | None = None,
    figsize: tuple[float, float] | None = None,
    images_dir: Path | None = None,
    variant: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Rolling-average metric by profile length, one panel per dataset on a shared y-axis whose limits are the union
    of the datasets' `plotting.DATASET_METRIC_YLIM` ranges (widened to fit the data)."""
    if not datasets:
        raise ValueError("datasets must contain at least one dataset key.")

    if dataset_labels is None:
        dataset_labels = list(datasets)
    if len(dataset_labels) != len(datasets):
        raise ValueError("dataset_labels must match the length of datasets.")

    plotting.apply_plot_theme()

    bundles = [_load_bundle(dataset, variant) for dataset in datasets]
    n_datasets = len(datasets)

    if figsize is None:
        figsize = (4.2 * n_datasets, 3)

    fig = plt.figure(figsize=figsize, dpi=300)
    grid = fig.add_gridspec(1, n_datasets, wspace=0.07)
    axes: list[plt.Axes] = []
    for idx in range(n_datasets):
        if axes:
            axes.append(fig.add_subplot(grid[0, idx], sharey=axes[0]))
        else:
            axes.append(fig.add_subplot(grid[0, idx]))

    available = [
        pair for pair in (
            plotting.get_dataset_metric_ylim(bundle.dataset_name, metric_name, include_ensembles=False)
            for bundle in bundles
        ) if pair is not None
    ]
    shared_ylim = (min(pair[0] for pair in available), max(pair[1] for pair in available)) if available else None

    for idx, (bundle, label) in enumerate(zip(bundles, dataset_labels)):
        plotting.apply_plot_theme()
        plotting.plot_models_performance_by_number_of_interactions_moving_average(
            _select_model_preds(bundle.model_predictions, model_names),
            metric_name=metric_name,
            max_interactions=max_interactions,
            savefig=False,
            fig_ax=(fig, axes[idx]),
            window_size=window_size,
            plot_scatter=False,
            shade_between_models=shade_between_models,
            ylim=shared_ylim,
            title=label,
            pretty_model_names=bundle.pretty_model_names,
            model_color=bundle.model_color,
            model_line_style=bundle.model_line_style,
            model_marker=bundle.model_marker,
            images_dir=bundle.images_dir,
            eval_split=bundle.eval_split,
        )

        if idx > 0:
            axes[idx].set_ylabel("")
            axes[idx].tick_params(axis="y", left=False, labelleft=False)

        legend = axes[idx].get_legend()
        if legend is not None:
            legend.remove()
    plotting.widen_ylim_to_fit_data(axes)

    axes[0].set_ylabel(_metric_ylabel(metric_name, bundles[0].eval_split))
    legend_handles, legend_labels = axes[0].get_legend_handles_labels()
    if legend_handles and legend_labels:
        # The zero-shot LLM row is shown as plain "Text", as in the barplots ("Text (gpt-5)" -> "Text").
        label_overrides = {
            lbl: "Text" for lbl in bundles[0].pretty_model_names.values() if lbl.startswith("Text (")
        }
        axes[0].legend(
            handles=legend_handles,
            labels=[label_overrides.get(lbl, lbl) for lbl in legend_labels],
            loc="lower right",
            framealpha=0.8,
            borderaxespad=0.0,
        )
    fig.tight_layout()

    if savefig:
        output_dir = images_dir or bundles[0].images_dir
        datasets_slug = "_vs_".join(_shorten_dataset_name(name) for name in datasets)
        plot_name = (
            f"moving-average_multi-datasets_{datasets_slug}_"
            f"metric-{metric_name.replace('_', '-')}_"
            f"up-to-{max_interactions}_window-{window_size}"
        )
        if plot_name_suffix:
            plot_name = f"{plot_name}_{plotting.sanitize_name(plot_name_suffix)}"
        plotting.save_fig(fig, plot_name, images_dir=output_dir, eval_split=bundles[0].eval_split)

    return fig, np.array(axes)


def plot_barplots_all_users_multiple_datasets(
    *,
    datasets: Sequence[str],
    dataset_labels: Sequence[str] | None = None,
    metric_name: str = "roc_auc",
    model_names: Iterable[str] | None = None,
    include_ensembles: bool = False,
    ci: int = 95,
    fixed_ylim: tuple[float, float] | None = None,
    sharey: bool = False,
    figsize: tuple[float, float] | None = None,
    savefig: bool = True,
    images_dir: Path | None = None,
    plot_name_suffix: str | None = None,
    dataset_group_sizes: Sequence[int],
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

    if sum(dataset_group_sizes) != len(datasets):
        raise ValueError(
            f"dataset_group_sizes must sum to {len(datasets)}, "
            f"got {sum(dataset_group_sizes)}."
        )
    if profile_windows is not None and stacked_groups:
        raise ValueError("profile_windows is not supported with stacked_groups.")
    if profile_windows is not None and not profile_windows:
        raise ValueError("profile_windows must be non-empty when provided.")

    plotting.apply_plot_theme()

    bundles = [_load_bundle(dataset, variant) for dataset in datasets]
    if include_ensembles:
        bundles = [plotting.augment_bundle_with_ensembles(bundle) for bundle in bundles]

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
    cum = 0
    for size in dataset_group_sizes:
        group_start_indices.add(cum)
        cum += size
    # Same group starts in panel coordinates (panels = datasets x windows).
    panel_group_start_indices = {i * n_windows for i in group_start_indices}

    label_overrides = dict(TEXT_LABEL_OVERRIDES)

    def _model_by_label(bundle: plotting.ResultsBundle) -> dict[str, str]:
        """Display label -> model key of the bundle's plotted models."""
        model_by_pretty = {}
        for m in _select_model_preds(bundle.model_predictions, model_names):
            lbl = bundle.pretty_model_names.get(m, m)
            model_by_pretty[label_overrides.get(lbl, lbl)] = m
        return model_by_pretty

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
        model_by_pretty = _model_by_label(bundle)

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

        palette = {
            lbl: bundle.model_color.get(model_by_pretty.get(lbl), "C0")
            for lbl in order
        }

        bar_kws = {"edgecolor": "0.3", "linewidth": 0.8, "alpha": 0.9}
        err_kws = {"linewidth": 1.5, "color": "0.2"}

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
    model_by_pretty = _model_by_label(bundles[0])
    order_candidates = _resolve_plot_order(
        bundles[0],
        model_names=model_names,
        label_overrides=label_overrides,
    )
    available_labels = set(model_by_pretty.keys())
    legend_order = [lbl for lbl in order_candidates if lbl in available_labels]

    legend_handles = []
    legend_labels = []
    for lbl in legend_order:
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

    # Reposition panels with group spacing (single-row layout only;
    # the stacked layout keeps the subplots-grid positions).
    if not stacked_groups:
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
    bundle = _load_bundle(initial_dataset, variant)
    available_models = list(bundle.model_predictions.keys())
    if not available_models:
        raise RuntimeError(f"No models available in bundle for {initial_dataset}.")

    # Augment bundle with ensembles (2-way and 3-way, excluding Random and Popularity)
    bundle = plotting.augment_bundle_with_ensembles(bundle)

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


def run_combined_plots(
    *, omit_unsupervised_tabular: bool, variant: str | None = None,
    metric_name: str = "roc_auc", main_only: bool = False,
) -> None:
    """Render the paper's combined AZ+GR plots of the test users (6 datasets, 1 panel each): both layouts of Fig. 5
    and, unless `main_only`, the cold/warm barplots and the text-vs-tabular moving average."""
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
    print("\n=== Combined AZ+GR: generating test split plots ===")
    datasets = [d + "_test" for d in base_datasets]

    (
        _bundle, popularity_key, cf_key, llm_key, tabular_key,
        _model_names, model_names_with_all_ensembles,
    ) = _resolve_main_keys(
        datasets[0], omit_unsupervised_tabular=omit_unsupervised_tabular,
        variant=variant,
    )
    multi_images_dir = _multi_dataset_images_dir(
        _bundle, "amazon_and_goodreads_all"
    )
    barplot_kwargs = dict(
        datasets=datasets,
        dataset_labels=dataset_labels,
        ci=95,
        savefig=True,
        sharey=True,
        include_ensembles=True,
        dataset_group_sizes=[3, 3],
        images_dir=multi_images_dir,
        variant=variant,
    )

    if not main_only:
        # Cold-start vs warm-start barplots: each dataset splits into two
        # panels (cold: k < 10 profile interactions; warm: k > 40). Users in
        # between are excluded. Fixed ylims: warm-start Popularity means drop
        # far below the all-users defaults (e.g. ~0.13 NDCG@10, ~0.43 AUC).
        # Renders narrower than the 17in page width (~2/3) so fonts stay
        # legible when scaled to \linewidth in the paper appendix.
        cold_warm_windows = [
            ("Cold (k<10)", 1, 9),
            ("Warm (k>40)", 41, np.inf),
        ]
        for _metric, _suffix, _fixed_ylim in [
            ("ndcg_at_10", "ndcg-at-10", (0.08, 0.85)),
            ("mean_reciprocal_rank", "mrr", (0.20, 1.00)),
            ("roc_auc", "roc-auc", (0.35, 0.97)),
            ("recall_at_10", "recall-at-10", (0.08, 0.82)),
        ]:
            plot_barplots_all_users_multiple_datasets(
                metric_name=_metric,
                model_names=[popularity_key, cf_key, tabular_key, llm_key, "Text + Interactions + Categorical"],
                figsize=(12.0, 2.4),
                fixed_ylim=_fixed_ylim,
                profile_windows=cold_warm_windows,
                plot_name_suffix=f"{_suffix}-cold-warm",
                **barplot_kwargs,
            )

    # Both Figure 5 layouts use the same data, axes and labels.
    _ndcg_ensembles_kwargs = dict(
        metric_name="ndcg_at_10",
        model_names=model_names_with_all_ensembles,
        # Equal 0.30 spans so a given NDCG gap looks the same in both
        # families; each family's bars sit mid-range.
        fixed_ylim_per_group=[(0.50, 0.80), (0.40, 0.70)],
        legend_label_replacements={
            "Categorical": "Categ.", "Interactions": "Inter.",
        },
        **barplot_kwargs,
    )
    # Stack Amazon above Goodreads to fit one column.
    plot_barplots_all_users_multiple_datasets(
        figsize=(6.0, 4.6),
        stacked_groups=True,
        legend_ncol=3,
        plot_name_suffix="all-ensembles-ndcg-at-10-stacked",
        **_ndcg_ensembles_kwargs,
    )
    # The wide layout keeps all six panels in one row at a similar height.
    plot_barplots_all_users_multiple_datasets(
        figsize=(12.15, 2.52),
        legend_ncol=5,
        plot_name_suffix="all-ensembles-ndcg-at-10",
        **_ndcg_ensembles_kwargs,
    )

    if not main_only:
        # Text vs Categorical (+ Popularity) by profile length.
        plot_metric_moving_average_multiple_datasets(
            datasets=datasets,
            dataset_labels=dataset_labels,
            metric_name=metric_name,
            max_interactions=60,
            window_size=20,
            model_names=[popularity_key, llm_key, tabular_key],
            shade_between_models=(llm_key, tabular_key),
            plot_name_suffix="text-vs-tabular",
            savefig=True,
            # Match the width of Figure 1 in plot_cf_scaling_curve.py.
            figsize=(17.0, 2.2),
            images_dir=multi_images_dir,
            variant=variant,
        )


if __name__ == "__main__":
    import argparse as _argparse

    _parser = _argparse.ArgumentParser(
        description="Generate the paper's combined plots (Fig. 5, the cold/warm barplots and the profile-length plot).")
    _mode = _parser.add_mutually_exclusive_group()
    _mode.add_argument(
        "--main-only", action="store_true",
        help="Render just the two test layouts of Fig. 5.",
    )
    _mode.add_argument(
        "--paper-only", action="store_true",
        help="Render the test plots included in the paper (the default).",
    )
    _parser.add_argument(
        "--combined",
        action="store_true",
        help="Generate the combined GR+AZ plots (6 panels, one per dataset; the only suite, also without this flag).",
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
        "--images-base-dir", "--imgs-root",
        default=None,
        help="Override the imgs/ base directory (default: the repo's imgs/).",
    )
    _parser.add_argument(
        "--metric",
        default="roc_auc",
        choices=["roc_auc", "ndcg_at_10", "mean_reciprocal_rank", "recall_at_10"],
        help=(
            "Average per-user metric of the profile-length plot "
            "(default: roc_auc); it appears in the output filename."
        ),
    )
    _parser.add_argument(
        "--selection-metric",
        default="user_wise_auc",
        choices=["user_wise_auc", "user_wise_mrr", "user_wise_ndcg_at_10"],
        help=(
            "Model-selection metric used to pick the val-best variant per "
            "(class_name, variant_id) when the source results directory "
            "contains multiple candidates. For the paper use user_wise_ndcg_at_10."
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
    plotting.configure_results_layout(
        results_root=_args.results_root, imgs_root=_args.images_base_dir, model_suffix=_args.model_suffix)
    register_text_llm_names(_args.llm_model_names)
    SELECTION_METRIC_OVERRIDE = _args.selection_metric
    # Stamp the selection metric onto each variant name so the variant dir
    # matches the on-disk symlink dir written by summarize_best_results.py.
    # Idempotent — already-stamped variants pass through unchanged.
    _args.variants = _auto_suffix_variants(_args.variants, _args.selection_metric)

    for _variant in _args.variants:
        print(f"\n########## Variant: {_variant}  metric={_args.metric} ##########")
        run_combined_plots(
            main_only=_args.main_only,
            omit_unsupervised_tabular=_args.omit_unsupervised_tabular,
            variant=_variant,
            metric_name=_args.metric,
        )
