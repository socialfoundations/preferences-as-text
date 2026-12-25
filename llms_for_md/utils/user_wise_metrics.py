"""User-wise metric loaders for plot scripts.

The per-user metrics are ROC AUC, NDCG@10, MRR, Recall@10 and Precision@10, computed by `textprefbench.metrics` in
the tie mode of the paper's per-user files (`numpy-2.3.5-negated`: ranks from `paper_argsort(-scores)`, which
depends on the row order of the predictions CSV).

For ``user_wise_auc`` the value is already stored in ``eval_stats.json::eval_metrics`` (see
``llms_for_md/pipeline/eval_artifacts.py``). The other ranking metrics are computed on demand from the predictions
CSV next to the eval-stats JSON; the mean is cached in a sidecar ``<prefix>_user_wise_extras.json`` next to the eval
stats.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from textprefbench import fileio
from textprefbench import metrics as tb_metrics
from textprefbench.metrics import TieMode

SUPPORTED_METRICS: tuple[str, ...] = (
    "user_wise_auc",
    "user_wise_ndcg_at_10",
    "user_wise_mrr",
    "user_wise_recall_at_10",
    "user_wise_precision_at_10",
)

# Short axis and title label per metric.
METRIC_DISPLAY_LABEL: dict[str, str] = {
    "user_wise_auc": "ROC AUC",
    "user_wise_ndcg_at_10": "NDCG@10",
    "user_wise_mrr": "MRR",
    "user_wise_recall_at_10": "Recall@10",
    "user_wise_precision_at_10": "Precision@10",
}

# File-name slug per metric, part of every figure's file name.
METRIC_FILENAME_SLUG: dict[str, str] = {
    "user_wise_auc": "auc",
    "user_wise_ndcg_at_10": "ndcg-at-10",
    "user_wise_mrr": "mrr",
    "user_wise_recall_at_10": "recall-at-10",
    "user_wise_precision_at_10": "precision-at-10",
}

# The textprefbench.metrics name of each metric.
PACKAGE_NAME: dict[str, str] = {
    "user_wise_auc": "auc",
    "user_wise_ndcg_at_10": "ndcg@10",
    "user_wise_mrr": "mrr",
    "user_wise_recall_at_10": "recall@10",
    "user_wise_precision_at_10": "precision@10",
}

# SUMMARY.md column suffix per metric; must match METRIC_COLUMNS of scripts/results/summarize_best_results.py.
SUMMARY_METRIC_COLUMN_LABEL: dict[str, str] = {
    "user_wise_auc": "AUC",
    "user_wise_precision_at_10": "P@10",
    "user_wise_recall_at_10": "R@10",
    "user_wise_mrr": "MRR",
    "user_wise_ndcg_at_10": "NDCG@10",
    "ndcg_at_10": "NDCG@10 (CSV)",
    "stratified_auc": "Strat. AUC (k<80)",
}

# Base name of the symlink directories of summarize_best_results.py (variants extend it; see selected_models_dirname).
DEFAULT_SELECTED_MODELS_BASE = "all-selected-models"


def metric_display_label(metric: str) -> str:
    """Short label used on plot axes / titles (e.g. 'ROC AUC')."""
    return METRIC_DISPLAY_LABEL.get(metric, metric.replace("_", " ").title())


def metric_filename_slug(metric: str) -> str:
    """Filename-safe slug for *metric* (e.g. 'ndcg-at-10')."""
    return METRIC_FILENAME_SLUG.get(metric, metric.replace("_", "-"))


def summary_column_label(metric: str) -> str | None:
    """Return the SUMMARY.md column-label suffix for *metric*.

    e.g. ``user_wise_mrr`` → ``"MRR"`` (used by callers to build header
    names like ``"Val MRR"`` / ``"Test MRR"``). Returns ``None`` for
    metrics not present in any SUMMARY.md.
    """
    return SUMMARY_METRIC_COLUMN_LABEL.get(metric)


def _locate_summary_table_column(lines: list[str], column_name: str
                                 ) -> tuple[int, int] | None:
    """Find the header row of the main SUMMARY.md metrics table and the
    index of *column_name* in it. Returns ``(header_idx, col_idx)`` or
    ``None`` if either is missing."""
    header_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("| Model")),
        None,
    )
    if header_idx is None:
        return None
    header_cells = [c.strip() for c in lines[header_idx].strip("|").split("|")]
    try:
        return header_idx, header_cells.index(column_name)
    except ValueError:
        return None


def _find_summary_row_cell(lines: list[str], header_idx: int, col_idx: int,
                           model_label_prefix: str) -> str | None:
    """Walk the main metrics table after *header_idx* and return the
    *col_idx*-th cell of the first row whose Model cell starts with
    *model_label_prefix*. Stops at the first non-``|`` line (footnote or
    ``## Run Directories``)."""
    for line in lines[header_idx + 2:]:
        if not line.startswith("|"):
            break
        if "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells:
            continue
        model = cells[0].rstrip(" *")
        if not model.startswith(model_label_prefix):
            continue
        return cells[col_idx] if col_idx < len(cells) else None
    return None


def parse_summary_metric_value(summary_path: Path,
                               model_label_prefix: str,
                               split: str,
                               metric: str) -> float | None:
    """Read the value of *metric* for *split* from the first row whose
    Model cell starts with *model_label_prefix* in a SUMMARY.md emitted by
    ``scripts/results/summarize_best_results.py``.

    Header lookup is by **name**, not position — the SUMMARY layout depends
    on ``METRIC_COLUMNS`` and ``--show-config``, both of which can change.

    Returns ``None`` on any miss: file not found, header missing, model
    row missing, cell empty/dash, or value unparseable.
    """
    if split not in ("validation", "test"):
        raise ValueError(
            f"split must be 'validation' or 'test', got {split!r}")
    label = summary_column_label(metric)
    if label is None:
        return None
    column_name = f"{'Val' if split == 'validation' else 'Test'} {label}"

    summary_path = Path(summary_path)
    if not summary_path.is_file():
        return None
    try:
        lines = summary_path.read_text().splitlines()
    except OSError:
        return None

    located = _locate_summary_table_column(lines, column_name)
    if located is None:
        return None
    header_idx, col_idx = located
    cell = _find_summary_row_cell(
        lines, header_idx, col_idx, model_label_prefix)
    if cell is None or cell in ("", "-"):
        return None
    try:
        return float(cell)
    except ValueError:
        return None


_SEL_SUFFIX_RE = re.compile(r"_sel-([A-Za-z0-9._-]+)$")


def selected_models_dirname(base: str = DEFAULT_SELECTED_MODELS_BASE,
                            selection_metric: str = "user_wise_auc") -> str:
    """Return the per-metric symlinks-dir name, e.g.
    ``all-selected-models_sel-auc`` or
    ``all-selected-models-cf-alpha1_sel-mrr``.

    Idempotent for matching slug: if *base* already ends with
    ``_sel-<slug>`` matching *selection_metric*, returns *base* unchanged
    so pre-stamped CLI flags survive a second pass.

    Raises ``ValueError`` when *base* is stamped with a *different*
    metric's slug, to surface a likely user error (e.g. passing
    ``--variants ..._sel-mrr --selection-metric user_wise_auc`` would
    silently produce ``..._sel-mrr_sel-auc`` and look up a non-existent
    directory).
    """
    if not base:
        base = DEFAULT_SELECTED_MODELS_BASE
    target_slug = metric_filename_slug(selection_metric)
    suffix = f"_sel-{target_slug}"
    match = _SEL_SUFFIX_RE.search(base)
    if match is None:
        return f"{base}{suffix}"
    existing_slug = match.group(1)
    if existing_slug == target_slug:
        return base
    matching_metric = next(
        (m for m in SUPPORTED_METRICS
         if metric_filename_slug(m) == existing_slug),
        None,
    )
    hint = (f"pass --selection-metric {matching_metric}"
            if matching_metric is not None
            else f"strip the trailing _sel-{existing_slug}")
    raise ValueError(
        f"variant {base!r} is stamped with _sel-{existing_slug} "
        f"but selection_metric is {selection_metric!r} "
        f"(slug={target_slug!r}); {hint} or drop the suffix.")


# ── Per-user computation ────────────────────────────────────────────────────

def _degenerate(name: str, labels: np.ndarray, ties: str) -> float:
    """The paper's value of metric `name` for a user whose labels are all 0 or all 1 (the package refuses such
    users): AUC is undefined; without a positive, recall is undefined and the rest 0; without a negative, the
    ranking is perfect."""
    kind, _, k = name.partition("@")
    if kind == "auc" or (kind == "recall" and not labels.any()):
        return float("nan")
    if not labels.any():
        return 0.0
    taken = min(int(k), labels.size) if k else labels.size
    if kind == "precision":
        return taken / int(k) if ties == "numpy-2.3.5-negated" else 1.0
    return taken / labels.size if kind == "recall" else 1.0


def paper_user_metrics(labels: np.ndarray, scores: np.ndarray, metrics: Sequence[str], *,
                       ties: TieMode = "numpy-2.3.5-negated") -> dict[str, float]:
    """`textprefbench.metrics.user_metrics` of one user in a paper tie mode (row order matters), with the paper's
    values for a user without a positive or without a negative (`_degenerate`) and NaN for no candidates."""
    labels = np.asarray(labels, dtype=float)
    if labels.size == 0:
        return dict.fromkeys(metrics, float("nan"))
    if np.isin(labels, (0.0, 1.0)).all() and labels.min() == labels.max():
        return {name: _degenerate(name, labels, ties) for name in metrics}
    return tb_metrics.user_metrics(labels, scores, metrics=metrics, ties=ties)


def user_metric(name: str, labels: np.ndarray, scores: np.ndarray) -> float:
    """Metric `name` of `textprefbench.metrics` ("auc", "ndcg@10", "mrr", ...) of one user, as `paper_user_metrics`
    gives it: ties in the order of the paper's eval_stats ("numpy-2.3.5-negated"; the figures'
    `llms_for_md.figures.metrics.ranking_metric` uses "numpy-2.3.5"), NaN for an AUC with one class."""
    return paper_user_metrics(labels, np.asarray(scores, dtype=float), (name,))[name]


def compute_per_user_metric_from_df(df: pd.DataFrame, metric: str
                                    ) -> pd.Series:
    """Return a ``user_id``-indexed :class:`pd.Series` of the per-user
    metric. The aggregate ("user_wise_*") value is the mean of this series.

    Expects the predictions DataFrame to carry ``user_id``, ``label`` and
    ``score`` columns (the canonical schema written by
    ``llms_for_md/pipeline/eval_artifacts.py``).
    """
    if metric not in PACKAGE_NAME:
        raise ValueError(f"unsupported metric: {metric!r}")
    name = PACKAGE_NAME[metric]

    score_col = "score" if "score" in df.columns else "class1_score"
    if score_col not in df.columns or "label" not in df.columns:
        raise ValueError("predictions DataFrame missing 'score'/'label'")

    def _apply(g: pd.DataFrame) -> float:
        return user_metric(name, g["label"].to_numpy().astype(float), g[score_col].to_numpy().astype(float))

    return df.groupby("user_id", sort=False)[["label", score_col]].apply(_apply)


def compute_per_user_metric_from_csv(csv_path: Path, metric: str
                                     ) -> pd.Series:
    """Read a predictions CSV and return per-user metric values.

    Top-level so it's picklable for ``multiprocessing.Pool``.
    """
    df = pd.read_csv(csv_path, index_col=False,
                     usecols=["user_id", "score", "label"])
    return compute_per_user_metric_from_df(df, metric)


def candidate_digests(csv_path: Path) -> pd.Series:
    """``user_id`` -> digest of the user's candidates (item_id and label rows, in file order) in a predictions CSV.
    Equal digests: both files score the same candidates of that user in the same order, the order in which the
    paper's metrics break ties (`user_metric`)."""
    df = pd.read_csv(csv_path, index_col=False, usecols=["user_id", "item_id", "label"],
                     dtype={"user_id": str, "item_id": str})
    rows = (df["item_id"] + "\t" + df["label"].astype(int).astype(str)).groupby(df["user_id"], sort=False)
    return rows.agg(lambda g: hashlib.sha256("\n".join(g).encode()).hexdigest())


def check_same_candidates(*csvs: Path, digests=candidate_digests) -> None:
    """Raise ValueError when a user of two or more predictions CSVs has other candidates, or the same in another
    order, in one of them: per-user comparisons of the files would then compare different items (e.g. runs on
    datasets built from different profile sets) or break ties differently. Users of one file only are fine. Each
    file is compared, for each of its users, with the first file that has the user, so that the result does not
    depend on the order of the files."""
    first: dict[str, tuple[str, Path]] = {}  # user: (digest, the first CSV with the user)
    common, differ = set(), {}
    for csv in csvs:
        for user, digest in digests(csv).items():
            if user not in first:
                first[user] = digest, csv
                continue
            common.add(user)
            if digest != first[user][0]:
                differ.setdefault(user, (first[user][1], csv))
    if differ:
        a_csv, b_csv = next(iter(differ.values()))
        raise ValueError(f"{len(differ)} of {len(common)} common users have other candidates (or another row order) "
                         f"in {a_csv} than in {b_csv}: compare runs on the same dataset (run CF and popularity on "
                         "each dataset)")


# ── Sidecar cache ───────────────────────────────────────────────────────────

def sidecar_path_for(eval_stats_path: Path) -> Path:
    """Return ``<prefix>_user_wise_extras.json`` next to *eval_stats_path*."""
    name = eval_stats_path.name
    if name.endswith("_eval_stats.json"):
        stem = name[: -len("_eval_stats.json")]
        return eval_stats_path.with_name(f"{stem}_user_wise_extras.json")
    return eval_stats_path.with_name(eval_stats_path.stem + "_user_wise_extras.json")


def _load_sidecar(path: Path) -> dict:
    try:
        with open(path) as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _atomic_write_json(path: Path, payload: dict) -> None:
    def write(temporary: Path) -> None:
        with open(temporary, "w") as fh:  # json.dump: compute_cf_llm_intersection_points.py replaces `json`
            json.dump(payload, fh)

    try:
        fileio.write_atomic(path, write)
    except OSError:
        pass  # best-effort cache


class SeveralRuns(ValueError):
    """A selected run folder holds the results of several runs."""


def run_eval_stats(run_dir: Path) -> Path | None:
    """The eval stats of the run in a selected run folder (None if it has none). A selection
    (`summarize_best_results.py`) links run folders, not files: a folder with several runs' eval stats (one
    --results-dir reused for several configurations) is a SeveralRuns error, since nothing says which run it
    selected."""
    files = sorted(Path(run_dir).glob("*eval_stats.json"))
    if len(files) > 1:
        raise SeveralRuns(f"{run_dir} holds the results of {len(files)} runs ({files[0].name}, {files[1].name}, ...) "
                          "and a selection links folders: give each configuration its own --results-dir")
    return files[0] if files else None


def selected_eval_stats(folder: Path) -> list[Path] | None:
    """The eval stats of the runs a selection folder (of `summarize_best_results.py`: SUMMARY.md and a link per
    selected run folder) selects: of each folder in it but the _STALE-DB- ones, the run it holds directly
    (`run_eval_stats`), never one in a folder below it. None for a folder that is no selection."""
    folder = Path(folder)
    if not (folder / "SUMMARY.md").is_file():
        return None
    runs = (run_eval_stats(entry) for entry in sorted(folder.iterdir())
            if entry.is_dir() and "_STALE-DB-" not in entry.name)
    return [stats for stats in runs if stats is not None]


def find_predictions_csv(eval_stats_path: Path) -> Path | None:
    """Locate the predictions CSV that matches *eval_stats_path*.

    Convention: ``<prefix>_eval_stats.json`` ↔ ``<prefix>_predictions.csv``.
    Allow a single unnamed alternative only when the directory is unambiguous.
    """
    name = eval_stats_path.name
    if name.endswith("_eval_stats.json"):
        cand = eval_stats_path.with_name(
            name[: -len("_eval_stats.json")] + "_predictions.csv")
        if cand.exists():
            return cand
    matches = list(eval_stats_path.parent.glob("*_predictions.csv"))
    if len(matches) == 1 and len(list(eval_stats_path.parent.glob("*eval_stats.json"))) <= 1:
        return matches[0]
    return None


def run_predictions_csv(run_dir: Path) -> Path | None:
    """The predictions of the run in a selected run folder (`run_eval_stats`: SeveralRuns for a folder with several
    runs), or its only predictions CSV if it has no eval stats."""
    if (stats := run_eval_stats(run_dir)) is not None:
        return find_predictions_csv(stats)
    matches = list(Path(run_dir).glob("*_predictions.csv"))
    return matches[0] if len(matches) == 1 else None


RANKING_VERSION = 1
STORED_RANKING_VERSION = 1  # the tie order of the ranking means in eval_metrics: the paper's, as its runs wrote them
_RANKING_METRICS = {"user_wise_ndcg_at_10", "user_wise_mrr", "user_wise_recall_at_10", "user_wise_precision_at_10"}


def load_aggregate_metric(eval_stats_path: Path,
                          eval_stats: Mapping,
                          metric: str,
                          *, write_cache: bool = True) -> float | None:
    """Return the *aggregate* (mean over users) value of *metric* for one
    eval-stats record.

    ``user_wise_auc`` comes from ``eval_metrics``. The other ranking metrics (_RANKING_METRICS): eval_metrics, else
    the sidecar, else computed from the predictions CSV (and cached). ``None`` when the inputs are missing.
    """
    em = eval_stats.get("eval_metrics") or {}
    if metric == "user_wise_auc":
        v = em.get("user_wise_auc")
        return float(v) if v is not None else None

    # stored means use the paper tie order (STORED_RANKING_VERSION); under another RANKING_VERSION
    # (reproduce_paper.py --ties average) they are recomputed when the predictions exist
    cached_in_em = em.get(metric)
    if cached_in_em is not None and not (
            metric in _RANKING_METRICS and RANKING_VERSION != STORED_RANKING_VERSION
            and find_predictions_csv(eval_stats_path) is not None):
        return float(cached_in_em)

    if metric not in _RANKING_METRICS:
        return None

    sidecar = sidecar_path_for(eval_stats_path)
    cached = _load_sidecar(sidecar)
    entry = cached.get(metric)
    has_mean = isinstance(entry, dict) and "mean" in entry
    if has_mean and entry.get("ranking_version") == RANKING_VERSION:
        return float(entry["mean"])

    csv = find_predictions_csv(eval_stats_path)
    if csv is None:
        # The paper archive intentionally stores only means for most sweep runs.
        return float(entry["mean"]) if has_mean else None
    try:
        series = compute_per_user_metric_from_csv(csv, metric)
    except (ValueError, OSError):
        return None
    mean = float(series.mean()) if len(series) else None
    if mean is None or not np.isfinite(mean):
        return None
    if write_cache and not has_mean:
        cached[metric] = {"mean": mean, "ranking_version": RANKING_VERSION}
        _atomic_write_json(sidecar, cached)
    return mean
