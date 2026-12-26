"""The paper's metric helpers on top of `textprefbench.metrics`: the pooled metrics (`llms_for_md.metrics`), the
per-user files (`utils.user_wise_metrics`) and the figures (`figures.metrics`), against the formulas of the tag
paper-reproduction (copied below) on tied and untied lists, degenerate users included."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from textprefbench.metrics import argsort_numpy_2_3_5

import multi_llm_metrics
import multi_llm_winrate_figures as winrate_figures
from _fakes import write_selection
from llms_for_md.figures.metrics import expected_calibration_error, get_metric_fn
from llms_for_md.metrics import compute_metrics
from llms_for_md.utils.user_wise_metrics import (
    PACKAGE_NAME,
    check_same_candidates,
    compute_per_user_metric_from_df,
    paper_user_metrics,
)


def old_ndcg(labels, scores, k=10, *, negated=True):
    order = argsort_numpy_2_3_5(-scores)
    ranked = labels[order][:k]
    discounts = np.log2(np.arange(1, ranked.size + 1) + 1)
    dcg = float(np.sum((2 ** ranked - 1) / discounts))
    ideal = np.sort(labels)[::-1][:k]
    idcg = float(np.sum((2 ** ideal - 1) / discounts[:ideal.size]))
    return dcg / idcg if idcg > 0 else 0.0


def old_top(labels, scores, k, negated):
    return labels[argsort_numpy_2_3_5(-scores)][:k] if negated else labels[argsort_numpy_2_3_5(scores)[-k:]]


def old_precision(labels, scores, k=10, *, negated=True):
    top = old_top(labels, scores, k, negated)
    return float(top.sum()) / k if negated else float(top.mean())


def old_recall(labels, scores, k=10, *, negated=True):
    total = float(labels.sum())
    return float("nan") if total == 0 else float(old_top(labels, scores, k, negated).sum()) / total


def old_mrr(labels, scores, *, negated=True):
    ranked = labels[argsort_numpy_2_3_5(-scores)] if negated else labels[argsort_numpy_2_3_5(scores)[::-1]]
    hits = np.where(ranked == 1)[0]
    return 0.0 if hits.size == 0 else 1.0 / float(hits[0] + 1)


def old_auc(labels, scores, *, negated=True):
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, labels.size + 1, dtype=float)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if counts.max() > 1:
        ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


OLD = {"user_wise_auc": old_auc, "user_wise_ndcg_at_10": old_ndcg, "user_wise_mrr": old_mrr,
       "user_wise_recall_at_10": old_recall, "user_wise_precision_at_10": old_precision}
FIGURES = {"roc_auc": old_auc, "ndcg_at_10": old_ndcg, "mean_reciprocal_rank": old_mrr,
           "recall_at_10": old_recall, "precision_at_10": old_precision}


def lists(n_lists=400, seed=0):
    """(labels, scores) of 50-item and shorter lists with many ties, plus users without a positive or a negative."""
    rng = np.random.RandomState(seed)
    out = []
    for k in range(n_lists):
        n = 50 if k % 4 else int(rng.randint(1, 30))
        labels = (rng.rand(n) < 0.2).astype(float)
        if k % 25 == 0:
            labels[:] = k % 50 == 0
        scores = np.round(rng.rand(n) * rng.choice([2, 5, 1000])) / 10
        out.append((labels, scores.astype(np.float32) if k % 3 == 0 else scores))
    return out


def same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


# ── tests ───────────────────────────────────────────────────────────────────

def test_per_user_file_metrics_equal_the_paper_formulas():
    frames = []
    for user, (labels, scores) in enumerate(lists()):
        frames.append(pd.DataFrame({"user_id": f"u{user}", "label": labels, "score": scores}))
        for name, old in OLD.items():
            value = paper_user_metrics(labels, scores, (PACKAGE_NAME[name],))[PACKAGE_NAME[name]]
            assert same(value, old(labels, np.asarray(scores, dtype=float))), (user, name)
    df = pd.concat(frames, ignore_index=True)
    for name, old in OLD.items():
        series = compute_per_user_metric_from_df(df, name)
        assert series.index.tolist() == [f"u{k}" for k in range(len(frames))]
        expected = [old(g.label.to_numpy(), g.score.to_numpy()) for _, g in df.groupby("user_id", sort=False)]
        assert all(same(a, b) for a, b in zip(series.tolist(), expected)), name
    with pytest.raises(ValueError, match="unsupported metric"):
        compute_per_user_metric_from_df(df, "user_wise_f1")


def test_figure_metrics_equal_the_paper_formulas():
    for user, (labels, scores) in enumerate(lists(seed=1)):
        df = pd.DataFrame({"label": labels.astype(int), "score": scores})
        for name, old in FIGURES.items():
            value = get_metric_fn(name)(df)
            if name == "roc_auc":   # the paper's figures took scikit-learn's value
                expected = (float("nan") if labels.min() == labels.max()
                            else roc_auc_score(labels, np.asarray(scores, dtype=float)))
                assert (np.isnan(value) and np.isnan(expected)) or value == pytest.approx(expected, abs=1e-12)
            else:
                assert same(value, old(labels, np.asarray(scores, dtype=float), negated=False)), (user, name)
    df = pd.DataFrame({"label": [1, 0, 1], "score": [0.2, 0.2, 0.9], "class_pred": [0, 0, 1],
                       "_precomputed_ndcg_at_10": 0.25})
    assert get_metric_fn("ndcg_at_10")(df) == 0.25
    assert get_metric_fn("accuracy")(df) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="Invalid metric name"):
        get_metric_fn("auc")


def test_calibration_error():
    df = pd.DataFrame({"label": [1, 0, 1, 1], "score": [0.95, 0.05, 1.0, 0.55]})
    # bins [0.0, 0.1): 0.05 vs 0; [0.5, 0.6): 0.55 vs 1; [0.9, 1.0]: 0.975 vs 1
    assert expected_calibration_error(df) == pytest.approx(0.25 * 0.05 + 0.25 * 0.45 + 0.5 * 0.025)


def test_pooled_metrics_precision_at_k_is_the_ascending_tail():
    """precision_at_10 = mean label of argsort_numpy_2_3_5(p)[-10:], as the paper's compute_metrics; the other metrics
    from the probability pairs."""
    for labels, scores in lists(seed=2):
        y_true = np.stack([1 - labels, labels], axis=1).astype(np.int64)
        y_pred = np.stack([1 - scores, scores], axis=1)
        res = compute_metrics(y_true, y_pred, precision_at_k=10)
        assert res["precision_at_10"] == np.mean(labels[argsort_numpy_2_3_5(np.asarray(scores))[-10:]])
        assert list(res) == ["accuracy", "auc", "avg_confidence", "cross_entropy", "precision_at_10"]
    res = compute_metrics(np.array([[0, 1], [1, 0]]), np.array([[0.4, 0.6], [0.4, 0.6]]))
    assert res == pytest.approx({"accuracy": 0.5, "auc": 0.5, "avg_confidence": 0.5,
                                 "cross_entropy": -(np.log(0.6) + np.log(0.4)) / 2})
    assert np.isnan(compute_metrics(np.array([[0, 1]]), np.array([[0.5, 0.5]]))["auc"])
    y_true = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.float32)   # one class: NaN AUC, precision_at_2 still
    y_pred = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9]], dtype=np.float32)
    res = compute_metrics(y_true, y_pred, precision_at_k=2)
    assert np.isnan(res["auc"]) and res["accuracy"] == pytest.approx(2 / 3)
    assert res["precision_at_2"] == np.mean(y_true[np.argsort(y_pred[:, -1])[-2:], -1])
    certain = np.eye(2, dtype=np.float32)   # probabilities 0 and 1 are clipped to 1e-15 for the cross-entropy
    res = compute_metrics(certain, certain)
    clipped = np.clip(certain, 1e-15, 1 - 1e-15)
    assert res["cross_entropy"] == pytest.approx(-np.mean(np.sum(certain * np.log(clipped), axis=1)))
    assert res["avg_confidence"] == pytest.approx(1.0)


def test_degenerate_users():
    no_positive, no_negative = np.zeros(12), np.ones(12)
    scores = np.linspace(0, 1, 12)
    names = ("auc", "ndcg@10", "mrr", "precision@10", "recall@10")
    empty = paper_user_metrics(no_positive, scores, names)
    assert np.isnan(empty["auc"]) and np.isnan(empty["recall@10"])
    assert (empty["ndcg@10"], empty["mrr"], empty["precision@10"]) == (0.0, 0.0, 0.0)
    full = paper_user_metrics(no_negative, scores, names)
    assert np.isnan(full["auc"]) and (full["ndcg@10"], full["mrr"], full["precision@10"]) == (1.0, 1.0, 1.0)
    assert full["recall@10"] == 10 / 12
    short = paper_user_metrics(np.ones(4), np.arange(4.0), ("precision@10",))
    assert short["precision@10"] == 0.4   # negated mode divides by k
    assert paper_user_metrics(np.ones(4), np.arange(4.0), ("precision@10",), ties="numpy-2.3.5") == {
        "precision@10": 1.0}
    assert all(np.isnan(v) for v in paper_user_metrics(np.zeros(0), np.zeros(0), names).values())


def _predictions(path, rows, seed, score=None):
    """A predictions CSV of `rows` [(user, item, label)], users in shuffled order and each user's rows in the given
    order, with random scores (or `score` for all)."""
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "label"])
    users = np.random.default_rng(seed).permutation(frame["user_id"].unique())
    frame = frame.set_index("user_id").loc[users].reset_index()
    frame["score"] = np.random.default_rng(seed).random(len(frame)) if score is None else score
    frame.to_csv(path, index=False)
    return path


def test_per_user_comparisons_refuse_other_candidates(tmp_path):
    """Runs on datasets with other candidate draws (e.g. one profile missing), or with a user's candidates in another
    row order (which breaks ties in the paper's metrics differently), are not compared per user; users of one file
    only are fine."""
    pytest.importorskip("seaborn")
    import multi_llm_winrate_inputs as inputs
    from notebooks import plot_cf_scaling_curve as plot

    rows = [(u, f"i{u}{k}", int(k < 2)) for u in ("a", "b", "c") for k in range(6)]
    cf = _predictions(tmp_path / "cf.csv", rows, 0)
    same = _predictions(tmp_path / "same.csv", rows[6:], 1)
    other = _predictions(tmp_path / "other.csv", rows[:5] + [("a", "i-new", 0)] + rows[6:], 2)
    check_same_candidates(cf, same)
    assert inputs.per_user_winrate(cf, same, "user_wise_auc")[1] == 2
    assert 0 <= plot._winrate_pairwise(cf, same, "user_wise_auc") <= 1
    with pytest.raises(ValueError, match="1 of 3 common users have other candidates"):
        check_same_candidates(cf, other)
    for compare in (plot._winrate_pairwise, inputs.per_user_winrate):
        with pytest.raises(ValueError, match="other candidates"):
            compare(cf, other, "user_wise_ndcg_at_10")
    flipped = [(u, i, 1 - y) if i == "ib0" else (u, i, y) for u, i, y in rows]
    flipped = _predictions(tmp_path / "flipped.csv", flipped, 3)
    with pytest.raises(ValueError, match="1 of 3"):
        check_same_candidates(cf, flipped)
    tied = [("u", f"i{k}", int(k < 10)) for k in range(50)]  # one scorer, constant scores: the order breaks ties
    forward = _predictions(tmp_path / "forward.csv", tied, 0, score=0.5)
    backward = _predictions(tmp_path / "backward.csv", tied[::-1], 0, score=0.5)
    for compare in (plot._winrate_pairwise, inputs.per_user_winrate):
        with pytest.raises(ValueError, match="1 of 1 common users have other candidates"):
            compare(forward, backward, "user_wise_mrr")


def test_multi_llm_metrics_take_cf_from_the_tree_of_the_figures():
    assert multi_llm_metrics.cf_tree_of("amazon_Movies_TV_gpt-6-luna") == winrate_figures.SOL_TREE
    assert multi_llm_metrics.cf_tree_of(winrate_figures.PAPER_TREE) == winrate_figures.PAPER_TREE


def test_a_relative_results_root_finds_the_selected_mlp(tmp_path, monkeypatch):
    """The win-rate figures read the selected MLP's predictions under a relative --results-root as under its
    absolute path (the plotter joins the roots to its own folders)."""
    pytest.importorskip("seaborn")
    import multi_llm_winrate_inputs as inputs

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "mine" / winrate_figures.PAPER_TREE / "test" / winrate_figures.V_1M
    (folder / "mlp").mkdir(parents=True)
    (folder / "mlp" / "a_eval_stats.json").write_text("{}")
    (folder / "mlp" / "a_predictions.csv").write_text("user_id,item_id,label,score\n")
    write_selection(folder, [("Supervised Tabular (interaction_mlp)", None, "mlp")])
    for root in (Path("mine"), tmp_path / "mine"):
        args = argparse.Namespace(results_root=root, multi_llm_results_root=None)
        (entry,) = inputs.figure_entries(*winrate_figures.resolve_roots(args))["vs-categorical"]
        assert inputs.P._multi_model_baseline_csv(entry[1], "test", entry[2], "user_wise_auc") == (
            folder / "mlp" / "a_predictions.csv").resolve()


def _selected_tree(root, runs):
    """A results tree whose test selection holds one run per model-row label, with the predictions of its rows."""
    variant = root / "test" / "sel"
    for k, rows in enumerate(runs.values()):
        (variant / f"run{k}").mkdir(parents=True)
        (variant / f"run{k}" / "x_eval_stats.json").write_text("{}")
        _predictions(variant / f"run{k}" / "x_predictions.csv", rows, k)
    write_selection(variant, [(label, None, f"run{k}") for k, label in enumerate(runs)])
    return str(root)


def test_multi_llm_readers_read_only_the_runs_a_selection_holds(tmp_path, monkeypatch):
    """The multi-LLM tables and win-rate figures read a selection as the figures do (`selected_runs`): a run of
    another database (_STALE-DB-, listed by --include-stale-db) is no run, and a listed run that is missing or of
    another split stops them."""
    rows = [(u, f"i{u}{k}", int(k < 2)) for u in ("a", "b") for k in range(6)]
    mlp = "Supervised Tabular (interaction_mlp)"
    tree = Path(_selected_tree(tmp_path / "t", {"LLM (x)": rows, mlp: rows}))
    variant = tree / "test" / "sel"
    (variant / "run1").rename(variant / "run1_STALE-DB-abc")
    write_selection(variant, [("LLM (x)", None, "run0"), (mlp, None, "run1_STALE-DB-abc")])
    monkeypatch.setattr(winrate_figures, "V_1M", "sel")
    tables = lambda: multi_llm_metrics.selected_runs("m", tree, tree, "test", "sel", "sel")  # noqa: E731
    assert winrate_figures.selected_mlp_run(str(tree)) is None and [run[1] for run in tables()] == ["LLM (x)"]
    write_selection(variant, [("LLM (x)", None, "run0"), (mlp, None, "run0")])
    assert winrate_figures.selected_mlp_run(str(tree)) == str(variant / "run0")
    (variant / "run0" / "x_eval_stats.json").write_text('{"eval_split": "validation"}')
    for read in (lambda: winrate_figures.selected_mlp_run(str(tree)), tables):
        with pytest.raises(ValueError, match="holds no test run"):
            read()
    (variant / "run0").rename(variant / "gone")
    with pytest.raises(ValueError, match="missing"):
        tables()


@pytest.mark.parametrize("reverse", [False, True])
def test_multi_llm_metrics_refuse_runs_on_other_candidates(tmp_path, monkeypatch, reverse):
    """Every component, the model's own and the shared CF and popularity runs, is checked against the others, in any
    order of the components, also on a user the first component does not have."""
    if reverse:
        monkeypatch.setattr(multi_llm_metrics, "COMPONENTS", multi_llm_metrics.COMPONENTS[::-1])
    rows = [(u, f"i{u}{k}", int(k < 2)) for u in ("a", "b") for k in range(6)]
    other = rows[:5] + [("a", "i-new", 0)] + rows[6:]
    text, mlp, cf = "LLM (x)", "Supervised Tabular (interaction_mlp)", ["Collaborative Filtering", "Popularity"]
    own = _selected_tree(tmp_path / "own", {text: rows, mlp: rows})
    same = _selected_tree(tmp_path / "same", dict.fromkeys(cf, rows))
    runs = multi_llm_metrics.selected_runs("m", own, same, "test", "sel", "sel")
    assert [shared for *_, shared in runs].count(True) == 3
    other_cf = _selected_tree(tmp_path / "other", dict.fromkeys(cf, other))
    other_mlp = _selected_tree(tmp_path / "own-other", {text: rows, mlp: other})
    text_of_a = _selected_tree(tmp_path / "own-a", {text: rows[:6], mlp: rows})  # the MLP and CF differ on b
    other_b = _selected_tree(tmp_path / "other-b", dict.fromkeys(cf, rows[:11] + [("b", "i-new", 0)]))
    for mine, theirs in ((own, other_cf), (other_mlp, same), (text_of_a, other_b)):
        with pytest.raises(ValueError, match="1 of 2 common users have other candidates"):
            multi_llm_metrics.selected_runs("m", mine, theirs, "test", "sel", "sel")


def test_text_model_scores_in_float32_and_float64():
    """The tag stored n / 10 as float32, main as float64 (docs/paper_reproduction.md, text-model scores): integer
    scores keep their order and ties, so the per-user ranking metrics; nearby decimal scores and the calibration error
    can change."""
    rng = np.random.default_rng(0)
    labels = (rng.random(50) < 0.2).astype(float)
    labels[:2] = 1, 0
    scores = rng.integers(0, 11, 50) / 10

    def tag(values):
        return np.asarray(values, dtype=np.float32).astype(np.float64)

    assert not np.array_equal(tag(scores), scores)
    names = ("auc", "ndcg@10", "mrr", "precision@10", "recall@10")
    assert paper_user_metrics(labels, tag(scores), names) == paper_user_metrics(labels, scores, names)
    near = np.array([0.7, 0.70000001])  # 7 and 7.0000001: one float32 value
    assert paper_user_metrics(np.array([1.0, 0.0]), tag(near), ("auc",)) == {"auc": 0.5}
    assert paper_user_metrics(np.array([1.0, 0.0]), near, ("auc",)) == {"auc": 0.0}
    edge = pd.DataFrame({"label": [1, 0], "score": [0.3, 0.2]})
    assert expected_calibration_error(edge.assign(score=tag(edge.score))) == pytest.approx(0.45)
    assert expected_calibration_error(edge) == pytest.approx(0.25)
