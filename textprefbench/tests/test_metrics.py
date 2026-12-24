"""Tests of textprefbench.metrics; the `average` cases are ported from the benchmark's tests/test_evaluate.py."""
import gzip
import hashlib
import itertools
import json
from math import comb

import numpy as np
import pandas as pd
import pytest

from textprefbench import metrics
from textprefbench.errors import InputError
from textprefbench.metrics import evaluate, paper_argsort, per_user, summarise, user_metrics


def cutoffs(k):
    return ("auc", f"ndcg@{k}", "mrr", f"precision@{k}", f"recall@{k}")


ALL = cutoffs(10)
MODES = ("average", "numpy-2.3.5", "numpy-2.3.5-negated")


def make_frames(rng, n_users=30, n_cand=50, n_pos=10, n_levels=None):
    """Random candidates and predictions; n_levels limits the number of distinct scores (None: no ties)."""
    rows = []
    for u in range(n_users):
        labels = rng.permutation(np.r_[np.ones(n_pos, int), np.zeros(n_cand - n_pos, int)])
        scores = rng.permutation(n_cand).astype(float) if n_levels is None else rng.integers(0, n_levels, n_cand) / 2.0
        rows += [(f"u{u:03d}", f"i{j:03d}", int(lab), float(s)) for j, (lab, s) in enumerate(zip(labels, scores))]
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "label", "score"])
    return df[["user_id", "item_id", "label"]].astype({"label": "int8"}), df[["user_id", "item_id", "score"]]


def brute_force(labels, scores, k=10):
    """{metric: mean} over every ordering of the candidates that is consistent with the scores."""
    n, n_pos = len(labels), int(sum(labels))
    disc = 1.0 / np.log2(np.arange(2, n + 2))
    ideal = disc[:min(k, n_pos)].sum()
    out = []
    for perm in itertools.permutations(range(n)):
        if any(scores[perm[i]] < scores[perm[i + 1]] for i in range(n - 1)):
            continue
        lab = np.array([labels[i] for i in perm])
        pos_ranks = np.flatnonzero(lab) + 1
        neg_ranks = np.flatnonzero(lab == 0) + 1
        auc = np.mean([p < q for p in pos_ranks for q in neg_ranks])
        hits = lab[:k].sum()
        out.append((auc, (lab[:k] * disc[:k][:len(lab[:k])]).sum() / ideal, 1.0 / pos_ranks[0], hits / k,
                    hits / n_pos))
    return dict(zip(cutoffs(k), np.mean(out, axis=0)))


# ── average: the benchmark's evaluate.py ────────────────────────────────────

@pytest.mark.parametrize("n_levels", [None, 2, 5, 20])
def test_invariant_under_row_shuffling(n_levels):
    rng = np.random.default_rng(0)
    cand, pred = make_frames(rng, n_levels=n_levels)
    table, means = evaluate(cand, pred, metrics=ALL)
    for seed in range(5):
        c2 = cand.sample(frac=1.0, random_state=seed)
        p2 = pred.sample(frac=1.0, random_state=100 + seed)
        table2, means2 = evaluate(c2, p2, metrics=ALL)
        pd.testing.assert_frame_equal(table, table2, check_exact=True)
        assert means == means2


@pytest.mark.parametrize("labels,scores", [
    ([1, 0, 0, 1, 0], [1, 1, 1, 1, 1]),
    ([1, 0, 0, 1, 0, 0], [3, 3, 2, 2, 2, 1]),
    ([0, 0, 1, 0, 1, 0, 1], [5, 5, 5, 4, 4, 4, 4]),
    ([0, 1, 0, 0, 0, 1, 0], [2, 1, 1, 1, 0, 0, 0]),
    ([1, 1, 0, 0, 0, 0, 0, 1], [0.5, 0.1, 0.5, 0.5, 0.1, 0.1, 0.9, 0.1]),
])
@pytest.mark.parametrize("k", [1, 2, 3, 10])
def test_ties_equal_brute_force_average_over_orderings(labels, scores, k):
    got = user_metrics(np.array(labels), np.array(scores, dtype=float), metrics=cutoffs(k))
    expected = brute_force(labels, scores, k)
    assert list(got) == list(expected)
    np.testing.assert_allclose(list(got.values()), list(expected.values()), rtol=0, atol=1e-12)


def test_random_small_tied_examples_equal_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(40):
        n = int(rng.integers(3, 9))
        labels = rng.permutation(np.r_[1, 0, rng.integers(0, 2, n - 2)])
        scores = rng.integers(0, 3, n).astype(float)
        k = int(rng.integers(1, 10))
        got = user_metrics(labels, scores, metrics=cutoffs(k))
        expected = brute_force(list(labels), list(scores), k)
        np.testing.assert_allclose(list(got.values()), list(expected.values()), rtol=0, atol=1e-12)


@pytest.mark.parametrize("n_levels", [None, 4])
def test_agrees_with_scikit_learn(n_levels):
    """Without ties: AUC, NDCG@10 and a direct MRR. With ties: scikit-learn averages AUC and NDCG the same way."""
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(2)
    cand, pred = make_frames(rng, n_levels=n_levels)
    table, _ = evaluate(cand, pred)
    df = cand.merge(pred, on=["user_id", "item_id"])
    for user, g in df.groupby("user_id"):
        y, s = g["label"].to_numpy(), g["score"].to_numpy()
        assert table.loc[user, "auc"] == pytest.approx(sklearn_metrics.roc_auc_score(y, s), abs=1e-12)
        assert table.loc[user, "ndcg@10"] == pytest.approx(sklearn_metrics.ndcg_score([y], [s], k=10), abs=1e-12)
        if n_levels is None:
            first = np.flatnonzero(y[np.argsort(-s)])[0] + 1
            assert table.loc[user, "mrr"] == pytest.approx(1.0 / first, abs=1e-12)


def test_equal_infinite_scores_are_tied():
    """+inf and -inf scores tie with each other like equal finite scores, and the result equals the brute force."""
    labels = [1, 0, 1, 0, 0, 1, 0]
    infinite = [np.inf, np.inf, 1.0, -np.inf, -np.inf, -np.inf, np.inf]
    finite = [9.0, 9.0, 1.0, -9.0, -9.0, -9.0, 9.0]
    for k in (2, 10):
        got = user_metrics(np.array(labels), np.array(infinite), metrics=cutoffs(k))
        assert got == user_metrics(np.array(labels), np.array(finite), metrics=cutoffs(k))
        np.testing.assert_allclose(list(got.values()), list(brute_force(labels, infinite, k).values()), rtol=0,
                                   atol=1e-12)


def test_all_scores_tied_gives_chance_level():
    labels = np.r_[np.ones(10), np.zeros(40)]
    got = user_metrics(labels, np.zeros(50), metrics=ALL)
    assert got["auc"] == pytest.approx(0.5)
    assert got["ndcg@10"] == pytest.approx(0.2)       # 10 positives among 50: each top-10 position holds 0.2 of one
    assert got["precision@10"] == pytest.approx(0.2)
    assert got["recall@10"] == pytest.approx(0.2)
    # P(first positive at rank r) = C(50 - r, 9) / C(50, 10)
    assert got["mrr"] == pytest.approx(sum(comb(50 - r, 9) / comb(50, 10) / r for r in range(1, 42)))


def test_precision_divides_by_k_when_a_user_has_fewer_candidates():
    got = user_metrics(np.array([1, 0, 1]), np.array([3.0, 2.0, 1.0]), metrics=("precision@10", "recall@10"))
    assert got == {"precision@10": 0.2, "recall@10": 1.0}


def test_rejects_incomplete_or_duplicate_predictions():
    cand, pred = make_frames(np.random.default_rng(3), n_users=3)
    with pytest.raises(InputError, match="1 candidate rows have no score"):
        evaluate(cand, pred.iloc[1:])
    with pytest.raises(InputError, match="duplicate"):
        evaluate(cand, pd.concat([pred, pred.iloc[:1]]))
    with pytest.raises(InputError, match="not candidates"):
        evaluate(cand, pd.concat([pred, pd.DataFrame({"user_id": ["u000"], "item_id": ["other"], "score": [1.0]})]))
    with pytest.raises(InputError, match="no score"):
        evaluate(cand, pred.assign(score=np.where(np.arange(len(pred)) == 4, np.nan, pred.score)))
    with pytest.raises(InputError, match="labels must be 0 or 1"):
        evaluate(cand.assign(label=cand.label * 2), pred)
    with pytest.raises(InputError, match="missing: score"):
        evaluate(cand, pred.rename(columns={"score": "s"}))
    with pytest.raises(InputError, match="missing: label"):
        evaluate(cand.drop(columns="label"), pred)
    with pytest.raises(InputError, match="numbers"):
        evaluate(cand, pred.assign(score="high"))


def test_id_types_that_cannot_be_joined():
    cand, pred = make_frames(np.random.default_rng(3), n_users=3)
    numbered = pred.assign(item_id=pred.item_id.str[1:].astype(int))
    with pytest.raises(InputError, match="item_id is .* in candidates, int64 in predictions"):
        evaluate(cand, numbered)
    expected = per_user(cand, pred)
    got = per_user(cand.assign(item_id=numbered.item_id), numbered)         # one type in both: fine
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())


def test_missing_identifiers_and_empty_inputs():
    frame = pd.DataFrame({"user_id": ["u", "u"], "item_id": ["i", "j"], "label": [1, 0], "score": [1.0, 0.0]})
    with pytest.raises(InputError, match="empty"):
        evaluate(frame.iloc[:0], frame.iloc[:0])
    for key in ["user_id", "item_id"]:
        invalid = frame.copy()
        invalid.loc[0, key] = None
        with pytest.raises(InputError, match="null"):
            evaluate(invalid, frame)
        with pytest.raises(InputError, match="null"):
            evaluate(frame, invalid)


@pytest.mark.parametrize("ties", MODES)
def test_degenerate_user_raises(ties):
    cand = pd.DataFrame({"user_id": ["a", "a", "b", "b", "c", "c"], "item_id": list("xyxyxy"),
                         "label": [1, 0, 1, 1, 0, 0]})
    with pytest.raises(InputError, match=r"2 users \(first: b\) lack a positive or a negative"):
        per_user(cand, np.arange(6.0), ties=ties)
    for labels in ([1, 1], [0, 0]):
        with pytest.raises(InputError, match="at least one positive and one negative"):
            user_metrics(np.array(labels), np.array([1.0, 0.0]), ties=ties)


def test_array_scores_equal_joined_scores():
    cand, pred = make_frames(np.random.default_rng(4), n_users=5, n_levels=3)
    shuffled = pred.sample(frac=1.0, random_state=0)
    for ties in MODES:
        joined = per_user(cand, shuffled, metrics=ALL, ties=ties)
        aligned = per_user(cand, pred.score.to_numpy(), metrics=ALL, ties=ties)
        pd.testing.assert_frame_equal(joined, aligned, check_exact=True)
        pd.testing.assert_frame_equal(joined, per_user(cand, pred.score, metrics=ALL, ties=ties), check_exact=True)
    with pytest.raises(InputError, match="one value per candidate row"):
        per_user(cand, pred.score.to_numpy()[1:])
    with pytest.raises(InputError, match="1 candidate rows have no score"):
        per_user(cand, np.r_[np.nan, pred.score.to_numpy()[1:]])


def test_metric_tie_and_order_arguments():
    labels, scores = np.array([1, 0, 0]), np.array([0.3, 0.2, 0.1])
    assert list(user_metrics(labels, scores)) == ["auc", "ndcg@10", "mrr"]
    assert user_metrics(labels, scores, metrics="mrr") == {"mrr": 1.0}
    assert list(user_metrics(labels, scores, metrics=("recall@2", "ndcg@1", "auc"))) == ["recall@2", "ndcg@1", "auc"]
    for bad in (("ndcg@0",), ("ndcg@",), ("NDCG@10",), ("map",), ("precision@01",)):
        with pytest.raises(InputError, match="unknown metric"):
            user_metrics(labels, scores, metrics=bad)
    with pytest.raises(InputError, match="named twice"):
        user_metrics(labels, scores, metrics=("auc", "auc"))
    with pytest.raises(InputError, match="cannot be empty"):
        user_metrics(labels, scores, metrics=())
    with pytest.raises(InputError, match="sequence of names"):
        user_metrics(labels, scores, metrics=None)
    for bad in ([["auc"]], ("auc", 10)):
        with pytest.raises(InputError, match="must be strings"):
            user_metrics(labels, scores, metrics=bad)
    with pytest.raises(InputError, match="unknown ties 'numpy'"):
        user_metrics(labels, scores, ties="numpy")
    cand = pd.DataFrame({"user_id": ["u", "u"], "item_id": ["i", "j"], "label": [1, 0]})
    with pytest.raises(InputError, match="unknown order"):
        per_user(cand, np.array([1.0, 0.0]), order="random")
    with pytest.raises(InputError, match="1-D arrays of one length"):
        user_metrics(labels, scores[:2])
    with pytest.raises(InputError, match="NaN"):
        user_metrics(labels, np.array([np.nan, 0.2, 0.1]))
    with pytest.raises(InputError, match="0 or 1"):
        user_metrics(np.array([2, 0, 0]), scores)


def test_users_sorted_or_in_order_of_appearance():
    cand, pred = make_frames(np.random.default_rng(5), n_users=6)
    cand = cand.iloc[::-1].reset_index(drop=True)
    by_id = per_user(cand, pred)
    first_seen = per_user(cand, pred, order="input")
    assert list(by_id.index) == sorted(cand.user_id.unique())
    assert list(first_seen.index) == list(cand.user_id.unique())
    assert by_id.index.name == first_seen.index.name == "user_id"
    pd.testing.assert_frame_equal(by_id, first_seen.sort_index(), check_exact=True)


def test_evaluate_means_are_sum_over_users():
    cand, pred = make_frames(np.random.default_rng(6), n_levels=7)
    table, means = evaluate(cand, pred, metrics=ALL)
    assert list(means) == [*ALL, "n_users"]
    assert means["n_users"] == 30
    for name in ALL:
        assert means[name] == float(np.sum(table[name].to_numpy()) / 30)
    with pytest.raises(InputError, match="must be a DataFrame"):
        evaluate(cand, pred.score.to_numpy())


def test_ids_of_pandas_string_and_object_dtypes():
    cand, pred = make_frames(np.random.default_rng(7), n_users=4, n_levels=3)
    expected = per_user(cand, pred)
    for dtype in ("string", object):
        got = per_user(cand.astype({"user_id": dtype, "item_id": dtype}), pred.astype({"user_id": dtype}))
        np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
        assert list(got.index) == list(expected.index)


# ── numpy-2.3.5 modes: the paper's order ────────────────────────────────────

def test_paper_ties_match_reference_order():
    """The paper's own fixture (tests/test_paper_tables.py at the tag `paper-reproduction`)."""
    scores = np.array([.1, .4, .5, .5, .6, .1, .4, .9, .2, .4] * 5)
    expected = [0, 5, 15, 10, 25, 30, 20, 35, 40, 45, 18, 48, 38, 28, 8, 21, 29, 31, 26, 16, 11, 9,
                39, 49, 46, 36, 41, 19, 6, 1, 3, 2, 13, 12, 43, 42, 33, 32, 22, 23, 14, 4, 44, 24, 34,
                27, 7, 17, 47, 37]
    for dtype in (np.float32, np.float64):
        assert paper_argsort(scores.astype(dtype)).tolist() == expected
    assert paper_argsort(np.ones(50)).tolist() == list(range(50))
    rng = np.random.default_rng(42)
    for count in (1, 49, 50, 51):
        for _ in range(50):
            values = rng.integers(10, size=count)
            assert np.array_equal(values[paper_argsort(values)], np.sort(values))


# The tied lists of PAPER_SIZES (RandomState(n): n scores in quarters) and the SHA-256 of their np.argsort orders
# (little-endian int64) with NumPy 2.3.5 on an AVX2 CPU (AMD EPYC 7662), the machine of the paper's runs.
PAPER_SIZES = (2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 33, 43, 47, 64, 65, 100, 128, 129, 200, 255, 256)
PAPER_ORDERS_SHA256 = "217f6a56bd9dbd843797b2dccb86691992a3b0ecb855350dd4d18d5f8eae3905"


def test_paper_ties_of_other_lengths_match_numpy_2_3_5():
    """Lists other than 50 items (the golden fixtures have shorter ones) get the paper's order
    with any NumPy (1.26 sorts ties otherwise) on any CPU, up to 256 items."""
    digest = hashlib.sha256()
    for n in PAPER_SIZES:
        values = np.random.RandomState(n).randint(0, max(2, n // 4), n).astype(np.float64) / 4
        order = paper_argsort(values)
        assert order.dtype == np.intp and np.array_equal(values[order], np.sort(values)), n
        digest.update(order.astype("<i8").tobytes())
    assert digest.hexdigest() == PAPER_ORDERS_SHA256
    assert paper_argsort(np.array([3.0])).tolist() == [0] and paper_argsort(np.array([])).tolist() == []
    long = np.zeros(257)
    np.testing.assert_array_equal(paper_argsort(long), np.argsort(long))  # beyond the replayed lengths
    with_inf = np.array([1.0, np.inf, 1.0, 0.0])
    np.testing.assert_array_equal(paper_argsort(with_inf), np.argsort(with_inf))


def test_paper_argsort_replays_only_the_dtypes_numpy_2_3_5_sorts_with_its_network():
    """NumPy 2.3.5 sorts bool, 8- and 16-bit numbers with its introsort, not the AVX2 network: no replay for them.
    The same ties as float64 or int32 are replayed, and the package's metrics cast scores to float64."""
    scores = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1] * 3)
    replayed = paper_argsort(scores.astype(np.float64))
    assert not np.array_equal(replayed, np.argsort(scores, kind="stable"))  # the ties do get reordered
    for dtype in (np.int32, np.int64, np.uint32, np.uint64, np.float32):
        np.testing.assert_array_equal(paper_argsort(scores.astype(dtype)), replayed)
    for dtype in (np.bool_, np.int8, np.int16, np.uint8, np.uint16, np.float16):
        values = scores.astype(dtype)
        np.testing.assert_array_equal(paper_argsort(values), np.argsort(values))
    labels = np.array([1, 0] * 15)
    assert (user_metrics(labels, scores.astype(np.int8), ties="numpy-2.3.5")
            == user_metrics(labels, scores.astype(np.float64), ties="numpy-2.3.5"))


def _paper_reference(labels, scores, k, negated):
    """The paper's definitions written out: notebooks/utils/metrics.py (tables) and user_wise_metrics.py (negated)."""
    labels = labels.astype(float)
    down = paper_argsort(-scores)
    up = paper_argsort(scores)
    ranked = labels[down][:k]
    discounts = np.log2(np.arange(1, ranked.size + 1) + 1)
    ideal = np.sort(labels)[::-1][:k]
    ndcg = float(np.sum((2 ** ranked - 1) / discounts)) / float(np.sum((2 ** ideal - 1) / discounts[:ideal.size]))
    if negated:
        top, first = labels[down][:k], labels[down]
        precision = float(top.sum()) / k
    else:
        top, first = labels[up[-k:]], labels[up[::-1]]
        precision = float(top.mean())
    return {"ndcg@10": ndcg, "mrr": 1.0 / (np.flatnonzero(first == 1)[0] + 1), "precision@10": precision,
            "recall@10": float(top.sum()) / float(labels.sum())}


@pytest.mark.parametrize("ties", ["numpy-2.3.5", "numpy-2.3.5-negated"])
def test_numpy_modes_follow_the_paper_definitions(ties):
    rng = np.random.default_rng(8)
    for n in (50, 50, 50, 7, 23):
        for levels in (2, 5, 11):
            labels = rng.permutation(np.r_[np.ones(n // 5 + 1, int), np.zeros(n - n // 5 - 1, int)])
            scores = rng.integers(0, levels, n) / (levels - 1)
            got = user_metrics(labels, scores, metrics=ALL, ties=ties)
            expected = _paper_reference(labels, scores, 10, ties.endswith("negated"))
            assert {name: got[name] for name in expected} == expected
            assert got["auc"] == user_metrics(labels, scores, metrics=("auc",))["auc"]   # AUC: average ranks


def test_numpy_modes_row_order():
    """The numpy-2.3.5 modes rank ties in the candidates' row order; `average` does not depend on it."""
    cand, pred = make_frames(np.random.default_rng(9), n_users=20, n_levels=3)
    reversed_rows = cand.iloc[::-1]
    for ties in MODES:
        table = per_user(cand, pred, metrics=ALL, ties=ties)
        for user, rows in cand.merge(pred, on=["user_id", "item_id"]).groupby("user_id"):
            expected = user_metrics(rows.label.to_numpy(), rows.score.to_numpy(), metrics=ALL, ties=ties)
            assert table.loc[user].to_dict() == expected
        changed = (per_user(reversed_rows, pred, metrics=ALL, ties=ties).sort_index() != table).to_numpy().any()
        assert changed == (ties != "average")


def test_precision_in_numpy_modes_for_short_lists():
    labels, scores = np.array([1, 0, 1]), np.array([1.0, 1.0, 0.0])
    assert user_metrics(labels, scores, metrics=("precision@10",), ties="numpy-2.3.5") == {"precision@10": 2 / 3}
    assert user_metrics(labels, scores, metrics=("precision@10",), ties="numpy-2.3.5-negated") == {
        "precision@10": 0.2}


# ── summarise, intervals, files ─────────────────────────────────────────────

def test_single_user_summary_is_valid_json():
    cand, pred = make_frames(np.random.default_rng(42), n_users=1)
    result = summarise(cand, pred["score"])
    assert result["n_users"] == 1
    assert "ci95" not in result["auc"]
    json.dumps(result, allow_nan=False)


def test_summarise_rounds_means_and_intervals():
    cand, pred = make_frames(np.random.default_rng(10), n_levels=4)
    table = per_user(cand, pred, metrics=ALL)
    result = summarise(cand, pred, metrics=ALL, digits=4)
    assert list(result) == ["n_users", *ALL]
    for name in ALL:
        values = table[name].to_numpy()
        mean = float(values.mean())
        half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
        assert result[name] == {"mean": round(mean, 4), "ci95": [round(mean - half, 4), round(mean + half, 4)]}
        assert all(type(value) is float for value in [result[name]["mean"], *result[name]["ci95"]])
    assert summarise(cand, pred, interval=False)["auc"] == {"mean": round(float(table.auc.mean()), 6)}
    assert json.loads(json.dumps(summarise(cand, pred))) == summarise(cand, pred)


def test_confidence_interval():
    low, high = metrics.confidence_interval(np.array([0.2, 0.4, 0.6, 0.8]))
    half = 1.96 * np.std([0.2, 0.4, 0.6, 0.8], ddof=1) / 2
    assert (low, high) == pytest.approx((0.5 - half, 0.5 + half), abs=1e-15)
    for bad in (np.array([0.5]), np.array([[0.1, 0.2]]), np.array([0.1, np.nan]), np.array([0.1, np.inf])):
        with pytest.raises(InputError, match="at least two finite numbers"):
            metrics.confidence_interval(bad)


def test_close_scores_survive_csv(tmp_path):
    scores = tmp_path / "scores.csv"
    text = "user_id,item_id,score\n007,x,0.12345678901234569\n007,y,0.12345678901234568\n"
    scores.write_text(text)
    frame = metrics.read_predictions(scores)
    a, b = frame["score"]
    assert a > b
    assert frame.user_id.tolist() == ["007", "007"]                     # ids stay strings
    packed = tmp_path / "scores.csv.gz"
    packed.write_bytes(gzip.compress(text.encode()))
    pd.testing.assert_frame_equal(metrics.read_predictions(packed), frame)
    frame.to_parquet(tmp_path / "scores.parquet")
    pd.testing.assert_frame_equal(metrics.read_predictions(tmp_path / "scores.parquet"), frame)


def test_csv_ids_that_look_missing_are_ids(tmp_path):
    """"NA", "null" or "nan" in an id column are ids (only an empty id is missing); a score of "NA" is missing."""
    path = tmp_path / "scores.csv"
    path.write_text("user_id,item_id,score\nNA,null,1\nNA,nan,NA\n,x,0\n")
    frame = metrics.read_predictions(path)
    assert frame.user_id.tolist()[:2] == ["NA", "NA"] and pd.isna(frame.user_id[2])
    assert frame.item_id.tolist() == ["null", "nan", "x"] and np.isnan(frame.score[1])
    candidates = tmp_path / "candidates.csv"
    candidates.write_text("user_id,item_id,label\nNA,null,1\nNA,b,0\n")
    scores = pd.DataFrame({"user_id": ["NA", "NA"], "item_id": ["null", "b"], "score": [0.9, 0.1]})
    scores.to_csv(path, index=False)
    assert metrics.evaluate(metrics.read_csv(candidates, "label"), metrics.read_predictions(path))[1]["auc"] == 1.0


def test_csv_scores_are_parsed_exactly(tmp_path):
    values = np.random.default_rng(11).random(5000) * np.repeat([1.0, 1e-7, 1e7, -1.0, 3.0], 1000)
    path = tmp_path / "scores.csv"
    path.write_text("user_id,item_id,score\n" + "".join(f"u,i{j},{float(v)!r}\n" for j, v in enumerate(values))
                    + "u,a,inf\nu,b,-inf\nu,c,\n")
    scores = metrics.read_predictions(path)["score"].to_numpy()
    assert scores.dtype == np.float64
    np.testing.assert_array_equal(scores[:-3], values)
    assert scores[-3] == np.inf and scores[-2] == -np.inf and np.isnan(scores[-1])
    path.write_text("user_id,item_id,score\nu,i,high\n")
    with pytest.raises(InputError, match="must be numbers"):
        metrics.read_predictions(path)


def test_read_predictions_refusals(tmp_path):
    with pytest.raises(InputError, match="no such predictions file"):
        metrics.read_predictions(tmp_path / "missing.csv")
    (tmp_path / "scores.json").write_text("{}")
    with pytest.raises(InputError, match=r"\.parquet, \.csv or \.csv\.gz"):
        metrics.read_predictions(tmp_path / "scores.json")
    (tmp_path / "scores.csv").write_text("user_id,item_id,value\nu,i,1\n")
    with pytest.raises(InputError, match="missing: score"):
        metrics.read_predictions(tmp_path / "scores.csv")
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "bad.parquet").write_text("not parquet")
    (tmp_path / "cut.csv.gz").write_bytes(gzip.compress(b"user_id,item_id,score\nu,i,1\n" * 100)[:40])
    (tmp_path / "latin.csv").write_bytes(b"user_id,item_id,score\n\xe9\xff,i,1\n")
    for name in ("empty.csv", "bad.parquet", "cut.csv.gz", "latin.csv"):
        with pytest.raises(InputError, match="not a readable predictions file"):
            metrics.read_predictions(tmp_path / name)


def test_parquet_ids_are_read_as_strings(tmp_path):
    cand, pred = make_frames(np.random.default_rng(5), n_users=3)
    numbered = pred.assign(user_id=pred.user_id.str[1:].astype(int), item_id=pred.item_id.str[1:].astype(float))
    numbered.loc[0, "item_id"] = np.nan
    numbered.to_parquet(tmp_path / "scores.parquet")
    frame = metrics.read_predictions(tmp_path / "scores.parquet")
    assert frame.user_id.tolist() == [str(value) for value in numbered.user_id]
    assert frame.item_id.isna().tolist() == [True] + [False] * (len(frame) - 1)   # null ids stay null
    assert frame.item_id.iloc[1] == "1.0"
    np.testing.assert_array_equal(frame.score.to_numpy(), pred.score.to_numpy())
    with pytest.raises(InputError, match="null"):
        evaluate(cand, frame)
    renamed = cand.assign(user_id=cand.user_id.str[1:].astype(int).astype(str))
    numbered.assign(item_id=pred.item_id).to_parquet(tmp_path / "scores.parquet")
    table, _ = evaluate(renamed, metrics.read_predictions(tmp_path / "scores.parquet"))
    np.testing.assert_array_equal(table.to_numpy(), per_user(cand, pred).to_numpy())


def test_top_level_names():
    import textprefbench

    assert textprefbench.evaluate is evaluate
    assert textprefbench.summarise is summarise
