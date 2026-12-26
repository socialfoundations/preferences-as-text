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
from textprefbench.metrics import evaluate, argsort_numpy_2_3_5, per_user, summarise, user_metrics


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


def test_id_types_that_cannot_be_joined():
    cand, pred = make_frames(np.random.default_rng(3), n_users=3)
    numbered = pred.assign(item_id=pred.item_id.str[1:].astype(int))
    with pytest.raises(InputError, match="item_id is .* in candidates, int64 in predictions"):
        evaluate(cand, numbered)
    expected = per_user(cand, pred)
    got = per_user(cand.assign(item_id=numbered.item_id), numbered)         # one type in both: fine
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("ties", MODES)
def test_degenerate_user_raises(ties):
    cand = pd.DataFrame({"user_id": ["a", "a", "b", "b", "c", "c"], "item_id": list("xyxyxy"),
                         "label": [1, 0, 1, 1, 0, 0]})
    with pytest.raises(InputError, match=r"2 users lack a positive or a negative"):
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


def test_metric_names_and_their_order():
    labels, scores = np.array([1, 0, 0]), np.array([0.3, 0.2, 0.1])
    assert list(user_metrics(labels, scores)) == ["auc", "ndcg@10", "mrr"]
    assert user_metrics(labels, scores, metrics="mrr") == {"mrr": 1.0}
    assert list(user_metrics(labels, scores, metrics=("recall@2", "ndcg@1", "auc"))) == ["recall@2", "ndcg@1", "auc"]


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
        assert argsort_numpy_2_3_5(scores.astype(dtype)).tolist() == expected
    assert argsort_numpy_2_3_5(np.ones(50)).tolist() == list(range(50))
    rng = np.random.default_rng(42)
    for count in (1, 49, 50, 51):
        for _ in range(50):
            values = rng.integers(10, size=count)
            assert np.array_equal(values[argsort_numpy_2_3_5(values)], np.sort(values))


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
        order = argsort_numpy_2_3_5(values)
        assert order.dtype == np.intp and np.array_equal(values[order], np.sort(values)), n
        digest.update(order.astype("<i8").tobytes())
    assert digest.hexdigest() == PAPER_ORDERS_SHA256
    assert argsort_numpy_2_3_5(np.array([3.0])).tolist() == [0] and argsort_numpy_2_3_5(np.array([])).tolist() == []
    long = np.zeros(257)
    np.testing.assert_array_equal(argsort_numpy_2_3_5(long), np.argsort(long))  # beyond the replayed lengths
    with_inf = np.array([1.0, np.inf, 1.0, 0.0])
    np.testing.assert_array_equal(argsort_numpy_2_3_5(with_inf), np.argsort(with_inf))


def test_argsort_numpy_2_3_5_replays_only_the_dtypes_numpy_2_3_5_sorts_with_its_network():
    """NumPy 2.3.5 sorts bool, 8- and 16-bit numbers with its introsort, not the AVX2 network: no replay for them.
    The same ties as float64 or int32 are replayed, and the package's metrics cast scores to float64."""
    scores = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1] * 3)
    replayed = argsort_numpy_2_3_5(scores.astype(np.float64))
    assert not np.array_equal(replayed, np.argsort(scores, kind="stable"))  # the ties do get reordered
    for dtype in (np.int32, np.int64, np.uint32, np.uint64, np.float32):
        np.testing.assert_array_equal(argsort_numpy_2_3_5(scores.astype(dtype)), replayed)
    for dtype in (np.bool_, np.int8, np.int16, np.uint8, np.uint16, np.float16):
        values = scores.astype(dtype)
        np.testing.assert_array_equal(argsort_numpy_2_3_5(values), np.argsort(values))
    labels = np.array([1, 0] * 15)
    assert (user_metrics(labels, scores.astype(np.int8), ties="numpy-2.3.5")
            == user_metrics(labels, scores.astype(np.float64), ties="numpy-2.3.5"))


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


@pytest.mark.parametrize("ties, scores, expected", [
    ("average", [3.0, 2.0, 1.0], {"precision@10": 0.2, "recall@10": 1.0}),
    ("numpy-2.3.5", [1.0, 1.0, 0.0], {"precision@10": 2 / 3}),  # the paper's tables: a mean over the list
    ("numpy-2.3.5-negated", [1.0, 1.0, 0.0], {"precision@10": 0.2})])
def test_precision_of_a_list_shorter_than_k(ties, scores, expected):
    assert user_metrics(np.array([1, 0, 1]), np.array(scores), metrics=tuple(expected), ties=ties) == expected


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
    result = summarise(cand, pred, metrics=ALL)
    assert list(result) == ["n_users", *ALL]
    for name in ALL:
        values = table[name].to_numpy()
        mean = float(values.mean())
        half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
        assert result[name] == {"mean": round(mean, 6), "ci95": [round(mean - half, 6), round(mean + half, 6)]}
        assert all(type(value) is float for value in [result[name]["mean"], *result[name]["ci95"]])
    assert summarise(cand, pred, interval=False)["auc"] == {"mean": round(float(table.auc.mean()), 6)}
    assert json.loads(json.dumps(summarise(cand, pred))) == summarise(cand, pred)


def test_confidence_interval():
    low, high = metrics.confidence_interval(np.array([0.2, 0.4, 0.6, 0.8]))
    half = 1.96 * np.std([0.2, 0.4, 0.6, 0.8], ddof=1) / 2
    assert (low, high) == pytest.approx((0.5 - half, 0.5 + half), abs=1e-15)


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


# ── refusals ────────────────────────────────────────────────────────────────

CAND, PRED = make_frames(np.random.default_rng(3), n_users=3)
PAIR = pd.DataFrame({"user_id": ["u", "u"], "item_id": ["i", "j"], "label": [1, 0], "score": [1.0, 0.0]})
LABELS, SCORES = np.array([1, 0, 0]), np.array([0.3, 0.2, 0.1])


def _null(key):
    frame = PAIR.copy()
    frame.loc[0, key] = None
    return frame


def _read(name, content):
    """read_predictions of the file `name` written with `content` (text or bytes; None: no file) in tmp_path."""
    def call(tmp_path):
        if content is not None:
            (tmp_path / name).write_bytes(content if isinstance(content, bytes) else content.encode())
        return metrics.read_predictions(tmp_path / name)
    return call


REFUSALS = [  # (id, call(tmp_path), message of the InputError)
    ("a pair without a score", lambda tmp: evaluate(CAND, PRED.iloc[1:]), "1 candidate rows have no score"),
    ("a duplicate pair", lambda tmp: evaluate(CAND, pd.concat([PRED, PRED.iloc[:1]])), "duplicate"),
    ("a pair not a candidate", lambda tmp: evaluate(CAND, pd.concat([PRED, pd.DataFrame(
        {"user_id": ["u000"], "item_id": ["other"], "score": [1.0]})])), "not candidates"),
    ("a NaN score", lambda tmp: evaluate(CAND, PRED.assign(score=np.where(np.arange(len(PRED)) == 4, np.nan,
                                                                          PRED.score))), "no score"),
    ("a label 2", lambda tmp: evaluate(CAND.assign(label=CAND.label * 2), PRED), "labels must be 0 or 1"),
    ("no score column", lambda tmp: evaluate(CAND, PRED.rename(columns={"score": "s"})), "missing: score"),
    ("no label column", lambda tmp: evaluate(CAND.drop(columns="label"), PRED), "missing: label"),
    ("text scores", lambda tmp: evaluate(CAND, PRED.assign(score="high")), "numbers"),
    ("an array of predictions", lambda tmp: evaluate(CAND, PRED.score.to_numpy()), "must be a DataFrame"),
    ("empty inputs", lambda tmp: evaluate(PAIR.iloc[:0], PAIR.iloc[:0]), "empty"),
    *[(f"a null {key} in the {side}", lambda tmp, key=key, side=side: evaluate(
        *((_null(key), PAIR) if side == "candidates" else (PAIR, _null(key)))), "null")
      for key in ("user_id", "item_id") for side in ("candidates", "predictions")],
    *[(f"metric {bad!r}", lambda tmp, bad=bad: user_metrics(LABELS, SCORES, metrics=(bad,)), "unknown metric")
      for bad in ("ndcg@0", "ndcg@", "NDCG@10", "map", "precision@01")],
    ("a metric twice", lambda tmp: user_metrics(LABELS, SCORES, metrics=("auc", "auc")), "named twice"),
    ("no metric", lambda tmp: user_metrics(LABELS, SCORES, metrics=()), "cannot be empty"),
    ("metrics None", lambda tmp: user_metrics(LABELS, SCORES, metrics=None), "sequence of names"),
    *[(f"metrics {bad!r}", lambda tmp, bad=bad: user_metrics(LABELS, SCORES, metrics=bad), "must be strings")
      for bad in ([["auc"]], ("auc", 10))],
    ("unknown ties", lambda tmp: user_metrics(LABELS, SCORES, ties="numpy"), "unknown ties 'numpy'"),
    ("unknown order", lambda tmp: per_user(PAIR.drop(columns="score"), np.array([1.0, 0.0]), order="random"),
     "unknown order"),
    ("lengths differ", lambda tmp: user_metrics(LABELS, SCORES[:2]), "1-D arrays of one length"),
    ("a NaN user score", lambda tmp: user_metrics(LABELS, np.array([np.nan, 0.2, 0.1])), "NaN"),
    ("a user label 2", lambda tmp: user_metrics(np.array([2, 0, 0]), SCORES), "0 or 1"),
    *[(f"an interval of {bad!r}", lambda tmp, bad=bad: metrics.confidence_interval(bad), "at least two finite numbers")
      for bad in (np.array([0.5]), np.array([[0.1, 0.2]]), np.array([0.1, np.nan]), np.array([0.1, np.inf]))],
    ("no file", _read("missing.csv", None), "no such predictions file"),
    ("a JSON file", _read("scores.json", "{}"), r"\.parquet, \.csv or \.csv\.gz"),
    ("no score column in a file", _read("scores.csv", "user_id,item_id,value\nu,i,1\n"), "missing: score"),
    ("text scores in a file", _read("scores.csv", "user_id,item_id,score\nu,i,high\n"), "must be numbers"),
    *[(f"unreadable {name}", _read(name, content), "not a readable predictions file") for name, content in (
        ("empty.csv", ""), ("bad.parquet", "not parquet"),
        ("cut.csv.gz", gzip.compress(b"user_id,item_id,score\nu,i,1\n" * 100)[:40]),
        ("latin.csv", b"user_id,item_id,score\n\xe9\xff,i,1\n"))],
]


@pytest.mark.parametrize("call, message", [row[1:] for row in REFUSALS], ids=[row[0] for row in REFUSALS])
def test_refusals(tmp_path, call, message):
    with pytest.raises(InputError, match=message):
        call(tmp_path)
