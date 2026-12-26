"""The training-negatives sampler: weights, draws, exclusions, and the pairs of baselines/categorical_mlp.py."""
import math

import _hf_baselines
import numpy as np
import pandas as pd
import pytest

from textprefbench import data, tune
from textprefbench.errors import InputError
from textprefbench.models import sampling


def test_sample_negatives_checks_exclude_and_weights():
    rng = np.random.RandomState(0)
    weights = np.array([1.0, 1.0, 1e9])
    for exclude in (np.array([-1]), np.array([3]), np.array([0.5]), np.array(["a"], dtype=object)):
        with pytest.raises(InputError, match="exclude must hold item positions"):
            sampling.sample_negatives(rng, weights, 2, exclude)
    for bad in (np.array([1.0, np.nan]), np.array([1.0, -1.0]), np.array([[1.0, 1.0]])):
        with pytest.raises(InputError, match="weights must be"):
            sampling.sample_negatives(rng, bad, 1, np.array([], dtype=np.intp))
    assert sampling.sample_negatives(np.random.RandomState(0), weights, 2, np.array([], dtype=np.intp))[0] == 2
    assert 2 not in sampling.sample_negatives(np.random.RandomState(0), weights, 2, np.array([2]))
    assert sampling.sample_negatives(rng, weights, 2, []).shape == (2,)  # an empty list: nothing excluded


def test_popularity_weights():
    counts = np.array([0, 1, 10])
    np.testing.assert_array_equal(sampling.popularity_weights(counts), (counts + 1e-10) ** (1 / 1.2))
    np.testing.assert_array_equal(sampling.popularity_weights(counts, temperature=np.inf), np.ones(3))
    with pytest.raises(InputError, match="temperature"):
        sampling.popularity_weights(counts, temperature=0)
    with pytest.raises(InputError, match="counts"):
        sampling.popularity_weights(np.array([1.0, -1.0]))


def test_sample_negatives_is_one_weighted_choice():
    weights = np.arange(1.0, 9.0)
    exclude = np.array([0, 3])
    drawn = sampling.sample_negatives(np.random.RandomState(7), weights, 4, exclude)
    p = weights.copy()
    p[exclude] = 0
    np.testing.assert_array_equal(drawn, np.random.RandomState(7).choice(8, 4, replace=False, p=p / p.sum()))
    assert len(sampling.sample_negatives(np.random.RandomState(0), weights, 20, exclude)) == 6  # all it can draw
    rng = np.random.RandomState(1)
    assert len(sampling.sample_negatives(rng, weights, 3, np.arange(8))) == 0
    assert rng.random() == np.random.RandomState(1).random()  # nothing to draw: no RNG call


def test_the_draws_are_pinned_with_the_mlp_code_revision():
    # A change that alters these draws must raise tune.REVISIONS["mlp"] (and update them here), so that `tune` refuses
    # the results of the earlier code
    drawn = [sampling.sample_negatives(np.random.RandomState(0), weights, 4, np.array([1])).tolist()
             for weights in (np.ones(8), np.arange(8.0))]
    assert (tune.REVISIONS["mlp"], drawn) == (2, [[7, 3, 2, 4], [6, 4, 5, 7]])


def test_popular_items_are_drawn_more_often():
    weights = sampling.popularity_weights(np.array([1, 10, 1000]))
    rng = np.random.RandomState(0)
    first = [sampling.sample_negatives(rng, weights, 1, np.zeros(0, int))[0] for _ in range(300)]
    assert np.bincount(first, minlength=3)[2] > 250


def _paper_pairs(catalogue, popularity, users, ratio, seed, temperature=1.2):
    """The paper's per-user loop (scripts/generate_train_tabular_pairs.py at the tag paper-reproduction, popularity
    weighted, no excluded candidates): candidates = catalogue minus the user's items, weights exp(log(w + eps) / T)
    over them, one weighted choice without replacement, then the user's pairs shuffled with the same generator."""
    rng = np.random.RandomState(seed)
    out = []
    for user, positives, rated in users:
        pool = [item for item in catalogue if item not in rated]
        n = max(1, math.ceil(len(positives) * ratio))
        weights = np.array([popularity[item] for item in pool], dtype=np.float64)
        weights = np.exp(np.log(weights + 1e-10) / max(temperature, 1e-10))
        negatives = [pool[i] for i in rng.choice(len(pool), size=n, replace=False, p=weights / weights.sum())]
        pairs = list(zip(positives + negatives, [1] * len(positives) + [0] * len(negatives)))
        rng.shuffle(pairs)
        out += [(user, item, label) for item, label in pairs]
    return out


def test_training_pairs_with_shuffle_are_the_papers_draws():
    """With `shuffle`, the sampler gives the paper's pairs row for row (its draws, its order and its
    generator state from one user to the next), on a catalogue with zero and repeated counts."""
    rng = np.random.RandomState(3)
    catalogue = [f"i{k:03d}" for k in range(300)]
    counts = rng.randint(0, 500, size=300)
    counts[:7] = 0
    popularity = dict(zip(catalogue, counts.astype(float)))
    users = []
    for k in range(25):
        chosen = list(rng.choice(catalogue, size=12, replace=False))
        users.append((f"u{k}", chosen[:rng.randint(1, 8)], set(chosen)))   # rated = positives + held-out ones
    expected = _paper_pairs(catalogue, popularity, users, 5, seed=123)
    positives = pd.DataFrame([(u, i) for u, pos, _ in users for i in pos], columns=["user_id", "item_id"])
    excluded = pd.DataFrame([(u, i) for u, _, rated in users for i in sorted(rated)], columns=["user_id", "item_id"])
    kwargs = {"items": pd.Index(catalogue, dtype=object), "weights": sampling.popularity_weights(counts.astype(float)),
              "negatives_per_positive": 5, "users": [u for u, _, _ in users]}
    pairs = sampling.training_pairs(positives, excluded, **kwargs, rng=np.random.RandomState(123), shuffle=True)
    assert list(pairs.itertuples(index=False, name=None)) == expected
    plain = sampling.training_pairs(positives, excluded, **kwargs, rng=np.random.RandomState(123))
    first = users[0][0]
    assert sorted(plain[plain.user_id == first].item_id) == sorted(pairs[pairs.user_id == first].item_id)
    assert list(plain.itertuples(index=False, name=None)) != expected   # no shuffle: the generator drifts


def test_training_pairs_per_user_order_and_exclusions():
    items = pd.Index(list("abcdefgh"))
    positives = pd.DataFrame({"user_id": ["u2", "u1", "u2"], "item_id": ["c", "a", "b"]})
    excluded = pd.DataFrame({"user_id": ["u1"], "item_id": ["d"]})

    def pairs_of(excluded=excluded, ratio=1, users=("u1", "u2"), weights=np.ones(8)):
        return sampling.training_pairs(positives, excluded, items, weights, negatives_per_positive=ratio,
                                       users=list(users), rng=np.random.RandomState(0))

    pairs = pairs_of(ratio=1.5)
    assert pairs.user_id.tolist() == ["u1"] * 3 + ["u2"] * 5
    assert pairs.label.dtype == np.int8
    u1, u2 = pairs[pairs.user_id == "u1"], pairs[pairs.user_id == "u2"]
    assert u1.item_id.tolist()[:1] == ["a"] and u2.item_id.tolist()[:2] == ["c", "b"]
    assert len(u1[u1.label == 0]) == math.ceil(1.5) and len(u2[u2.label == 0]) == 3
    assert set(u1.item_id[u1.label == 0]).isdisjoint({"a", "d"})
    assert set(u2.item_id[u2.label == 0]).isdisjoint({"b", "c"})
    with pytest.raises(InputError, match="user 2 of users .* no positive") as raised:  # positions, not ids
        pairs_of(users=("u1", "u2", "u3"))
    assert "u3" not in str(raised.value)
    with pytest.raises(InputError, match=r"positives: 2 rows for users not in users \(the first: row 0\)") as raised:
        pairs_of(users=("u1",))
    assert "u2" not in str(raised.value)
    other = pd.concat([excluded, pd.DataFrame({"user_id": ["u9"], "item_id": ["e"]})])
    assert pairs_of(other, ratio=1.5).equals(pairs)
    with pytest.raises(InputError, match="unknown item 'z'"):
        pairs_of(excluded.assign(item_id="z"))
    with pytest.raises(InputError, match="one weight per item"):
        pairs_of(weights=np.ones(3))


@pytest.fixture
def tiny(tmp_path):
    """HF test_categorical_mlp's fixture as a dataset directory: 6 items, two users per split, user_order [1, 0]."""
    from textprefbench import datasets

    tables = {("items", "items"): pd.DataFrame({"item_id": list("abcdef"), "rating_count": np.ones(6, np.int32)})}
    for split, users in [("train", ["u1", "u3"]), ("test", ["u2", "u4"])]:
        tables["profiles", split] = pd.DataFrame({"user_id": users, "profile_text": ["x", "y"],
                                                  "tags": [["a"], ["b"]], "writer_model": ["m", "m"]})
        tables["history", split] = pd.DataFrame({"user_id": users, "item_id": ["a", "b"]})
        tables["candidates", split] = pd.DataFrame({"user_id": np.repeat(users, 2), "item_id": list("cdcd"),
                                                    "label": np.array([1, 0, 0, 1], dtype=np.int8)})
    order = {split: np.array([1, 0]) for split in ("train", "test")}
    datasets.write_dataset(tmp_path, "amazon_movies_tv", tables, user_order=order)
    return data.Benchmark(tmp_path)


@pytest.mark.parametrize("split", ["train", "test"])
def test_benchmark_training_pairs(tiny, split, monkeypatch):
    """HF test_training_pairs ported; the test labels are never read."""
    read = tiny.candidates

    def candidates(dataset, which, **kw):
        assert which != "test", "test candidates are read with labels"
        return read(dataset, which, **kw)

    monkeypatch.setattr(tiny, "candidates", candidates)
    pairs = sampling.benchmark_training_pairs(tiny, "amazon_movies_tv", split, negatives_per_positive=1, seed=0)
    expected = ["u3", "u1"] if split == "train" else ["u3", "u1", "u4", "u2"]
    assert pairs.user_id.unique().tolist() == expected
    for user, rows in pairs.groupby("user_id"):
        history = "a" if user in ("u1", "u2") else "b"
        positives = [history]
        if split == "test" and user in ("u1", "u3"):
            positives.append("c" if user == "u1" else "d")
        assert rows.loc[rows.label == 1, "item_id"].tolist() == positives
        negatives = rows.loc[rows.label == 0, "item_id"]
        assert len(positives) == len(negatives) == negatives.nunique()
        assert set(negatives).isdisjoint({history, "c", "d"})


@pytest.mark.benchmark
def test_pairs_equal_categorical_mlp_script(benchmark_root, fake_benchmark, tmp_path):
    code = _hf_baselines.hf_code(benchmark_root)
    bench = data.Benchmark(fake_benchmark)
    jobs = [{"kind": "pairs", "dataset": ds, "split": split, "npp": npp, "seed": seed}
            for ds in bench.datasets for split in ("test", "train") for npp, seed in ((5, 0), (1.5, 3))]
    for job, expected in zip(jobs, _hf_baselines.run(code, fake_benchmark, jobs, tmp_path)):
        ours = sampling.benchmark_training_pairs(bench, job["dataset"], job["split"], job["npp"], job["seed"])
        assert ours.user_id.tolist() == expected["user_id"], job
        assert ours.item_id.tolist() == expected["item_id"], job
        assert ours.label.tolist() == expected["label"], job


def test_random_sampling_is_uniform_with_the_same_draws(tiny, monkeypatch):
    """sampling="random": equal weights, the same generator and call order as the popularity draws."""
    seen = []
    sample = sampling.sample_negatives

    def recorded(rng, weights, n, exclude):
        seen.append(np.array(weights, dtype=float))
        return sample(rng, weights, n, exclude)

    monkeypatch.setattr(sampling, "sample_negatives", recorded)
    popular = sampling.benchmark_training_pairs(tiny, "amazon_movies_tv", "test", 1, seed=0)
    n_popular, seen[:] = len(seen), []
    uniform = sampling.benchmark_training_pairs(tiny, "amazon_movies_tv", "test", 1, seed=0, sampling="random")
    assert len(seen) == n_popular and popular[["user_id", "label"]].equals(uniform[["user_id", "label"]])
    assert all(np.array_equal(p, np.ones_like(p)) for p in seen)  # every item equally likely
    with pytest.raises(InputError, match="unknown sampling"):
        sampling.benchmark_training_pairs(tiny, "amazon_movies_tv", "test", 1, sampling="uniform")
