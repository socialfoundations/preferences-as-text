"""Unit tests of the paper protocol (`llms_for_md.protocol`) and the split statistics (`llms_for_md.stats`) on small
in-memory sources. The equality with the paper's own split code is textprefbench/tests/equivalence/test_protocol.py."""
from __future__ import annotations

import dataclasses
import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from textprefbench.errors import InputError

from llms_for_md import protocol, stats
from llms_for_md.sources import SourceTables

LONG = "a review long enough for a profile"  # 34 characters
DAY = datetime(2015, 1, 1, tzinfo=timezone.utc)
CONFIG = protocol.SplitConfig(test_frac=0.5, validation_frac=0.5, n_test_users=None, n_validation_users=None,
                              min_profile_reviews=2, min_profile_review_len=30, min_eval_nonreview_ratings=2, seed=0)


def interaction(user: str, item: str, n: int, *, text: str | None = None, rating: float = 4.0, day: int | None = None,
                votes: int = 0) -> dict:
    return {"user_id": user, "item_id": item, "review_id": f"{user}-{n:03d}", "rating": rating,
            "review_text": text, "date_updated": pd.NaT if day is None else DAY + timedelta(days=day),
            "n_votes": votes, "n_comments": 0}


def valid_user(user: str, items: list[str], *, n_long: int = 2, start: int = 0) -> list[dict]:
    """A user with `n_long` profile reviews and the rest rated without text."""
    return [interaction(user, item, start + j, text=LONG if j < n_long else None, day=start + j)
            for j, item in enumerate(items)]


def books(n: int, counts=None) -> pd.DataFrame:
    counts = [10 * (k + 1) for k in range(n)] if counts is None else counts
    return pd.DataFrame({"item_id": [f"b{k:02d}" for k in range(n)], "title": [f"Book {k}" for k in range(n)],
                         "authors": [[{"author_id": "a1", "role": ""}] for _ in range(n)],
                         "description": [f"About book {k}." for k in range(n)], "publication_year": 2000,
                         "publication_month": 5, "num_pages": 100, "ratings_count": counts,
                         "text_reviews_count": 1, "genres": [{"fiction": 3} for _ in range(n)]})


def source(rows: list[dict], n_items: int = 20, counts=None) -> SourceTables:
    return SourceTables(source="goodreads", category="test", interactions=pd.DataFrame(rows),
                        items=books(n_items, counts), authors={"a1": "Writer One"})


def items(k0: int, n: int) -> list[str]:
    return [f"b{k:02d}" for k in range(k0, k0 + n)]


@pytest.fixture
def four_users() -> SourceTables:
    rows = []
    for u, k0 in zip("wxyz", (0, 4, 8, 12)):
        rows += valid_user(u, items(k0, 5), start=10 * k0)
    return source(rows)


# --- configuration --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [dict(test_frac=1.5), dict(test_frac=0.6, validation_frac=0.6),
                                    dict(min_profile_reviews=-1), dict(seed=1.5), dict(n_test_users=True),
                                    dict(test_frac=True), dict(validation_frac=False), dict(test_frac=float("nan"))])
def test_split_config_refuses(kwargs):
    with pytest.raises(InputError):
        protocol.SplitConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [dict(prevalence=0.0), dict(prevalence=1.5), dict(temperature=0.0),
                                    dict(n_positives=-1), dict(n_users=2.0), dict(prevalence=True),
                                    dict(temperature=True), dict(prevalence=float("nan"))])
def test_candidate_config_refuses(kwargs):
    with pytest.raises(InputError):
        protocol.CandidateConfig(**kwargs)


def test_defaults_are_the_job_files():
    assert protocol.SplitConfig() == protocol.SplitConfig(0.01, 0.01, 1000, 1000, 5, 500, 10, 123)
    assert protocol.CandidateConfig() == protocol.CandidateConfig(1000, None, 0.2, 1.2)


# --- split ------------------------------------------------------------------------------------------------------

def test_split_fills_test_then_train_in_permutation_order(four_users):
    config = dataclasses.replace(CONFIG, test_frac=0.25, validation_frac=0.5)
    rng = np.random.RandomState(0)
    split = protocol.split_users(four_users, config, rng)
    order = [list("wxyz")[i] for i in np.random.RandomState(0).permutation(4)]
    assert list(split.test) == order[:1]
    assert list(split.train) == sorted(order[1:3])  # source order, not draw order
    assert list(split.pool) == sorted(order[3:])
    # all valid, no discards: the split made exactly one permutation draw
    reference = np.random.RandomState(0)
    reference.permutation(4)
    assert rng.randint(10**9) == reference.randint(10**9)


def test_split_rows(four_users):
    split = protocol.split_users(four_users, CONFIG, np.random.RandomState(0))
    assert split.pool.empty and len(split.train) == len(split.test) == 2
    assert split.interactions.equals(four_users.interactions)  # nothing removed, already by date
    evaluated = split.interactions
    assert split.profile["review_text"].eq(LONG).all() and split.eval["review_text"].isna().all()
    assert len(split.profile) + len(split.eval) == len(evaluated)
    with pytest.raises(InputError, match="unknown split"):
        split.users("validation")


def test_rows_sorted_by_date_missing_first_ties_in_source_order():
    rows = [interaction("u", "b00", 0, day=5), interaction("u", "b01", 1, day=None),
            interaction("u", "b02", 2, day=1), interaction("u", "b03", 3, day=1)]
    split = protocol.split_users(source(rows), CONFIG, np.random.RandomState(0))
    assert split.interactions["review_id"].tolist() == ["u-001", "u-002", "u-003", "u-000"]


def test_checked_user_keeps_latest_of_repeated_items():
    """The paper's dedup: the last row of each item (by date), ordered by date, ties by first appearance."""
    rows = [interaction("u", "b00", 0, day=1), interaction("u", "b01", 1, day=2),
            interaction("u", "b00", 2, day=3), interaction("u", "b02", 3, day=0),
            interaction("v", "b05", 4, day=1), interaction("v", "b06", 5, day=1), interaction("v", "b05", 6, day=1)]
    config = dataclasses.replace(CONFIG, test_frac=1.0, validation_frac=0.0)
    split = protocol.split_users(source(rows), config, np.random.RandomState(0))
    assert split.pool.tolist() == ["u", "v"]  # checked (target never reached), not valid
    by_user = split.interactions.groupby("user_id")["review_id"].agg(list).to_dict()
    assert by_user == {"u": ["u-003", "u-001", "u-002"], "v": ["v-006", "v-005"]}


def test_unchecked_users_keep_repeated_items():
    rows = valid_user("u", items(0, 4)) + valid_user("v", items(4, 4), start=10)
    rows.append(interaction("u", "b03", 50, day=50))
    rows.append(interaction("v", "b07", 51, day=51))
    config = dataclasses.replace(CONFIG, test_frac=0.5, validation_frac=0.0)
    checked = "uv"[np.random.RandomState(0).permutation(2)[0]]
    split = protocol.split_users(source(rows), config, np.random.RandomState(0))
    counts = split.interactions["user_id"].value_counts().to_dict()
    assert split.test.tolist() == [checked]
    assert counts == {checked: 4, ({"u", "v"} - {checked}).pop(): 5}


def test_shortfall_discards_review_texts():
    """Too few non-review ratings: review texts are discarded at random among the sorted review ids."""
    rows = valid_user("u", items(0, 6), n_long=5)  # 5 reviews, 1 non-review rating; 2 needed
    config = dataclasses.replace(CONFIG, test_frac=1.0, validation_frac=0.0)
    rng = np.random.RandomState(4)
    split = protocol.split_users(source(rows), config, rng)
    reference = np.random.RandomState(4)
    reference.permutation(1)
    chosen = sorted(f"u-{j:03d}" for j in range(5))[reference.choice(5, size=1, replace=False)[0]]
    assert split.test.tolist() == ["u"]
    assert split.eval["review_id"].tolist() == sorted([chosen, "u-005"])
    assert split.interactions.set_index("review_id").loc[chosen, "review_text"] is None
    assert len(split.profile) == 4
    assert rng.randint(10**9) == reference.randint(10**9)


def test_unrated_profile_review_is_refused():
    rows = valid_user("u", items(0, 5))
    rows[0]["rating"] = 0
    config = dataclasses.replace(CONFIG, test_frac=1.0, validation_frac=0.0)
    with pytest.raises(InputError, match="no rating"):
        protocol.split_users(source(rows), config, np.random.RandomState(0))


def test_target_sizes_not_reached_logs(caplog):
    rows = valid_user("u", items(0, 5)) + [interaction("v", "b10", 0, day=0)]
    with caplog.at_level("ERROR"):
        split = protocol.split_users(source(rows), CONFIG, np.random.RandomState(0))
    assert "Did not reach target sizes" in caplog.text
    assert split.pool.tolist() == ["v"]


# --- candidates ---------------------------------------------------------------------------------------------------

def split_and_state(src: SourceTables, config: protocol.SplitConfig = CONFIG):
    rng = np.random.RandomState(config.seed)
    split = protocol.split_users(src, config, rng)
    return split, rng.get_state()


def restored(state) -> np.random.RandomState:
    """A generator in state `state`."""
    rng = np.random.RandomState()
    rng.set_state(state)
    return rng


def draw(src, split, state, which="test", **kwargs):
    rng = restored(state)
    config = protocol.CandidateConfig(**{"n_positives": 2, **kwargs.pop("config", {})})
    return protocol.draw_candidates(src, split, which, config, rng, **kwargs)


def test_candidates(four_users):
    split, state = split_and_state(four_users)
    for which in ("train", "test"):
        frame = draw(four_users, split, state, which)
        assert frame.dtypes.to_dict() == {"user_id": object, "item_id": object, "label": np.int8}
        assert set(frame["user_id"]) == set(split.users(which))
        for user, block in frame.groupby("user_id"):
            mine = set(split.interactions.loc[split.interactions["user_id"] == user, "item_id"])
            positives = set(block.loc[block["label"] == 1, "item_id"])
            assert len(block) == math.ceil(2 / 0.2) and block["item_id"].is_unique
            assert positives <= set(split.eval.loc[split.eval["user_id"] == user, "item_id"])
            assert len(positives) == 2 and not set(block.loc[block["label"] == 0, "item_id"]) & mine
    assert draw(four_users, split, state).equals(draw(four_users, split, state))


def test_candidates_positives_default_to_the_split(four_users):
    """The paper drew min_eval_nonreview_ratings positives per user: the default of n_positives."""
    users = split_and_state(four_users)[0].users("test")
    for n in (1, 2):
        config = dataclasses.replace(CONFIG, min_eval_nonreview_ratings=n)
        split, state = split_and_state(four_users, config)
        frame = protocol.draw_candidates(four_users, split, "test", protocol.CandidateConfig(), restored(state))
        assert frame.groupby("user_id")["label"].sum().tolist() == [n] * len(users)
        assert frame.equals(draw(four_users, split, state, config={"n_positives": n}))


def test_candidates_with_profiles_and_n_users(four_users):
    split, state = split_and_state(four_users)
    one = split.test[1]
    assert draw(four_users, split, state, with_profiles=[one])["user_id"].unique().tolist() == [one]
    assert draw(four_users, split, state, config={"n_users": 1})["user_id"].nunique() == 1
    assert draw(four_users, split, state, config={"n_users": 0}).empty
    with pytest.raises(InputError):
        draw(four_users, split, state, with_profiles="u")
    with pytest.raises(InputError):
        draw(four_users, split, state, which="validation")


def test_candidates_too_few_negatives_take_all(caplog):
    rows = valid_user("u", items(0, 5)) + valid_user("v", items(5, 5), start=10)
    src = source(rows, n_items=12)
    config = dataclasses.replace(CONFIG, test_frac=1.0, validation_frac=0.0)
    split, state = split_and_state(src, config)
    with caplog.at_level("ERROR"):
        frame = draw(src, split, state)
    assert "Not enough negative items" in caplog.text
    block = frame[frame["user_id"] == "u"]
    assert sorted(block.loc[block["label"] == 0, "item_id"]) == items(5, 7)


def test_candidates_popularity_weights():
    """Zero popularity everywhere: uniform; one item without popularity among popular ones: almost never drawn."""
    rows = []
    for u in range(4):
        rows += valid_user(f"u{u}", items(0, 4), start=10 * u)
    zero = source(rows, n_items=60, counts=[0] * 60)
    split, state = split_and_state(zero)
    assert len(draw(zero, split, state)) == 2 * 10
    skewed = source(rows, n_items=60, counts=[0] + [10**6] * 59)
    split, state = split_and_state(skewed)
    assert "b00" not in set(draw(skewed, split, state)["item_id"])


# --- caps -----------------------------------------------------------------------------------------------------------

@pytest.fixture
def pooled() -> SourceTables:
    rows = []
    for u in range(12):
        rows += valid_user(f"u{u:02d}", items(u, 2 + u % 4), start=10 * u)
    return source(rows)


def test_train_cap(pooled):
    config = dataclasses.replace(CONFIG, test_frac=0.1, validation_frac=0.1)
    split, _ = split_and_state(pooled, config)
    sample = protocol.train_cap(pooled, split, config, n_train_users=4)
    assert len(sample) == 4 and sample.isin(split.pool).all() and sample.is_monotonic_increasing
    assert protocol.train_cap(pooled, split, config, n_train_users=100).equals(split.pool)
    counts = split.interactions["user_id"].value_counts()
    capped = protocol.train_cap(pooled, split, config, n_train_interactions=15)
    assert counts[capped].sum() >= 15 and capped.isin(split.pool).all()
    assert protocol.train_cap(pooled, split, config, n_train_interactions=10**6).equals(split.pool)
    assert protocol.train_cap(pooled, split, config).equals(split.pool)
    rng = np.random.RandomState(config.seed)
    again = protocol.split_users(pooled, config, rng)
    assert protocol.train_cap(pooled, again, config, n_train_interactions=15, rng=rng).equals(capped)


def test_train_cap_refuses(pooled):
    config = dataclasses.replace(CONFIG, test_frac=0.1, validation_frac=0.1)
    split, _ = split_and_state(pooled, config)
    with pytest.raises(InputError, match="mutually exclusive"):
        protocol.train_cap(pooled, split, config, n_train_users=1, n_train_interactions=1)
    with pytest.raises(InputError):
        protocol.train_cap(pooled, split, config, n_train_users=-1)
    other = protocol.SplitConfig(**{**config.__dict__, "seed": 99})
    with pytest.raises(InputError, match="not made from this source"):
        protocol.train_cap(pooled, split, other, n_train_users=2)


# --- texts ------------------------------------------------------------------------------------------------------------

def test_item_texts_show_the_most_voted_reviews_of_other_users(four_users):
    split, _ = split_and_state(four_users)
    rows = [interaction(f"p{n}", "b19", n, text=f"community review number {n}", day=n, votes=n % 4)
            for n in range(8)]
    rows.append(interaction("p9", "b19", 9, text="too short", day=9, votes=50))
    rows.append(interaction(split.test[0], "b19", 99, text="an evaluated user's own review", day=1, votes=99))
    src = source(four_users.interactions.to_dict("records") + rows)
    split = protocol.split_users(src, CONFIG, np.random.RandomState(CONFIG.seed))
    texts = protocol.item_texts(src, split, items=["b19", "b00"])
    assert texts.index.tolist() == ["b00", "b19"] and texts.name == "text_full"
    shown = [line for line in texts["b19"].splitlines() if line.startswith("\t")]
    assert [line.split(". Review: ")[1].split(" |")[0] for line in shown] == [
        f"community review number {n}" for n in (3, 7, 2, 6, 1)]
    assert "Community User Reviews" not in texts["b00"]
    assert texts["b00"].startswith("- Title: Book 0;\n- Author(s): Writer One;")
    with pytest.raises(InputError):
        protocol.item_texts(src, split, items="b00")


def test_profiler_inputs(four_users):
    split, _ = split_and_state(four_users)
    inputs = protocol.profiler_inputs(four_users, split, "train")
    assert inputs.index.tolist() == split.train.tolist() and inputs.name == "profiler_input"
    first = inputs.iloc[0]
    assert first.startswith("User has read 2 books and gave an average rating of 4.0 (out of 5).")
    assert first.count(f"User's Review: {LONG}") == 2


# --- dataset directory ------------------------------------------------------------------------------------------------

def test_build_dataset(four_users, tmp_path, monkeypatch):
    # pool users: too few profile reviews to be evaluated; q1 has an unrated interaction
    pool_rows = [interaction("q0", "b00", 0, day=1), interaction("q0", "b05", 1, day=2),
                 interaction("q1", "b00", 0, day=1), interaction("q1", "b19", 1, day=2, rating=0.0),
                 interaction("q1", "b05", 2, day=3, text="ok", rating=2.0)]
    src = source(four_users.interactions.to_dict("records") + pool_rows)
    config = dataclasses.replace(CONFIG, test_frac=0.34, validation_frac=0.34)
    out = protocol.build_dataset(src, "goodreads_test", tmp_path / "data", split_config=config)
    manifest = json.loads((out / "MANIFEST.json").read_text())["files"]

    def read(table, split):
        rel = next(p for p, e in manifest.items() if e.get("table") == table and e.get("split") == split)
        return pq.read_table(out / rel).to_pandas()

    split, state = split_and_state(src, config)
    assert list(split.pool) == ["q0", "q1"]
    used = set()
    for which in ("train", "test"):
        candidates = read("candidates", which)
        assert candidates.to_dict("list") == draw(src, split, state, which).to_dict("list")  # n_positives = 2
        profile = read("profile_interactions", which)
        assert profile["position"].tolist() == [0, 1] * len(split.users(which))
        assert read("history", which)["item_id"].tolist() == profile["item_id"].tolist()
        assert read("profiler_inputs", which)["user_id"].tolist() == split.users(which).tolist()
        used |= set(candidates["item_id"]) | set(profile["item_id"])
    items = read("items", "items")
    assert items["item_id"].tolist() == sorted(used) and str(items["rating_count"].dtype) == "int32"
    rated = {"b00": 2, "b05": 2}  # rated pool interactions; b19's is unrated
    assert items["rating_count"].tolist() == [rated.get(i, 0) for i in items["item_id"]]
    assert read("item_text", "items")["item_id"].tolist() == items["item_id"].tolist()
    catalogue = read("catalogue", "items")
    assert catalogue["item_id"].tolist() == src.items["item_id"].tolist()
    assert catalogue["popularity"].tolist() == [10 * (k + 1) for k in range(20)]
    assert len(read("interactions", "pool")) == len(pool_rows)

    def no_split(*args, **kwargs):
        raise AssertionError("split_users ran before the arguments were checked")

    monkeypatch.setattr(protocol, "split_users", no_split)  # the arguments are refused before the split
    with pytest.raises(InputError, match="not a goodreads dataset"):
        protocol.build_dataset(four_users, "amazon_test", tmp_path / "other")
    with pytest.raises(InputError, match="drawn_after_cap names unknown splits validation"):
        protocol.build_dataset(src, "goodreads_test", tmp_path / "other", drawn_after_cap={"validation": {}})
    with pytest.raises(InputError, match="with_profiles names unknown splits validation"):  # the paper's name
        protocol.build_dataset(src, "goodreads_test", tmp_path / "other", with_profiles={"validation": ["w"]})
    with pytest.raises(InputError, match="with_profiles must map split names"):
        protocol.build_dataset(src, "goodreads_test", tmp_path / "other", with_profiles=["w", "x"])
    for cap in ({"n_train_user": 3}, 3):  # a typo, a bare count
        with pytest.raises(InputError, match="must map n_train_users or n_train_interactions"):
            protocol.build_dataset(src, "goodreads_test", tmp_path / "other", drawn_after_cap={"train": cap})
    with pytest.raises(InputError, match="n_profile_users"):
        protocol.build_dataset(src, "goodreads_test", tmp_path / "other", n_profile_users=-1)
    assert not (tmp_path / "other").exists()


def test_build_dataset_users_with_candidates(four_users, tmp_path):
    """With fewer users drawn than the split holds, the candidate, history and profile tables cover the drawn users
    only; the profiler inputs cover the users the paper profiled."""
    split, _ = split_and_state(four_users)
    out = protocol.build_dataset(four_users, "goodreads_test", tmp_path / "data", split_config=CONFIG,
                                 candidate_config=protocol.CandidateConfig(n_users=1))
    root = out / "data/core/goodreads_test"
    used = set()
    for which in ("train", "test"):
        drawn = pq.read_table(root / f"candidates/{which}.parquet").to_pandas()
        users = drawn["user_id"].unique().tolist()
        assert len(users) == 1
        history = pq.read_table(root / f"history/{which}.parquet").to_pandas()
        assert set(history["user_id"]) == set(users)
        assert set(pq.read_table(root / f"profile_interactions/{which}.parquet").to_pandas()["user_id"]) == set(users)
        inputs = pq.read_table(out / f"data/review_text/goodreads_test/profiler_inputs/{which}.parquet").to_pandas()
        assert inputs["user_id"].tolist() == split.users(which).tolist()  # the profiled users: all of the split
        used |= set(drawn["item_id"]) | set(history["item_id"])
    assert set(pq.read_table(root / "items/items.parquet").to_pandas()["item_id"]) == used


@pytest.fixture
def sixteen() -> SourceTables:
    rows = []
    for u in range(16):
        rows += valid_user(f"v{u:02d}", items(u % 15, 5), start=10 * u)
    return source(rows)


def test_profile_users(sixteen):
    """The paper's profile subsample: RandomState(seed).choice over the split's users, independent of candidates."""
    split, _ = split_and_state(sixteen)
    for which in ("train", "test"):
        users = split.users(which)
        assert len(users) > 3
        sampled = protocol.profile_users(split, which, 3, seed=123)
        expected = np.random.RandomState(123).choice(np.asarray(users, dtype=object), size=3, replace=False)
        assert sampled.tolist() == expected.tolist()
        for n in (None, len(users), len(users) + 5):
            assert protocol.profile_users(split, which, n, seed=123).equals(users)
    with pytest.raises(InputError):
        protocol.profile_users(split, "test", -1, seed=123)
    with pytest.raises(InputError):
        protocol.profile_users(split, "validation", 3, seed=123)


def test_build_dataset_profiler_inputs_of_the_profiled_users(sixteen, tmp_path):
    """More split users than the paper profiled: the profiler inputs are those of the paper's profile subsample (not
    of the candidate draw), the same with or without with_profiles, so a rebuild with the profiles it produced draws
    the paper's candidates."""
    config = CONFIG
    split, state = split_and_state(sixteen, config)
    candidates = protocol.CandidateConfig(n_users=2)
    first = protocol.build_dataset(sixteen, "goodreads_test", tmp_path / "a", split_config=config,
                                   candidate_config=candidates, n_profile_users=3)
    profiled = {w: protocol.profile_users(split, w, 3, config.seed) for w in ("train", "test")}
    again = protocol.build_dataset(sixteen, "goodreads_test", tmp_path / "b", split_config=config,
                                   candidate_config=candidates, n_profile_users=3, with_profiles=profiled)
    for which in ("train", "test"):
        assert len(split.users(which)) > 3
        inputs = [pq.read_table(out / f"data/review_text/goodreads_test/profiler_inputs/{which}.parquet").to_pandas()
                  for out in (first, again)]
        users = split.users(which)
        assert inputs[0]["user_id"].tolist() == users[users.isin(profiled[which])].tolist()
        assert inputs[0].equals(inputs[1])
        drawn = pq.read_table(again / f"data/core/goodreads_test/candidates/{which}.parquet").to_pandas()
        assert drawn.to_dict("list") == draw(sixteen, split, state, which, with_profiles=profiled[which],
                                             config={"n_positives": None, "n_users": 2}).to_dict("list")
        assert set(drawn["user_id"]) <= set(profiled[which])


def test_pool_rating_counts_count_users():
    """A pool user who rated an item twice (pool users keep their repeated items) counts once; unrated rows not."""
    pool = pd.DataFrame({"user_id": ["p", "p", "q", "r", "s"], "item_id": ["b1", "b1", "b1", "b1", "b2"],
                         "rating": [4.0, 5.0, 3.0, 0.0, np.nan]})
    counts = protocol.pool_rating_counts(pool, pd.Series(["b2", "b1", "b9"]))
    assert counts.tolist() == [0, 2, 0] and counts.dtype == np.int32


def test_build_dataset_drawn_after_cap(pooled, tmp_path):
    """Candidates of a split whose eval points a capped job wrote: the cap draw comes first."""
    config = dataclasses.replace(CONFIG, test_frac=0.25, validation_frac=0.25, min_eval_nonreview_ratings=1)
    cap = {"n_train_interactions": 9}
    out = protocol.build_dataset(pooled, "goodreads_test", tmp_path / "data", split_config=config,
                                 drawn_after_cap={"train": cap})
    rng = np.random.RandomState(config.seed)
    split = protocol.split_users(pooled, config, rng)
    after_split = rng.get_state()
    protocol.train_cap(pooled, split, config, **cap, rng=rng)
    expected = protocol.draw_candidates(pooled, split, "train", protocol.CandidateConfig(), rng)
    written = pq.read_table(out / "data/core/goodreads_test/candidates/train.parquet").to_pandas()
    assert written.to_dict("list") == expected.to_dict("list")
    assert not expected.equals(protocol.draw_candidates(pooled, split, "train", protocol.CandidateConfig(),
                                                        restored(after_split)))
    test = protocol.draw_candidates(pooled, split, "test", protocol.CandidateConfig(), restored(after_split))
    written = pq.read_table(out / "data/core/goodreads_test/candidates/test.parquet").to_pandas()
    assert written.to_dict("list") == test.to_dict("list")


# --- statistics -------------------------------------------------------------------------------------------------------

def test_split_summary_and_appendix(pooled):
    config = dataclasses.replace(CONFIG, test_frac=0.25, validation_frac=0.25)
    split, _ = split_and_state(pooled, config)
    summary = stats.split_summary(pooled, split)
    assert summary["dataset"]["interactions_total"] == len(pooled.interactions)
    users = summary["eval_split"]["users"]
    assert users["total"] == 12 and users["test"]["count"] == len(split.test) == 3
    assert summary["eval_split"]["splits"]["train"]["users"] == len(split.pool)
    capped = protocol.train_cap(pooled, split, config, n_train_users=2)
    assert stats.split_summary(pooled, split, pool=capped)["eval_split"]["splits"]["train"]["users"] == 2
    appendix = stats.appendix_statistics(pooled, split, include_dataset=True)
    assert set(appendix) == {"criteria", "splits", "profile_eval", "dataset"}
    test_profile = appendix["profile_eval"]["test"]["profile"]
    assert test_profile["reviews_total"] == test_profile["reviews_min_len_total"] == 2 * len(split.test)
    assert appendix["dataset"]["interactions_per_user"]["n"] == 12


def test_summarize_distribution():
    assert stats.summarize_distribution([])["mean"] is None
    out = stats.summarize_distribution([1, 1, 1], n_bins=2)
    assert out["histogram"]["bin_edges"] == [1.0, 1.5, 2.0] and out["histogram"]["counts"] == [3, 0]
    assert stats.summarize_distribution(range(101))["histogram"]["n_overflow"] == 1
