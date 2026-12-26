"""`llms_for_md.protocol` against the paper's split code at the tag (in a subprocess), on the paper tests' fixtures and
on synthetic databases (duplicate items, discarded texts, missing or tied dates, too few negatives, zero popularity):
split membership, interactions, candidates (also after train caps and without profiles), summaries, appendix
statistics, item texts, profiler inputs and the profiled users are bit-identical (texts up to the empty-reviews line);
the golden of the paper's evaluation test pins the candidate sets and cap sizes."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import equivalence_cases as cases
import numpy as np
import pandas as pd
import pytest

from textprefbench.text import render

try:  # the paper layer, at the repository root: without it (tests run from textprefbench/, an sdist) the `paper`
    # marker skips each test, or fails it when it is required; never at import, which would stop the whole run
    from llms_for_md import protocol, stats
    from llms_for_md.sources import amazon, goodreads
except ImportError:
    pass

pytestmark = [pytest.mark.equivalence, pytest.mark.paper]

TAG_REVIEWS = " | Community User Reviews:"  # starts the reviews of a concise tag text
TAG_NO_REVIEWS = " | Community User Reviews: N/A (no reviews found)."
CAPS = ({"n_train_users": 7}, {"n_train_users": 10_000}, {"n_train_interactions": 60},
        {"n_train_interactions": 150}, {"n_train_interactions": 10**9})

# The old code: build the paper split once per draw (it changes the users in place) and print the outcome as JSON.
OLD = cases.OLD_DATABASE + r'''
def split(**caps):
    s = UserInteractionsEvalDataSplit(db=database(), **spec["split"], **caps)
    s.initialize_users_split()
    return s

def ids(users):
    return [u.get_user_id() for u in users]

def rows(users):
    return {u.get_user_id(): [[i.review_id, i.get_review_text() is not None] for i in u.get_interactions_sorted()]
            for u in users}

def candidates(s, which, profiled=None):
    if profiled is not None:
        for u in (s.test_users_profile_data if which == "test" else s.val_users_profile_data):
            if u.get_user_id() in profiled:
                u.set_text_profile("profile", interactions_used_for_text_profile=[])
    c = spec["candidates"]
    points = s.generate_evaluation_data_points(
        n_users=c["n_users"], shuffle_users=True, label_prevalence=c["prevalence"],
        sampling_strategy="popularity_weighted", popularity_weighted_temperature=c["temperature"],
        filter_users_without_profiles=profiled is not None, eval_split=which)
    return [[p.user_profile.get_user_id(), [i.get_item_id() for i in p.items], [int(x) for x in p.labels]]
            for p in points]

s = split()
from utils.user_profile_generation import maybe_subsample_users
seed = spec["split"]["seed"]
out = {"users": {"pool": ids(s.train_users), "train": ids(s.val_users), "test": ids(s.test_users)},
       "profile_users": {w: ids(maybe_subsample_users(users, spec["n_profile_users"], seed)) for w, users in (
           ("test", s.test_users_profile_data), ("validation", s.val_users_profile_data))},
       "rows": rows(s.db.users),
       "profile": rows(s.val_users_profile_data + s.test_users_profile_data),
       "eval": rows(s.val_users_eval_data + s.test_users_eval_data),
       "summary": s.get_eval_data_split_summary(),
       "appendix": s.get_appendix_statistics(include_dataset=True),
       "item_texts": {i.get_item_id(): i.describe(max_reviews=5) for i in s.db.items},
       "tag_texts": ({i.get_item_id(): i.describe(concise=True, max_reviews=3) for i in s.db.items}
                     if spec["source"] == "amazon" else {}),
       "profiler_inputs": {u.get_user_id(): u.describe(interaction_ids_to_include=[
           i.review_id for i in u.get_interactions_sorted()]) for u in s.val_users_profile_data
           + s.test_users_profile_data},
       "candidates": {w: candidates(split(), w) for w in ("test", "validation")},
       "profiled": {w: candidates(split(), w, set(spec["profiled"][w])) for w in ("test", "validation")},
       "caps": []}
for cap in spec["caps"]:
    s = split(**cap)
    out["caps"].append({"pool": ids(s.train_users), "summary": s.get_eval_data_split_summary(),
                        "candidates": candidates(s, "validation")})
print(json.dumps(out))
'''


def old_outcome(old_code: Path, spec: dict, cwd: Path) -> dict:
    """The outcome of OLD, run by this Python (scripts: the profile scripts' utils package)."""
    return cases.run_old(old_code, OLD, json.dumps(spec), cwd=cwd, paths=("scripts",), timeout=600,
                         python=sys.executable)


def new_outcome(spec: dict) -> dict:
    load = goodreads.load if spec["source"] == "goodreads" else amazon.load
    source = load(spec["db"], spec["category"])
    config = protocol.SplitConfig(**spec["split"])
    draw = protocol.CandidateConfig(n_users=spec["candidates"]["n_users"],  # n_positives: the split's
                                    prevalence=spec["candidates"]["prevalence"],
                                    temperature=spec["candidates"]["temperature"])
    rng = np.random.RandomState(config.seed)
    split = protocol.split_users(source, config, rng)
    after_split = rng.get_state()

    def generator() -> np.random.RandomState:
        fresh = np.random.RandomState()
        fresh.set_state(after_split)
        return fresh

    def rows(frame, users) -> dict:
        texts = protocol.review_texts(frame, source.fields.text)
        by_user = frame.assign(_text=[t is not None for t in texts]).groupby("user_id", sort=False)
        groups = {u: [[r, bool(t)] for r, t in zip(g["review_id"], g["_text"])] for u, g in by_user}
        return {u: groups[u] for u in users}

    def candidates(which: str, rng: np.random.RandomState, profiled=None) -> list:
        frame = protocol.draw_candidates(source, split, "train" if which == "validation" else which, draw, rng,
                                         with_profiles=profiled)
        return [[u, g["item_id"].tolist(), g["label"].tolist()] for u, g in frame.groupby("user_id", sort=False)]

    every = list(dict.fromkeys(split.interactions["user_id"]))
    evaluated = list(split.train) + list(split.test)
    out = {"users": {"pool": list(split.pool), "train": list(split.train), "test": list(split.test)},
           "profile_users": {w: list(protocol.profile_users(split, "train" if w == "validation" else w,
                                                            spec["n_profile_users"], config.seed))
                             for w in ("test", "validation")},
           "rows": rows(split.interactions, every),
           "profile": rows(split.profile, evaluated), "eval": rows(split.eval, evaluated),
           "summary": stats.split_summary(source, split),
           "appendix": stats.appendix_statistics(source, split, include_dataset=True),
           "item_texts": protocol.item_texts(source, split).to_dict(),
           "tag_texts": _tag_texts(source, split) if spec["source"] == "amazon" else {},
           "profiler_inputs": {**protocol.profiler_inputs(source, split, "train"),
                               **protocol.profiler_inputs(source, split, "test")},
           "candidates": {w: candidates(w, generator()) for w in ("test", "validation")},
           "profiled": {w: candidates(w, generator(), spec["profiled"][w]) for w in ("test", "validation")},
           "caps": []}
    for cap in spec["caps"]:
        continued = generator()
        pool = protocol.train_cap(source, split, config, **cap, rng=continued)
        assert pool.equals(protocol.train_cap(source, split, config, **cap)), cap  # the replay draws the same
        out["caps"].append({"pool": list(pool), "summary": stats.split_summary(source, split, pool=pool),
                            "candidates": candidates("validation", continued)})
    return json.loads(json.dumps(out))


def _tag_texts(source, split) -> dict:
    """The text the item tags embed (`render.tag_text`): for Amazon the concise text with three reviews."""
    texts = protocol.item_texts(source, split)
    rendered = protocol._rendered(source, texts.index)
    return {item: render.tag_text(source.source, text, rendered[item].concise) for item, text in texts.items()}


def spec_for(source: str, db: Path, category: str, split: dict, *, temperature: float = 1.2,
             n_users: int | None = 1000) -> dict:
    return {"source": source, "db": str(db), "category": category, "split": split,
            "candidates": {"n_users": n_users, "prevalence": 0.2, "temperature": temperature},
            "caps": list(CAPS), "profiled": {"test": [], "validation": []}, "n_profile_users": 3}


def with_profiled(spec: dict, old: dict) -> dict:
    """The spec with every other user of each split profiled (the rest is dropped before the shuffle)."""
    users = {"test": old["users"]["test"], "validation": old["users"]["train"]}
    return {**spec, "profiled": {w: users[w][::2] for w in users}}


def compare(old_code: Path, spec: dict, tmp_path: Path) -> dict:
    probe = old_outcome(old_code, spec, tmp_path)
    spec = with_profiled(spec, probe)
    old = old_outcome(old_code, spec, tmp_path)
    new = new_outcome(spec)
    assert new["users"] == old["users"]
    assert new["profile_users"] == old["profile_users"]
    assert new["rows"] == old["rows"]
    assert new["profile"] == old["profile"] and new["eval"] == old["eval"]
    assert new["candidates"] == old["candidates"]
    assert new["profiled"] == old["profiled"]
    for i, (n, o) in enumerate(zip(new["caps"], old["caps"], strict=True)):
        assert n["pool"] == o["pool"], spec["caps"][i]
        assert n["candidates"] == o["candidates"], spec["caps"][i]
        assert n["summary"] == o["summary"], spec["caps"][i]
    assert new["summary"] == old["summary"]
    assert new["appendix"] == old["appendix"]
    # Texts: the community reviews shown with each item and the reviews of each profiler input are the same; the
    # rest may differ only by the clean rules and the dropped empty-reviews line (docs/paper_reproduction.md).
    assert {k: reviews_part(v) for k, v in new["item_texts"].items()} == {
        k: reviews_part(v.replace(cases.NO_REVIEWS, "")) for k, v in old["item_texts"].items()}
    assert {k: reviews_part(v) for k, v in new["profiler_inputs"].items()} == {
        k: reviews_part(v) for k, v in old["profiler_inputs"].items()}
    # Amazon tag texts (`describe(concise=True, max_reviews=3)`): the same three reviews, the "N/A" part dropped.
    assert new["tag_texts"].keys() == old["tag_texts"].keys()
    assert {k: v.partition(TAG_REVIEWS)[2] for k, v in new["tag_texts"].items()} == {
        k: v.replace(TAG_NO_REVIEWS, "").partition(TAG_REVIEWS)[2] for k, v in old["tag_texts"].items()}
    assert any(TAG_REVIEWS in v for v in new["tag_texts"].values()) or spec["source"] != "amazon"
    if spec["source"] == "goodreads":  # nothing in the Goodreads fixtures is changed by the clean rules
        assert new["item_texts"] == {k: v.replace(cases.NO_REVIEWS, "") for k, v in old["item_texts"].items()}
        assert new["profiler_inputs"] == old["profiler_inputs"]
    return old


def reviews_part(text: str) -> list[str]:
    """The review lines of an item text (numbered community reviews) or of a profiler input (from "User's" on)."""
    return [line.partition(" | User's ")[2] or line for line in text.splitlines()
            if line.startswith("\t") or " | User's " in line]


# ---------------------------------------------------------------------------------------------------------------
# Fixture databases
# ---------------------------------------------------------------------------------------------------------------

def run_old(old_code: Path, code: str, cwd: Path, *paths: str) -> None:
    cases.run_old(old_code, code, cwd=cwd, paths=paths, timeout=600, python=sys.executable, outcome=False)


@pytest.fixture(scope="module")
def golden_db(old_code: Path, tmp_path_factory) -> Path:
    """The Goodreads fixture DB of the paper's golden test (built by the tag's tests/_goodreads_fixtures.py)."""
    path = tmp_path_factory.mktemp("golden") / "fixture.db"
    code = f"from pathlib import Path; import _goodreads_fixtures as fx; fx.build_fixture_db(Path({str(path)!r}))"
    run_old(old_code, code, path.parent, "tests")
    return path


def ingest_amazon(old_code: Path, data_dir: Path, db: Path) -> Path:
    run_old(old_code, "from pathlib import Path; from ingest_amazon_data import ingest; "
                      f"ingest(Path({str(data_dir)!r}), Path({str(db)!r}))", db.parent, "scripts/tools")
    return db


@pytest.fixture(scope="module")
def amazon_fixture_db(old_code: Path, tmp_path_factory) -> Path:
    """tests/data/amazon (the paper tests' Amazon fixture) ingested by the tag's scripts/tools/ingest_amazon_data.py."""
    return ingest_amazon(old_code, old_code / "tests" / "data" / "amazon",
                         tmp_path_factory.mktemp("amazon_fixture") / "amazon.db")


_TZ = timezone(timedelta(hours=-8))
_BASE = datetime(2014, 3, 1, 9, 0, 0, tzinfo=_TZ)


def write_goodreads_db(path: Path, seed: int, *, zero_popularity: bool = False, n_books: int = 40) -> Path:
    """A Goodreads DB in the paper's layout (category "synth") with the cases the golden fixture lacks: repeated books
    (later, earlier and equal dates), users short of non-review ratings, unrated short interactions, users without
    dates, dates only in date_updated_dt, equal dates, heavy readers (too few negatives), tied or zero popularity."""
    rng = np.random.RandomState(seed)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE books_synth (book_id TEXT, work_id TEXT, title TEXT, description TEXT, "
                 "average_rating REAL, ratings_count INTEGER, text_reviews_count INTEGER, language_code TEXT, "
                 "country_code TEXT, num_pages INTEGER, publication_day TEXT, publication_month TEXT, "
                 "publication_year INTEGER, authors_json TEXT, popular_shelves_json TEXT, similar_books_json TEXT, "
                 "isbn TEXT, isbn13 TEXT, url TEXT, image_url TEXT, format TEXT, series TEXT)")
    conn.execute("CREATE TABLE book_genres_initial (book_id TEXT, genres_json TEXT)")
    conn.execute("CREATE TABLE book_authors (author_id TEXT, name TEXT, average_rating REAL, ratings_count INTEGER)")
    conn.execute("CREATE TABLE reviews_and_interactions_synth (user_id TEXT, book_id TEXT, review_id TEXT, "
                 "is_read INTEGER, rating INTEGER, date_added TEXT, date_updated TEXT, read_at TEXT, started_at TEXT, "
                 "date_added_dt DATETIME, date_updated_dt DATETIME, read_at_dt DATETIME, started_at_dt DATETIME, "
                 "review_text TEXT, n_votes INTEGER, n_comments INTEGER)")
    for k in range(n_books):
        count = 0 if zero_popularity else int(rng.choice([0, 3, 3, 17, 250, 4000]))
        conn.execute("INSERT INTO books_synth VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (str(11 * k + 5), f"w{k}", f"Book {k}", f"About book {k}.", 3.5, count, k % 4, "eng", "US",
                      120 + k, "1", str(1 + k % 12), 1980 + k, json.dumps([{"author_id": f"a{k % 5}", "role": ""}]),
                      "[]", "[]", None, None, None, None, None, None))
        conn.execute("INSERT INTO book_genres_initial VALUES (?, ?)", (str(11 * k + 5), json.dumps({"fiction": 5 + k})))
    for a in range(5):
        conn.execute("INSERT INTO book_authors VALUES (?, ?, ?, ?)", (f"a{a}", f"Writer {a}", 4.0, 10))
    rows = []
    for i in range(70):
        user = hashlib.md5(f"synth-{seed}-{i}".encode()).hexdigest()
        heavy = i % 9 == 0
        n = 36 if heavy else 5 + rng.randint(0, 12)
        books = list(rng.choice(n_books, size=n, replace=False))
        if i % 4 == 1:  # repeated books
            books += list(rng.choice(books, size=2, replace=False))
        dated = i % 11 != 3
        for j, k in enumerate(books):
            day = _BASE + timedelta(days=int(rng.randint(0, 400)), hours=int(rng.randint(0, 3)))
            if i % 7 == 2 and j % 3 == 0:
                day = _BASE  # equal dates
            long = rng.rand() < (0.75 if i % 5 == 0 else 0.35)  # users with many reviews fall short of ratings
            text = f"user {i} wrote a long review of book {k}, number {j}" if long else rng.choice(["ok", "", None])
            rating = int(rng.randint(1, 6)) if long or rng.rand() < 0.8 else 0
            raw = day.strftime("%a %b %d %H:%M:%S %z %Y") if dated else None
            dt = day.strftime("%Y-%m-%d %H:%M:%S %z") if dated else None
            if dated and j % 5 == 4:
                raw = ""  # only date_updated_dt
            rows.append((user, str(11 * k + 5), f"s{seed}-{i:03d}-{j:02d}", 1, rating, raw, raw, raw, raw, dt, dt,
                         dt, dt, text, int(rng.randint(0, 4)), 0))
    conn.executemany(f"INSERT INTO reviews_and_interactions_synth VALUES ({','.join('?' * 16)})", rows)
    conn.commit()
    conn.close()
    return path


def write_amazon_jsonl(directory: Path, seed: int) -> Path:
    """Amazon JSON Lines (category "Synth Goods") with repeated reviews of one product (the loader keeps the
    latest), unverified reviews, products without rating_number, other categories and too few negatives."""
    rng = np.random.RandomState(seed)
    directory.mkdir(parents=True, exist_ok=True)
    products = []
    for k in range(45):
        category = "Synth Goods" if k < 38 else "Other"
        products.append({"main_category": category, "title": f"Product {k}", "average_rating": 4.0,
                         "rating_number": None if k % 6 == 0 else int(rng.choice([2, 2, 40, 900])),
                         "features": [f"feature {k}"], "description": [f"Describes product {k}."],
                         "price": "9.99", "images": [], "videos": [], "store": f"Store {k % 3}",
                         "categories": ["Synth", f"Sub {k % 4}"], "details": {"Brand": f"Brand {k % 3}"},
                         "parent_asin": f"B{k:05d}X", "bought_together": None})
    reviews = []
    for i in range(60):
        user = f"AG{hashlib.md5(f'amz-{seed}-{i}'.encode()).hexdigest()[:20].upper()}"
        n = 30 if i % 10 == 0 else 6 + rng.randint(0, 10)
        for j, k in enumerate(rng.choice(45, size=n, replace=False)):
            stamp = 1_500_000_000_000 + int(rng.randint(0, 10**6)) * 60_000
            long = rng.rand() < (0.8 if i % 4 == 0 else 0.4)
            review = {"rating": float(rng.randint(1, 6)), "title": f"Title {j}",
                      "text": f"customer {i} explains at length why product {k} is what it is" if long else "fine",
                      "images": [], "asin": f"B{k:05d}A", "parent_asin": f"B{k:05d}X", "user_id": user,
                      "timestamp": stamp, "helpful_vote": int(rng.randint(0, 3)), "verified_purchase": j % 13 != 7}
            reviews.append(review)
            if j % 9 == 4:  # a later and an earlier review of the same product
                reviews.append({**review, "timestamp": stamp + 86_400_000, "text": review["text"] + " (update)"})
                reviews.append({**review, "timestamp": stamp - 86_400_000, "rating": 1.0})
    for name, records in (("Synth_Goods.jsonl", reviews), ("meta_Synth_Goods.jsonl", products)):
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return directory


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------

def test_golden_split_and_candidates(old_code: Path, golden_db: Path, tmp_path: Path):
    """The fixture of the paper's golden test: everything equal to the old code, and the golden's candidate sets
    and cap sizes reproduced."""
    spec = spec_for("goodreads", golden_db, "test_genre", cases.GOODREADS_SPLIT)
    old = compare(old_code, spec, tmp_path)
    assert len(old["profile_users"]["test"]) == 3 < len(old["users"]["test"])  # a real subsample
    golden = json.loads((old_code / "tests" / "golden" / "goodreads_eval_default_path.json").read_text())

    def blocks(predictions: dict) -> list:
        out: dict[str, list] = {}
        for user, item, label in zip(predictions["user_id"], predictions["item_id"], predictions["label"]):
            out.setdefault(user, [user, [], []])
            out[user][1].append(str(item))
            out[user][2].append(int(label))
        return list(out.values())

    source = goodreads.load(golden_db, "test_genre")
    config = protocol.SplitConfig(**cases.GOODREADS_SPLIT)
    draw = protocol.CandidateConfig()
    rng = np.random.RandomState(config.seed)
    split = protocol.split_users(source, config, rng)
    capped = protocol.train_cap(source, split, config, n_train_interactions=150, rng=rng)
    validation = protocol.draw_candidates(source, split, "train", draw, rng)
    assert old["candidates"]["test"] == blocks(golden["pop_test_full"]["predictions"])
    for name in ("cf_val_cap150", "cf_val_full"):
        assert blocks(validation.to_dict("list")) == blocks(golden[name]["predictions"]), name
    details = golden["cf_val_cap150"]["eval_stats"]["data_details"]
    counts = split.interactions["user_id"].value_counts()
    assert (len(capped), int(counts[capped].sum())) == (details["n_train_users_actual"],
                                                        details["n_train_interactions_actual"])
    details = golden["cf_test_cap60"]["eval_stats"]["data_details"]
    capped = protocol.train_cap(source, split, config, n_train_interactions=60)
    assert (len(capped), int(counts[capped].sum())) == (details["n_train_users_actual"],
                                                        details["n_train_interactions_actual"])
    # The same candidate sets through build_dataset, with the default candidate config.
    out = protocol.build_dataset(source, "goodreads_fixture", tmp_path / "dataset", split_config=config,
                                 drawn_after_cap={"train": {"n_train_interactions": 150}})
    written = {w: pd.read_parquet(out / f"data/core/goodreads_fixture/candidates/{w}.parquet")
               for w in ("test", "train")}
    assert blocks(written["test"].to_dict("list")) == blocks(golden["pop_test_full"]["predictions"])
    assert blocks(written["train"].to_dict("list")) == blocks(golden["cf_val_cap150"]["predictions"])


def test_amazon_fixture(old_code: Path, amazon_fixture_db: Path, tmp_path: Path):
    """tests/data/amazon, with enough profile reviews required that some users lose review texts."""
    for shortfall in (2, 3):
        split = {**cases.AMAZON_SPLIT, "min_eval_nonreview_ratings": shortfall}
        compare(old_code, spec_for("amazon", amazon_fixture_db, "All Beauty", split), tmp_path)


def _goodreads(seed, **options):
    return lambda old_code, tmp_path: write_goodreads_db(tmp_path / "synth.db", seed, **options)


def _amazon(seed):
    return lambda old_code, tmp_path: ingest_amazon(old_code, write_amazon_jsonl(tmp_path / "jsonl", seed),
                                                    tmp_path / "amazon.db")


GOODREADS = dict(n_test_users=None, min_profile_reviews=2, min_profile_review_len=30)
AMAZON = dict(test_frac=0.2, validation_frac=0.2, n_test_users=None, n_validation_users=None, min_profile_reviews=3,
              min_profile_review_len=40, min_eval_nonreview_ratings=4)


@pytest.mark.parametrize("source, category, write, split, options", [
    *[pytest.param("goodreads", "synth", _goodreads(seed), dict(
        test_frac=0.2, validation_frac=0.25, n_validation_users=9, min_eval_nonreview_ratings=3, seed=100 + seed,
        **GOODREADS), {"n_users": 5 if seed == 2 else 1000}, id=f"goodreads {seed}") for seed in (0, 1, 2)],
    pytest.param("goodreads", "synth", _goodreads(5, zero_popularity=True), dict(
        test_frac=0.3, validation_frac=0.3, n_validation_users=None, min_eval_nonreview_ratings=4, seed=3,
        **GOODREADS), {"temperature": 0.7}, id="goodreads zero popularity"),
    *[pytest.param("amazon", "Synth Goods", _amazon(seed), dict(AMAZON, seed=11 + seed), {}, id=f"amazon {seed}")
      for seed in (0, 1)]])
def test_synthetic(old_code: Path, tmp_path: Path, source, category, write, split, options):
    old = compare(old_code, spec_for(source, write(old_code, tmp_path), category, split, **options), tmp_path)
    assert old["users"]["test"] and old["users"]["train"]


# The tag's sampler of the MLP's training pairs (scripts/generate_train_tabular_pairs.py) on the split of `spec`: one
# run per argv of spec["runs"]; per run the rows [user, item, label] of its pairs, in order.
OLD_PAIRS = cases.OLD_DATABASE + r'''
import pickle
import generate_train_tabular_pairs as tag
tag._construct_eval_data_split = lambda args, params: UserInteractionsEvalDataSplit(db=database(), **spec["split"])
out = {}
for name, argv in spec["runs"].items():
    sys.argv = ["generate_train_tabular_pairs.py", *argv]
    tag.main()
    with open(argv[argv.index("--output-path") + 1], "rb") as file:
        out[name] = [[p.user_profile.get_user_id(), i.get_item_id(), int(label)]
                     for p in pickle.load(file) for i, label in zip(p.items, p.labels)]
print(json.dumps(out))
'''


def test_training_pairs_of_the_tag_sampler(old_code: Path, tmp_path: Path):
    """The MLP's training pairs with the options of the paper's setup (negatives from the catalogue, held-out
    interactions, only interactions excluded, pairs shuffled) are the tag sampler's row for row, for both splits and
    both strategies; each option alone is not."""
    from textprefbench import datasets
    from textprefbench.data import Benchmark
    from textprefbench.models import sampling

    db = write_goodreads_db(tmp_path / "synth.db", 3, n_books=300)  # enough books that no pool runs out
    split = dict(test_frac=0.2, validation_frac=0.25, n_validation_users=9, min_eval_nonreview_ratings=3, seed=123,
                 **GOODREADS)
    source = goodreads.load(db, "synth")
    rng = np.random.RandomState(split["seed"])
    users = protocol.split_users(source, protocol.SplitConfig(**split), rng)
    tables = protocol.dataset_tables(source, users, rng.get_state(), "goodreads_synth")
    tables.update(cases.repo_module("scripts/build_dataset.py", "_tpb_build_dataset").heldout_tables(users, tables))
    profiled = {w: pd.unique(tables["history", w].user_id).tolist() for w in protocol.WHICH}  # in split order
    for which, ids in profiled.items():
        tables["profiles", which] = pd.DataFrame({"user_id": ids, "profile_text": "p", "tags": [["t"]] * len(ids),
                                                  "writer_model": "m"})
    bench = Benchmark(datasets.write_dataset(tmp_path / "D", "goodreads_synth", tables))
    profiles = tmp_path / "profiles.json"
    profiles.write_text(json.dumps({user: {"user_id": user, "text_profile": "p", "tags": ["t"],
                                           "interactions_used_for_text_profile": []}
                                    for ids in profiled.values() for user in ids}))
    common = ["--dataset-type", "goodreads", "--db-path", str(db), "--train-user-profiles-path", str(profiles),
              "--test-user-profiles-path", str(profiles), "--neg-pos-ratio", "5", "--seed", "7"]
    sources = {"train": ["--user-source", "validation", "--no-eval-interactions"],
               "test": ["--user-source", "validation_test"]}
    runs = {(w, ours): [*common, *source, "--sampling-strategy", theirs, "--output-path", f"{tmp_path}/{w}{ours}.pkl"]
            for w, source in sources.items() for ours, theirs in (("popularity", "popularity_weighted"),
                                                                  ("random", "random"))}
    spec = {**spec_for("goodreads", db, "synth", split), "runs": {"/".join(key): argv for key, argv in runs.items()}}
    old = cases.run_old(old_code, OLD_PAIRS, json.dumps(spec), cwd=tmp_path, paths=("scripts",), timeout=600,
                        python=sys.executable)
    for which, strategy in runs:
        def pairs(**options):
            found = sampling.benchmark_training_pairs(bench, "goodreads_synth", which, 5, seed=7, sampling=strategy,
                                                      negatives_from="catalogue", heldout_positives=True, **options)
            return [[str(user), str(item), int(label)] for user, item, label in found.itertuples(index=False)]

        theirs = old[f"{which}/{strategy}"]
        assert len(theirs) > 100
        assert pairs(exclude_from_negatives="interactions", shuffle_pairs=True) == theirs, (which, strategy)
        for options in ({}, {"exclude_from_negatives": "interactions"}, {"shuffle_pairs": True}):
            assert pairs(**options) != theirs, (which, strategy, options)
