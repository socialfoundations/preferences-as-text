"""`llms_for_md.sources.amazon.load` on DuckDB files built by scripts/tools/ingest_amazon_data.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

from ingest_amazon_data import _create_tables_if_not_exist, ingest  # noqa: E402
from textprefbench.errors import InputError, IntegrityError  # noqa: E402
from textprefbench.text.amazon import AmazonMetadataError  # noqa: E402

from llms_for_md.sources import amazon, local_copy  # noqa: E402

FIXTURE_DIR = Path(__file__).parent / "data" / "amazon"
PRODUCT = ("INSERT INTO product (parent_asin, title, main_category, rating_number, features, description, categories, "
           "details) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
REVIEW = ("INSERT INTO review (user_id, parent_asin, rating, text, title, timestamp, helpful_vote, verified_purchase) "
          "VALUES (?, ?, ?, ?, ?, ?, ?, ?)")


@pytest.fixture(scope="module")
def fixture_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("amazon") / "amazon.db"
    ingest(FIXTURE_DIR, path)
    return path


def small_db(path: Path, features: str = '["a feature"]') -> Path:
    con = duckdb.connect(str(path))
    _create_tables_if_not_exist(con)
    for asin, category, count in (("P2", "Toys & Games", 5), ("P1", "Toys & Games", None), ("P3", "Other", 9)):
        con.execute(PRODUCT, [asin, f"Toy {asin}", category, count, features, '["About it."]', '["Toys"]',
                              '{"Brand": "Acme"}'])
    rows = [("u2", "P1", 4.0, "first", "t", "2020-01-02 10:00:00", 1, True),
            ("u1", "P2", 5.0, "older", "t", "2020-01-01 10:00:00", 0, True),
            ("u1", "P2", 3.0, "newer", "t", "2020-03-01 10:00:00", None, True),
            ("u1", "P1", 2.0, "not verified", "t", "2020-01-05 10:00:00", 0, False),
            ("u1", "P3", 2.0, "other category", "t", "2020-01-05 10:00:00", 0, True)]
    for row in rows:
        con.execute(REVIEW, list(row))
    con.close()
    return path


def test_load_fixture(fixture_db):
    source = amazon.load(fixture_db, "All Beauty")
    reviews = [json.loads(line) for line in (FIXTURE_DIR / "All_Beauty.jsonl").read_text().splitlines()]
    products = [json.loads(line) for line in (FIXTURE_DIR / "meta_All_Beauty.jsonl").read_text().splitlines()]
    inter, items = source.interactions, source.items
    assert len(inter) == sum(r["verified_purchase"] for r in reviews) and len(items) == len(products)
    assert items["item_id"].tolist() == sorted(p["parent_asin"] for p in products)
    assert (inter["review_id"] == inter["user_id"] + "_" + inter["item_id"]).all()
    assert inter["user_id"].tolist() == sorted(inter["user_id"])
    for name in ("features", "description", "categories"):
        assert items[name].map(lambda v: isinstance(v, list) and all(isinstance(e, str) for e in v)).all()
    assert items["details"].map(lambda v: isinstance(v, dict)).all()
    assert amazon.load(fixture_db, "all_beauty").interactions.equals(inter)  # case and "_" as " "


def test_latest_verified_reviews_of_the_category(tmp_path):
    source = amazon.load(small_db(tmp_path / "small.db"), "Toys & Games")
    inter = source.interactions
    assert inter[["user_id", "item_id", "text"]].values.tolist() == [["u1", "P2", "newer"], ["u2", "P1", "first"]]
    assert inter["helpful_vote"].tolist() == [0, 1] and inter["review_id"].tolist() == ["u1_P2", "u2_P1"]
    assert source.items["item_id"].tolist() == ["P1", "P2"]
    assert source.popularity().tolist() == [0.0, 5.0]  # a missing rating_number counts 0, as in the paper


@pytest.mark.parametrize("reverse", [False, True])
def test_reviews_at_the_same_timestamp_keep_one_in_every_order(tmp_path, reverse):
    # Two reviews of one product by one user at one timestamp (2 such pairs in Movies & TV): DuckDB's sort left
    # them in a run-dependent order. The order is total: the review with the most helpful votes is kept, whatever
    # the insertion order; equal votes fall back to rating, title, text.
    path = tmp_path / f"ties{int(reverse)}.db"
    con = duckdb.connect(str(path))
    _create_tables_if_not_exist(con)
    con.execute(PRODUCT, ["P1", "Toy", "Toys & Games", 5, "[]", "[]", "[]", "{}"])
    rows = [("u1", "P1", 4.0, "same", "t", "2020-01-02 10:00:00", 3, True),
            ("u1", "P1", 4.0, "same", "t", "2020-01-02 10:00:00", None, True),
            ("u1", "P1", 4.0, "same", "t", "2020-01-02 10:00:00", 7, True),
            ("u1", "P1", 1.0, "older", "t", "2020-01-01 10:00:00", 9, True),
            ("u2", "P1", 2.0, "b", "t", "2020-01-02 10:00:00", 0, True),
            ("u2", "P1", 5.0, "a", "t", "2020-01-02 10:00:00", 0, True)]
    for row in reversed(rows) if reverse else rows:
        con.execute(REVIEW, list(row))
    con.close()
    inter = amazon.load(path, "Toys & Games").interactions
    kept = inter[["user_id", "helpful_vote", "rating", "text"]].values.tolist()
    assert kept == [["u1", 7, 4.0, "same"], ["u2", 0, 5.0, "a"]]


def test_refuses(tmp_path, fixture_db):
    with pytest.raises(InputError, match="no product"):
        amazon.load(fixture_db, "Movies & TV")
    with pytest.raises(InputError, match="invalid Amazon category"):
        amazon.load(fixture_db, " ")
    with pytest.raises(AmazonMetadataError):
        amazon.load(small_db(tmp_path / "object.db", features='{"not": "a list"}'), "Toys & Games")
    split = json.dumps(list('["a"]'))
    with pytest.raises(IntegrityError, match="split into characters"):
        amazon.load(small_db(tmp_path / "split.db", features=split), "Toys & Games")


def test_tmp_dir_copy(tmp_path, fixture_db):
    source = amazon.load(fixture_db, "All Beauty", tmp_dir=tmp_path / "tmp")
    copy = local_copy(fixture_db, tmp_path / "tmp")
    assert copy.parent == tmp_path / "tmp" and copy.read_bytes() == fixture_db.read_bytes() and len(source.items) > 0
