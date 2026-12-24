"""`llms_for_md.sources.goodreads.load` on the fixture DB of the golden test (tests/_goodreads_fixtures.py)."""
from __future__ import annotations

import multiprocessing
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from textprefbench.errors import InputError
from textprefbench.text.render import REVIEW_COLUMNS

import _goodreads_fixtures as fx
from llms_for_md.sources import FIELDS, SourceTables, goodreads, local_copy


@pytest.fixture(scope="module")
def db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("goodreads") / "fixture.db"
    fx.build_fixture_db(path)
    return path


def test_load(db):
    source = goodreads.load(db, fx.GENRE)
    assert source.source == "goodreads" and source.category == fx.GENRE
    inter, items = source.interactions, source.items
    assert len(inter) == sum(6 + i % 9 for i in range(fx.N_USERS))
    assert {"user_id", "item_id", "review_id", "rating", "review_text", "date_updated", "n_votes"} <= set(inter)
    assert "book_id" not in inter and "book_id" not in items
    assert list(inter[["user_id", "item_id"]].itertuples(index=False)) == sorted(
        inter[["user_id", "item_id"]].itertuples(index=False))
    assert items["item_id"].tolist() == sorted(items["item_id"]) and len(items) == fx.N_BOOKS_READ
    assert set(inter["item_id"]) == set(items["item_id"])
    assert str(inter["date_updated"].dtype).endswith("UTC]") and inter["date_updated"].notna().all()
    assert inter["review_text"].map(lambda v: v is None or isinstance(v, str)).all()
    with sqlite3.connect(db) as conn:
        query = f"SELECT date_updated FROM {fx.INTERACTIONS_TABLE} WHERE review_id = 'r000-00'"
        (raw,) = conn.execute(query).fetchone()
    parsed = inter.set_index("review_id").loc["r000-00", "date_updated"]
    assert parsed == pd.Timestamp(datetime.strptime(raw, "%a %b %d %H:%M:%S %z %Y"))
    book = items.iloc[0]
    assert book["authors"] == [{"author_id": book["authors"][0]["author_id"], "role": ""}]
    assert book["genres"] == {"history, historical fiction, biography": 10 + int(book["title"].split()[-1])}
    assert source.authors["a0"] == "Author 0"
    assert (source.popularity() == items["ratings_count"].to_numpy(dtype=float)).all()


def test_dates_fall_back_to_the_dt_field(tmp_path, db):
    copy = tmp_path / "copy.db"
    copy.write_bytes(db.read_bytes())
    with sqlite3.connect(copy) as conn:
        conn.execute(f"UPDATE {fx.INTERACTIONS_TABLE} SET date_updated = '' WHERE review_id = 'r000-00'")
        conn.execute(f"UPDATE {fx.INTERACTIONS_TABLE} SET date_updated = NULL, date_updated_dt = NULL "
                     "WHERE review_id = 'r000-01'")
    inter = goodreads.load(copy, fx.GENRE).interactions.set_index("review_id")
    reference = goodreads.load(db, fx.GENRE).interactions.set_index("review_id")
    assert inter.loc["r000-00", "date_updated"] == reference.loc["r000-00", "date_updated"]
    assert pd.isna(inter.loc["r000-01", "date_updated"])


def test_tmp_dir_copy(tmp_path, db):
    source = goodreads.load(db, fx.GENRE, tmp_dir=tmp_path / "tmp")
    assert local_copy(db, tmp_path / "tmp").parent == tmp_path / "tmp"
    assert local_copy(db, tmp_path / "tmp").stat().st_size == db.stat().st_size
    assert len(source.interactions) == len(goodreads.load(db, fx.GENRE).interactions)


def _copy_and_size(args) -> int:
    db, tmp_dir = args
    return local_copy(db, tmp_dir).stat().st_size


def test_local_copy_whole_under_concurrent_copies(tmp_path, db):
    """Processes copying one database into one directory each get a whole copy; no partial file is left."""
    tmp_dir = tmp_path / "shared"
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        sizes = pool.map(_copy_and_size, [(db, tmp_dir)] * 8)
    assert sizes == [db.stat().st_size] * 8
    copy = local_copy(db, tmp_dir)
    assert sorted(p.name for p in tmp_dir.iterdir()) == sorted([copy.name, copy.name + ".lock", copy.name + ".source"])
    assert copy.read_bytes() == db.read_bytes()
    copy.write_bytes(b"short")  # a copy of another size is made again
    assert local_copy(db, tmp_dir).stat().st_size == db.stat().st_size
    assert local_copy(db, None) == db and local_copy(db, db.parent) == db


def _marker_db(path: Path, marker: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS marker (n INTEGER)")
        conn.execute("DELETE FROM marker")
        conn.execute("INSERT INTO marker VALUES (?)", (marker,))
    conn.close()
    return path


def _marker(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        (marker,), = conn.execute("SELECT n FROM marker")
    conn.close()
    return marker


def test_local_copy_never_reads_another_database(tmp_path):
    """Databases of one name and size in other folders, and a source changed since its copy, are each copied anew."""
    tmp_dir = tmp_path / "tmp"
    sources = [_marker_db(tmp_path / str(i) / "goodreads.db", i) for i in (1, 2, 3)]
    assert len({p.stat().st_size for p in sources}) == 1
    assert [_marker(local_copy(p, tmp_dir)) for p in sources] == [1, 2, 3]
    changed = _marker_db(sources[0], 7)
    os.utime(changed, ns=(changed.stat().st_atime_ns, changed.stat().st_mtime_ns + 10**9))
    assert _marker(local_copy(changed, tmp_dir)) == 7
    assert [_marker(local_copy(p, tmp_dir)) for p in sources] == [7, 2, 3]


@pytest.mark.parametrize("category, match", [("no_such_genre", "has no table"), ("x; DROP TABLE y", "invalid")])
def test_refuses(db, category, match):
    with pytest.raises(InputError, match=match):
        goodreads.load(db, category)


def test_missing_file(tmp_path):
    with pytest.raises(InputError, match="not a database file"):
        goodreads.load(tmp_path / "missing.db", fx.GENRE)


def test_source_tables_validation(db):
    source = goodreads.load(db, fx.GENRE)
    inter, items = source.interactions, source.items
    with pytest.raises(InputError, match="unknown source"):
        SourceTables("yelp", "x", inter, items)
    for column in ("review_text", "date_updated", "n_votes"):
        with pytest.raises(InputError, match="no column"):
            SourceTables("goodreads", "x", inter.drop(columns=column), items)
    with pytest.raises(InputError, match="repeat a review_id"):
        SourceTables("goodreads", "x", pd.concat([inter, inter.iloc[:1]]), items)
    with pytest.raises(InputError, match="missing from the catalogue"):
        SourceTables("goodreads", "x", inter, items.iloc[1:])
    with pytest.raises(InputError, match="one row per item_id"):
        SourceTables("goodreads", "x", inter, pd.concat([items, items.iloc[:1]]))
    negative = items.assign(ratings_count=-1)
    with pytest.raises(InputError, match="negative"):
        SourceTables("goodreads", "x", inter, negative).popularity()
    fallback = items.assign(ratings_count=[None] + [5] * (len(items) - 1), text_reviews_count=7)
    assert SourceTables("goodreads", "x", inter, fallback).popularity()[:2].tolist() == [7.0, 5.0]
    assert FIELDS["goodreads"].discard == ("review_text",)
    for name, fields in FIELDS.items():  # the review fields are the renderer's
        assert (fields.text, fields.date, fields.votes) == REVIEW_COLUMNS[name]
