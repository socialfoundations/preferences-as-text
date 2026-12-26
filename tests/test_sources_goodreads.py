"""`llms_for_md.sources.goodreads.load` on the fixture DB of the golden test (tests/_goodreads_fixtures.py)."""
from __future__ import annotations

import multiprocessing
import os
import sqlite3
import stat
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from textprefbench import fileio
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
    assert stat.S_IMODE(local_copy(db, tmp_path / "tmp").stat().st_mode) == 0o600
    assert len(source.interactions) == len(goodreads.load(db, fx.GENRE).interactions)


def _copy_and_size(args) -> int:
    db, tmp_dir = args
    return local_copy(db, tmp_dir).stat().st_size


def test_local_copy_whole_under_concurrent_copies(tmp_path, db, monkeypatch):
    """Processes copying one database into one directory each get a whole copy; no partial file is left."""
    tmp_dir = tmp_path / "shared"
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        sizes = pool.map(_copy_and_size, [(db, tmp_dir)] * 8)
    assert sizes == [db.stat().st_size] * 8
    monkeypatch.setattr(fileio, "SETTLED_S", 0.0)  # stamp the copy of the database just written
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


def test_local_copy_never_reads_another_database(tmp_path, monkeypatch):
    """Databases of one name and size in other folders, and a source changed since its copy, are each copied anew,
    also when the change keeps the size and modification time; an unchanged source is not copied again."""
    monkeypatch.setattr(fileio, "SETTLED_S", 0.0)  # reuse copies of sources just written
    tmp_dir = tmp_path / "tmp"
    sources = [_marker_db(tmp_path / str(i) / "goodreads.db", i) for i in (1, 2, 3)]
    assert len({p.stat().st_size for p in sources}) == 1
    assert [_marker(local_copy(p, tmp_dir)) for p in sources] == [1, 2, 3]
    copy = local_copy(sources[0], tmp_dir)
    assert local_copy(sources[0], tmp_dir).stat().st_ino == copy.stat().st_ino
    before = sources[0].stat()
    _marker_db(sources[0], 7)  # in place: same size, and the modification time put back
    os.utime(sources[0], ns=(before.st_atime_ns, before.st_mtime_ns))
    assert sources[0].stat().st_size == before.st_size
    assert _marker(local_copy(sources[0], tmp_dir)) == 7
    replacement = _marker_db(tmp_path / "new.db", 8)  # another file renamed over it, with the same timestamps
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, sources[0])
    assert _marker(local_copy(sources[0], tmp_dir)) == 8
    assert [_marker(local_copy(p, tmp_dir)) for p in sources] == [8, 2, 3]


def test_local_copy_refresh(tmp_path, monkeypatch):
    """A copy changed behind the stamp's back is reused unless refreshed; a copy of a source modified within
    SETTLED_S before the copy began is never reused, as its timestamps may not tell versions apart."""
    tmp_dir = tmp_path / "tmp"
    source = _marker_db(tmp_path / "goodreads.db", 1)
    assert _marker(local_copy(source, tmp_dir)) == 1
    copy = _marker_db(local_copy(source, tmp_dir), 2)  # same size; the source was just written: copied again
    assert copy.stat().st_size == source.stat().st_size and _marker(local_copy(source, tmp_dir)) == 1
    monkeypatch.setattr(fileio, "SETTLED_S", 0.0)
    _marker_db(local_copy(source, tmp_dir), 2)
    assert _marker(local_copy(source, tmp_dir)) == 2
    assert _marker(local_copy(source, tmp_dir, refresh=True)) == 1
    assert local_copy(source, tmp_dir) == copy and _marker(copy) == 1
    if os.path.isdir("/proc/self/fd"):  # every copy closes the files it opened
        assert not [fd for fd in os.listdir("/proc/self/fd") if str(tmp_dir) in os.path.realpath(f"/proc/self/fd/{fd}")]


def test_local_copy_of_a_source_changed_at_once_is_not_reused(tmp_path, monkeypatch):
    """A source rewritten in place right after its copy, keeping size and timestamps (as within one tick of a
    file system that counts whole seconds), is copied again once it has settled; a source with a modification time
    set back but a recent change time is not taken as settled."""
    tmp_dir = tmp_path / "tmp"
    source = _marker_db(tmp_path / "goodreads.db", 1)
    assert _marker(local_copy(source, tmp_dir)) == 1  # the source was just written: the copy has no stamp
    before = source.stat()
    _marker_db(source, 2)
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    with monkeypatch.context() as m:
        m.setattr(fileio, "SETTLED_S", 0.0)  # it has settled since
        assert _marker(local_copy(source, tmp_dir)) == 2 and list(tmp_dir.glob("*.source"))
    _marker_db(source, 3)
    os.utime(source, (time.time() - 60,) * 2)
    assert _marker(local_copy(source, tmp_dir)) == 3 and not list(tmp_dir.glob("*.source"))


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
