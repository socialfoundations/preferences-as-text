"""`llms_for_md.sources.amazon.load` on DuckDB files built by scripts/tools/ingest_amazon_data.py."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import ingest_amazon_data  # noqa: E402
from ingest_amazon_data import _create_tables_if_not_exist, ingest  # noqa: E402
from scripts.tools.ingest_goodreads_data import ingest as ingest_goodreads  # noqa: E402
from textprefbench.errors import InputError, IntegrityError  # noqa: E402
from textprefbench.text.amazon import AmazonMetadataError  # noqa: E402

from _amazon_fixtures import FIXTURE_DIR  # noqa: E402
from _fakes import make_clone  # noqa: E402
from llms_for_md.sources import amazon, local_copy  # noqa: E402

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


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_databases_and_copies_go_only_to_ignored_folders(tmp_path, fixture_db):
    """A source database or its copy holds reviews and source user ids, and so do its side files (DuckDB's WAL until
    a checkpoint): in a clone of the repository, both ingest scripts and `local_copy` refuse a folder git does not
    ignore, whatever the file name, before they write. Elsewhere new folders are 0700 and files 0600, also under umask
    022, and git sees none of them; an interrupted ingest leaves no database, only its folder that only the owner can
    open, with the side files."""
    clone = make_clone(tmp_path / "clone")
    (clone / ".gitignore").write_text("/data/\n*.db\n")
    umask = os.umask(0o022)
    try:
        for name in ("a.duckdb", "a.sqlite", "a.db"):
            for write in (ingest, ingest_goodreads):
                with pytest.raises(InputError, match="not ignored by git"):
                    write(FIXTURE_DIR, clone / "scratch" / name)
        with pytest.raises(InputError, match="not ignored by git"):
            local_copy(fixture_db, clone / "scratch")
        assert not (clone / "scratch").exists()
        ingest(FIXTURE_DIR, clone / "data" / "db" / "amazon.duckdb")
        copy = local_copy(fixture_db, clone / "data" / "tmp")
        killed = ("import os, sys, ingest_amazon_data as m; m._load_products_into_db = lambda con, path: os._exit(9); "
                  "m.ingest(m.Path(sys.argv[1]), m.Path(sys.argv[2]))")  # killed after the reviews are in
        subprocess.run([sys.executable, "-c", killed, str(FIXTURE_DIR), str(clone / "data" / "db" / "killed.db")],
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    finally:
        os.umask(umask)
    (staged,) = (clone / "data" / "db").glob(".killed.db.*")
    assert sorted(path.name for path in staged.iterdir()) == ["killed.db", "killed.db.wal"]
    made = {path: path.stat().st_mode & 0o777 for path in [clone / "data", *(clone / "data").rglob("*")]
            if path.parent != staged}
    assert {clone / "data" / "db" / "amazon.duckdb", staged, copy, copy.with_name(copy.name + ".lock")} == {
        path for path in made if path.parent.name in ("db", "tmp")}
    assert made == {path: 0o700 if path.is_dir() else 0o600 for path in made}
    seen = subprocess.run(["git", "-C", str(clone), "ls-files", "--others", "--exclude-standard"],
                          capture_output=True, text=True, check=True).stdout.split()
    assert seen == [".gitignore", "textprefbench/pyproject.toml"]


def test_ingest_writes_only_new_databases_and_keeps_the_umask(tmp_path, monkeypatch):
    """An existing database is refused, also one with another name (a hard link), which would show what is added; a
    new one is private by its folder, not by the process umask, which threads that write other files share."""
    db = tmp_path / "db" / "amazon.db"
    umasks, load = [], ingest_amazon_data._ingest_pairs

    def ingest_pairs(pairs, path):
        umasks.append(os.umask(0o022))
        os.umask(umasks[-1])
        load(pairs, path)

    monkeypatch.setattr(ingest_amazon_data, "_ingest_pairs", ingest_pairs)
    umask = os.umask(0o022)
    try:
        ingest(FIXTURE_DIR, db)
    finally:
        os.umask(umask)
    assert umasks == [0o022] and stat.S_IMODE(db.stat().st_mode) == 0o600 and list(db.parent.iterdir()) == [db]
    os.link(db, tmp_path / "other.db")
    written = db.read_bytes()
    for write in (ingest, ingest_goodreads):
        with pytest.raises(InputError, match="exists: write the database to a new path"):
            write(FIXTURE_DIR, db)
    assert (tmp_path / "other.db").read_bytes() == written and list(db.parent.iterdir()) == [db]


def test_ingest_publishes_the_database_where_hard_links_fail(tmp_path, monkeypatch):
    """A file system without hard links (EPERM on SMB, exFAT, some FUSE mounts) still gets the built database."""
    def no_link(*args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_link)
    db = tmp_path / "db" / "amazon.db"
    ingest(FIXTURE_DIR, db)
    assert list(db.parent.iterdir()) == [db] and stat.S_IMODE(db.stat().st_mode) == 0o600
    assert duckdb.connect(str(db), read_only=True).execute("SELECT count(*) FROM review").fetchone()[0] > 0
