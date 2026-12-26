"""Tiny Goodreads fixture DB for end-to-end tests of the paper's entry points: the tables that
``llms_for_md.sources.goodreads.load`` reads, the same in every session (fixed seeds), and the fixture's split
(`SplitConfig` arguments) and CF settings."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

GENRE = "test_genre"
DATASET = f"goodreads_{GENRE}"
INTERACTIONS_TABLE = f"reviews_and_interactions_{GENRE}"
BOOKS_TABLE = f"books_{GENRE}"

N_BOOKS = 90            # rows of books_<g>
N_BOOKS_READ = 70       # the first 70 books can have interactions
N_USERS = 50

# Split and CF settings small enough for the fixture.
SPLIT: dict[str, Any] = dict(test_frac=0.1, validation_frac=0.1, n_test_users=4, n_validation_users=4,
                             min_profile_reviews=2, min_profile_review_len=20, min_eval_nonreview_ratings=3, seed=123)
CF_PARAMS: dict[str, Any] = {"factors": 4, "regularization": 0.01, "iterations": 5, "alpha": 2.0}
# The tags of the fake profiles and item tags.
VOCABULARY = ("adventure", "history", "mystery", "poetry", "romance", "science")


def split_args() -> list[str]:
    """SPLIT as the split flags of scripts/build_dataset.py."""
    return [arg for key, value in SPLIT.items() for arg in (f"--{key.replace('_', '-')}", str(value))]


def build_dataset_dir(db: Path, out: Path, *extra: str) -> int:
    """scripts/build_dataset.py on the fixture DB `db` with the fixture's split, plus the flags `extra`."""
    import build_dataset   # scripts/ is on sys.path in pytest only, not when the golden test runs as a script

    return build_dataset.main(["--db-path", str(db), "--category", GENRE, "--dataset", DATASET, "--out", str(out),
                               *split_args(), "--log-level", "WARNING", *extra])


_TZ = timezone(timedelta(hours=-7))
_BASE_DATE = datetime(2012, 1, 1, 10, 0, 0, tzinfo=_TZ)

INTERACTION_COLUMNS = [
    "user_id", "book_id", "review_id", "is_read", "rating",
    "date_added", "date_updated", "read_at", "started_at",
    "date_added_dt", "date_updated_dt", "read_at_dt", "started_at_dt",
    "review_text", "n_votes", "n_comments",
]


def user_id(i: int) -> str:
    """32-hex user id (like the dump's), in a non-sequential sort order."""
    return hashlib.md5(f"user-{i}".encode()).hexdigest()


def book_id(k: int) -> str:
    """Numeric book ids of varying length, so string order != numeric order."""
    return str(7 * k * k + 3)


def _raw_date(dt: datetime | None) -> str | None:
    return dt.strftime("%a %b %d %H:%M:%S %z %Y") if dt is not None else None


def _dt_date(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    s = dt.strftime("%Y-%m-%d %H:%M:%S %z")
    return s[:-2] + ":" + s[-2:]


def _date_fields(added: datetime, updated: datetime, read_at: datetime | None,
                 started_at: datetime | None) -> dict[str, str | None]:
    return {
        "date_added": _raw_date(added), "date_updated": _raw_date(updated),
        "read_at": _raw_date(read_at), "started_at": _raw_date(started_at),
        "date_added_dt": _dt_date(added), "date_updated_dt": _dt_date(updated),
        "read_at_dt": _dt_date(read_at), "started_at_dt": _dt_date(started_at),
    }


def _interaction_rows(rng: np.random.RandomState) -> list[dict[str, Any]]:
    rows = []
    for i in range(N_USERS):
        n = 6 + (i % 9)
        books = rng.choice(N_BOOKS_READ, size=n, replace=False)
        for j, k in enumerate(books):
            added = _BASE_DATE + timedelta(days=37 * i + 3 * j, hours=j)
            started = added + timedelta(days=1)
            read_at = started + timedelta(days=2 + (j % 4))
            updated = read_at + timedelta(hours=5 + j)
            if j < 3:
                text = f"A long review by user {i} about book {int(k)}: " + "insightful prose " * 3
            elif j % 2 == 0:
                text = "ok"
            else:
                text = None
            rows.append({
                "user_id": user_id(i), "book_id": book_id(int(k)), "review_id": f"r{i:03d}-{j:02d}",
                "is_read": 1, "rating": int(1 + (i + j) % 5),
                **_date_fields(added, updated, read_at, started),
                "review_text": text, "n_votes": int((i * j) % 7), "n_comments": int(j % 3),
            })
    return rows


def build_fixture_db(db_path: Path) -> dict[str, Any]:
    """Create the fixture SQLite DB at ``db_path``; return a small summary."""
    rows = _interaction_rows(np.random.RandomState(20261103))

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(f"""CREATE TABLE {BOOKS_TABLE} (
        book_id TEXT, work_id TEXT, title TEXT, description TEXT, average_rating REAL,
        ratings_count INTEGER, text_reviews_count INTEGER, language_code TEXT, country_code TEXT,
        num_pages INTEGER, publication_day TEXT, publication_month TEXT, publication_year INTEGER,
        authors_json TEXT, popular_shelves_json TEXT, similar_books_json TEXT, isbn TEXT, isbn13 TEXT,
        url TEXT, image_url TEXT, format TEXT, series TEXT)""")
    cur.execute("CREATE TABLE book_genres_initial (book_id TEXT, genres_json TEXT)")
    cur.execute("CREATE TABLE book_authors (author_id TEXT, name TEXT, average_rating REAL, ratings_count INTEGER)")
    for k in range(N_BOOKS):
        bid = book_id(k)
        cur.execute(
            f"INSERT INTO {BOOKS_TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (bid, f"w{k}", f"Book {k}", f"Description of book {k}. " * 3, 3.0 + (k % 20) / 10.0,
             10 + (k * 37) % 500, 5 + k % 11, "eng", "US", 100 + k, "1", "2", 1990 + k % 30,
             json.dumps([{"author_id": f"a{k % 12}", "role": ""}]),
             json.dumps([{"name": "history", "count": 10 + k}]), json.dumps([]),
             None, None, None, None, None, None),
        )
        cur.execute("INSERT INTO book_genres_initial VALUES (?, ?)",
                    (bid, json.dumps({"history, historical fiction, biography": 10 + k})))
    for a in range(12):
        cur.execute("INSERT INTO book_authors VALUES (?, ?, ?, ?)", (f"a{a}", f"Author {a}", 3.9, 100 + a))

    cur.execute(f"""CREATE TABLE {INTERACTIONS_TABLE} (
        user_id TEXT, book_id TEXT, review_id TEXT, is_read INTEGER, rating INTEGER,
        date_added TEXT, date_updated TEXT, read_at TEXT, started_at TEXT,
        date_added_dt DATETIME, date_updated_dt DATETIME, read_at_dt DATETIME, started_at_dt DATETIME,
        review_text TEXT, n_votes INTEGER, n_comments INTEGER)""")
    cur.executemany(
        f"INSERT INTO {INTERACTIONS_TABLE} VALUES ({','.join('?' * len(INTERACTION_COLUMNS))})",
        [tuple(r[c] for c in INTERACTION_COLUMNS) for r in rows],
    )
    conn.commit()
    conn.close()
    return {"n_interaction_rows": len(rows), "n_read_books": len({r["book_id"] for r in rows})}
