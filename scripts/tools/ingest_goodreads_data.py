"""Build the SQLite tables used by the paper from the Goodreads Book Graph files."""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from llms_for_md.sources import private_database

GENRES = ("fantasy_paranormal", "history_biography", "mystery_thriller_crime")


def records(directory: Path, table: str):
    """Stream the original compressed download or an extracted JSON Lines file."""
    for suffix in (".json.gz", ".jsonl", ".json"):
        path = directory / f"goodreads_{table}{suffix}"
        if path.is_file():
            print(f"Reading {path.name}", flush=True)
            with (gzip.open if suffix.endswith(".gz") else open)(path, "rt", encoding="utf-8") as source:
                for line in source:
                    yield json.loads(line)
            return
    raise FileNotFoundError(directory / f"goodreads_{table}.json.gz")


def load_books(db, directory, genre):
    table = f"books_{genre}"
    db.execute(f"""CREATE TABLE {table} (
        book_id TEXT PRIMARY KEY, work_id TEXT, title TEXT, description TEXT, average_rating REAL,
        ratings_count INTEGER, text_reviews_count INTEGER, language_code TEXT, country_code TEXT,
        num_pages INTEGER, publication_day TEXT, publication_month TEXT, publication_year TEXT,
        authors_json TEXT, popular_shelves_json TEXT, similar_books_json TEXT, isbn TEXT, isbn13 TEXT,
        url TEXT, image_url TEXT, format TEXT, series_json TEXT)""")
    columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]

    def rows():
        for book in records(directory, table):
            if len(book.get("description") or "") < 500:
                continue
            yield tuple(json.dumps(book[name[:-5]]) if name.endswith("_json") else book.get(name) or None
                        for name in columns)

    placeholders = ", ".join("?" for _ in columns)
    db.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows())
    return {row[0] for row in db.execute(f"SELECT book_id FROM {table}")}


def kept_interactions(directory, genre, books):
    for row in records(directory, f"interactions_{genre}"):
        if not row["is_read"] or not row["rating"] or row["rating"] <= 0 or row["book_id"] not in books:
            continue
        if not row["started_at"] or not row["read_at"]:
            continue
        # Same strict elapsed-time cutoff as the original SQLite julianday comparison.
        fmt = "%a %b %d %H:%M:%S %z %Y"
        if datetime.strptime(row["read_at"], fmt) - datetime.strptime(row["started_at"], fmt) <= timedelta(days=1):
            continue
        yield tuple(row[key] or None for key in ("user_id", "book_id", "review_id", "is_read", "rating",
                                                 "date_added", "date_updated", "read_at", "started_at"))


def ingest(data_dir: Path, db_path: Path, genres=GENRES):
    if not genres or not set(genres).issubset(GENRES):
        raise ValueError(f"Choose one or more of {GENRES}")
    with private_database(db_path) as path:
        path.touch(exist_ok=False)  # Never append to an existing database.
        _ingest(data_dir, path, genres)


def _ingest(data_dir: Path, db_path: Path, genres) -> None:
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE book_authors (author_id TEXT PRIMARY KEY, name TEXT, "
                   "average_rating REAL, ratings_count INTEGER)")
        db.executemany("INSERT INTO book_authors VALUES (?, ?, ?, ?)", (
            (a["author_id"], a["name"], a["average_rating"] or None, a["ratings_count"] or None)
            for a in records(data_dir, "book_authors")
        ))
        db.execute("CREATE TABLE book_genres_initial (book_id TEXT PRIMARY KEY, genres_json TEXT)")
        db.executemany("INSERT INTO book_genres_initial VALUES (?, ?)", (
            (g["book_id"], json.dumps(g["genres"])) for g in records(data_dir, "book_genres_initial")
        ))
        # Stage a single lookup table for full review text. Genre interaction files contain excerpts.
        db.execute("CREATE TEMP TABLE reviews (review_id TEXT PRIMARY KEY, review_text TEXT, "
                   "n_votes INTEGER, n_comments INTEGER)")
        db.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?)", (
            (r["review_id"], r["review_text"] or None, r["n_votes"], r["n_comments"])
            for r in records(data_dir, "reviews_dedup")
        ))
        for genre in genres:
            books = load_books(db, data_dir, genre)
            table = f"reviews_and_interactions_{genre}"
            db.execute(f"""CREATE TABLE {table} (
                user_id TEXT, book_id TEXT, review_id TEXT, is_read INTEGER, rating INTEGER,
                date_added TEXT, date_updated TEXT, read_at TEXT, started_at TEXT,
                review_text TEXT, n_votes INTEGER, n_comments INTEGER)""")
            db.executemany(f"""INSERT INTO {table}
                SELECT i.*, r.review_text, r.n_votes, r.n_comments
                FROM (SELECT ? AS user_id, ? AS book_id, ? AS review_id, ?, ?, ?, ?, ?, ?) i
                LEFT JOIN reviews r ON i.review_id = r.review_id""", kept_interactions(data_dir, genre, books))
            db.execute(f"CREATE INDEX users_{genre} ON {table} (user_id, book_id)")
            count = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            print(f"{genre}: {len(books):,} books and {count:,} interactions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--db-path", type=Path, required=True)
    parser.add_argument("--genres", choices=GENRES, nargs="+", default=GENRES)
    ingest(**vars(parser.parse_args()))
