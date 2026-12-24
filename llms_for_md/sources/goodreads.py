"""The paper's Goodreads database (SQLite, built by scripts/tools/ingest_goodreads_data.py) as `SourceTables`.

A category is the table suffix of a genre, e.g. "fantasy_paranormal": interactions `reviews_and_interactions_<g>`,
books `books_<g>`, plus the shared `book_genres_initial` and `book_authors`. The queries and row orders are those of
the paper's `GoodreadsDB` (tag paper-reproduction).
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pandas as pd
from textprefbench.errors import InputError

from llms_for_md.sources import SourceTables, local_copy, object_strings

GENRES_TABLE = "book_genres_initial"
AUTHORS_TABLE = "book_authors"
RAW_DATE = "%a %b %d %H:%M:%S %z %Y"   # date_updated, e.g. "Tue Dec 17 14:30:11 -0800 2013"
DT_DATE = "%Y-%m-%d %H:%M:%S %z"       # date_updated_dt, used when date_updated is empty
# JSON text columns of the books table -> upstream field names
JSON_FIELDS = {"authors_json": "authors", "popular_shelves_json": "popular_shelves",
               "similar_books_json": "similar_books", "genres_json": "genres"}
_CATEGORY = re.compile(r"[A-Za-z0-9_]+")


def load(db_path: Path | str, category: str, *, tmp_dir: Path | str | None = None,
         refresh_copy: bool = False) -> SourceTables:
    """Interactions with a book of `category`, those books (with genres), and the authors.

    Interactions are ordered by user_id, then book_id; books by book_id. `date_updated` becomes a UTC timestamp
    (from `date_updated`, else `date_updated_dt`; missing when both are empty); JSON columns are parsed into their
    upstream fields (`authors`, `genres`, `popular_shelves`, `similar_books`). With `tmp_dir`, the database is copied
    there first (`llms_for_md.sources.local_copy`; `refresh_copy`: copy it again even when the copy looks current).
    """
    if not isinstance(category, str) or not _CATEGORY.fullmatch(category):
        raise InputError(f"invalid Goodreads category {category!r}: use a table suffix such as fantasy_paranormal")
    path = local_copy(db_path, tmp_dir, refresh=refresh_copy)
    interactions_table, books_table = f"reviews_and_interactions_{category}", f"books_{category}"
    with sqlite3.connect(f"{path.resolve().as_uri()}?immutable=1&nolock=1", uri=True) as connection:
        tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if missing := [t for t in (interactions_table, books_table, GENRES_TABLE, AUTHORS_TABLE) if t not in tables]:
            raise InputError(f"{path} has no table {', '.join(missing)}: check the category or rebuild the database")
        interactions = _query(connection, f"SELECT i.* FROM {interactions_table} i\n"
                                          f"JOIN {books_table} b ON i.book_id = b.book_id\n"
                                          "ORDER BY i.user_id, i.book_id")
        books = _query(connection, f"SELECT DISTINCT b.*, g.genres_json FROM {books_table} b\n"
                                   f"JOIN {interactions_table} i ON b.book_id = i.book_id\n"
                                   f"JOIN {GENRES_TABLE} g ON b.book_id = g.book_id\n"
                                   "ORDER BY b.book_id")
        authors = _query(connection, f"SELECT author_id, name FROM {AUTHORS_TABLE} ORDER BY author_id")
    interactions["date_updated"] = _dates(interactions)
    books = books.drop_duplicates("book_id", keep="last").reset_index(drop=True)
    for column, name in JSON_FIELDS.items():
        empty = dict if name == "genres" else list
        books[name] = [json.loads(v) if v else empty() for v in books.pop(column)]
    return SourceTables(
        source="goodreads", category=category,
        interactions=interactions.rename(columns={"book_id": "item_id"}),
        items=books.rename(columns={"book_id": "item_id"}),
        authors=dict(zip(authors["author_id"], authors["name"])))


def _query(connection: sqlite3.Connection, query: str) -> pd.DataFrame:
    return object_strings(pd.read_sql_query(query, connection))


def _dates(interactions: pd.DataFrame) -> pd.Series:
    """`date_updated` as UTC timestamps: the raw field when non-empty, else `date_updated_dt`."""
    raw = interactions["date_updated"]
    has_raw = raw.notna() & (raw != "")
    dates = pd.to_datetime(raw.where(has_raw), format=RAW_DATE, utc=True)
    if "date_updated_dt" in interactions.columns and not has_raw.all():
        fallback = interactions["date_updated_dt"]
        fallback = fallback.where(fallback.notna() & (fallback != ""))
        dates = dates.where(has_raw, pd.to_datetime(fallback, format=DT_DATE, utc=True))
    return dates
