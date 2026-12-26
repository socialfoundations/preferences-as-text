#!/usr/bin/env python3
"""Load the Amazon Reviews 2023 JSON Lines files into one DuckDB database (tables ``review`` and ``product``).

Each category is a pair of files, ``<Category>.jsonl`` (reviews) and ``meta_<Category>.jsonl`` (metadata); the rows of
all pairs in --data-dir go into the same two tables (each keeps its ``main_category``).

    python scripts/tools/ingest_amazon_data.py --data-dir ~/data/amazon --db-path ~/data/amazon/amazon.db
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

from llms_for_md.sources import private_database


def _discover_category_pairs(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """(category, reviews file, metadata file) of each ``meta_<Category>.jsonl`` with its reviews file."""
    meta_files = sorted(data_dir.glob("meta_*.jsonl"))
    pairs: list[tuple[str, Path, Path]] = []
    for meta_path in meta_files:
        # meta_All_Beauty.jsonl -> All_Beauty
        category = meta_path.stem.removeprefix("meta_")
        reviews_path = data_dir / f"{category}.jsonl"
        if reviews_path.exists():
            pairs.append((category, reviews_path, meta_path))
        else:
            print(f"WARNING: metadata file {meta_path.name} has no matching review file {category}.jsonl -- skipping")
    return pairs


def _load_reviews_into_db(con: duckdb.DuckDBPyConnection, reviews_path: Path) -> None:
    """Append a reviews file to ``review``, the Unix-millisecond ``timestamp`` as a TIMESTAMP."""
    sql = """
        INSERT INTO review
        SELECT
            rating,
            title,
            text,
            images,
            asin,
            parent_asin,
            user_id,
            CAST(to_timestamp(timestamp / 1000) AS TIMESTAMP) AS timestamp,
            helpful_vote,
            verified_purchase
        FROM read_json_auto(?)
    """
    con.execute(sql, [str(reviews_path)])


def _load_products_into_db(con: duckdb.DuckDBPyConnection, meta_path: Path) -> None:
    """Append a metadata file to ``product``. ``price`` mixes numbers, strings ("from 3.40") and placeholders ("—"):
    it is read as VARCHAR and kept only when it holds a digit."""
    sql = """
        INSERT INTO product
        SELECT
            main_category,
            title,
            average_rating,
            rating_number,
            features,
            description,
            CASE WHEN regexp_matches(price, '\\d') THEN price
                 ELSE NULL
            END AS price,
            store,
            categories,
            details,
            parent_asin,
            bought_together
        FROM read_json_auto(
            ?,
            columns={
                main_category: 'VARCHAR',
                title: 'VARCHAR',
                average_rating: 'DOUBLE',
                rating_number: 'INTEGER',
                features: 'JSON',
                description: 'JSON',
                price: 'VARCHAR',
                images: 'JSON',
                videos: 'JSON',
                store: 'VARCHAR',
                categories: 'JSON',
                details: 'JSON',
                parent_asin: 'VARCHAR',
                bought_together: 'JSON'
            }
        )
    """
    con.execute(sql, [str(meta_path)])
    nullified = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT price
            FROM read_json_auto(
                ?,
                columns={price: 'VARCHAR'}
            )
            WHERE price IS NOT NULL
              AND NOT regexp_matches(price, '\\d')
        )
    """, [str(meta_path)]).fetchone()[0]
    if nullified > 0:
        print(f"  WARNING: {nullified:,} product(s) in {meta_path.name} had non-numeric price"
              " values that could not be coerced (set to NULL)")


def _create_tables_if_not_exist(con: duckdb.DuckDBPyConnection) -> None:
    """The ``review`` and ``product`` tables of the Amazon Reviews 2023 schema (explicit DDL, so that several
    category files append to one table)."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS review (
            rating          DOUBLE,
            title           VARCHAR,
            text            VARCHAR,
            images          JSON,
            asin            VARCHAR,
            parent_asin     VARCHAR,
            user_id         VARCHAR,
            timestamp       TIMESTAMP,
            helpful_vote    INTEGER,
            verified_purchase BOOLEAN
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS product (
            main_category   VARCHAR,
            title           VARCHAR,
            average_rating  DOUBLE,
            rating_number   INTEGER,
            features        JSON,
            description     JSON,
            price           VARCHAR,
            store           VARCHAR,
            categories      JSON,
            details         JSON,
            parent_asin     VARCHAR,
            bought_together JSON
        )
    """)


def ingest(data_dir: Path, db_path: Path) -> None:
    data_dir = data_dir.expanduser().resolve()
    db_path = db_path.expanduser().resolve()
    if not data_dir.is_dir():
        print(f"ERROR: --data-dir does not exist or is not a directory: {data_dir}")
        sys.exit(1)
    pairs = _discover_category_pairs(data_dir)
    if not pairs:
        print(f"ERROR: no matched (Category.jsonl, meta_Category.jsonl) pairs found in {data_dir}")
        sys.exit(1)
    print(f"Found {len(pairs)} category pair(s) in {data_dir}:")
    for cat, rev, meta in pairs:
        print(f"  {cat}: {rev.name} + {meta.name}")

    print(f"\nOpening database at {db_path} ...")
    with private_database(db_path) as path:
        _ingest_pairs(pairs, path)


def _ingest_pairs(pairs, db_path: Path) -> None:
    con = duckdb.connect(str(db_path))
    try:
        _create_tables_if_not_exist(con)
        for category, reviews_path, meta_path in pairs:
            print(f"\n--- Ingesting category: {category} ---")
            for table, load, path in (("review", _load_reviews_into_db, reviews_path),
                                      ("product", _load_products_into_db, meta_path)):
                t0 = time.perf_counter()
                print(f"  Loading {table} rows from {path.name} ...")
                load(con, path)
                count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                print(f"  {table} table now has {count:,} rows (loaded in {time.perf_counter() - t0:.1f}s)")
        print("\nIngestion complete")
        for table in ("review", "product"):
            print(f"  {table}: {con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:,} rows")
        print(f"Database saved to: {db_path}")
    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Amazon Reviews 2023 JSONL files into a DuckDB database. "
                                                 "Expects <Category>.jsonl and meta_<Category>.jsonl file pairs.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing *.jsonl and meta_*.jsonl files")
    parser.add_argument("--db-path", type=Path, required=True,
                        help="Output DuckDB database path (created if it does not exist)")
    args = parser.parse_args()
    ingest(data_dir=args.data_dir, db_path=args.db_path)
