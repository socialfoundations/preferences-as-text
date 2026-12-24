#!/usr/bin/env python3
"""Ingest Amazon Reviews 2023 JSONL files into a DuckDB database.

This standalone script loads review and product-metadata JSONL files from the
Amazon Reviews 2023 dataset into a single DuckDB database.  It expects the
standard naming convention used by the dataset:

    <Category>.jsonl          -- reviews   (e.g. All_Beauty.jsonl)
    meta_<Category>.jsonl     -- metadata  (e.g. meta_All_Beauty.jsonl)

For each matched pair the reviews are loaded into a ``review`` table and the
product metadata into a ``product`` table.  When multiple categories are
present in the data directory, rows from all categories are appended into the
same two tables (each row retains its ``main_category`` for later filtering).

Usage examples::

    python scripts/tools/ingest_amazon_data.py \\
        --data-dir ~/data/amazon \\
        --db-path  ~/data/amazon/amazon.db

    python scripts/tools/ingest_amazon_data.py \\
        --data-dir amazon-data-local \\
        --db-path  amazon-data-local/amazon.db
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _discover_category_pairs(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find matched (review, metadata) JSONL pairs in *data_dir*.

    The Amazon Reviews 2023 dataset ships one pair of files per product
    category.  Reviews are named ``<Category>.jsonl`` and metadata files
    ``meta_<Category>.jsonl``.  This function discovers all such pairs.

    Parameters
    ----------
    data_dir : Path
        Directory containing the JSONL files.

    Returns
    -------
    list[tuple[str, Path, Path]]
        Each tuple is ``(category_name, reviews_path, metadata_path)``.
    """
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


def _load_reviews_into_db(con: duckdb.DuckDBPyConnection, reviews_path: Path) -> int:
    """Load a reviews JSONL file into the ``review`` table.

    The ``timestamp`` column is converted from Unix milliseconds (int) to a
    proper ``TIMESTAMP`` at load time.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Active DuckDB connection.
    reviews_path : Path
        Path to the reviews JSONL file.

    Returns
    -------
    int
        Number of rows inserted.
    """
    # Use a staging CTE so we can CAST the timestamp column during INSERT.
    # DuckDB's read_json_auto will infer the raw types; we then convert the
    # Unix-ms integer into a proper TIMESTAMP.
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
    result = con.execute(sql, [str(reviews_path)])
    # fetchone() on an INSERT ... SELECT returns a (Changed_Rows,) tuple in
    # DuckDB >= 0.9.  Older versions may return None.
    row = result.fetchone()
    if row is not None and row[0] is not None:
        return int(row[0])
    return -1  # caller can query the table directly


def _load_products_into_db(con: duckdb.DuckDBPyConnection, meta_path: Path) -> int:
    """Load a product-metadata JSONL file into the ``product`` table.

    The ``price`` field in the Amazon metadata JSONL is mixed-type: it can be a
    numeric value (``8.23``), a string with a recoverable number
    (``"from 3.40"``), a placeholder string (``"—"``), or ``null``.  To handle
    this robustly we force DuckDB to read ``price`` as ``VARCHAR`` and retain
    the original string whenever it contains a digit.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Active DuckDB connection.
    meta_path : Path
        Path to the metadata JSONL file.

    Returns
    -------
    int
        Number of rows inserted.
    """
    # Force 'price' to VARCHAR so read_json_auto doesn't choke on mixed
    # types (the raw data mixes floats, strings like "from 3.40", and
    # placeholders like "—").  We keep the original string intact whenever it
    # contains at least one digit; otherwise we set it to NULL.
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
    result = con.execute(sql, [str(meta_path)])
    inserted_row = result.fetchone()
    inserted = int(inserted_row[0]) if inserted_row is not None and inserted_row[0] is not None else -1

    # Warn about non-null price values that contained no numeric content.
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

    return inserted


def _create_tables_if_not_exist(con: duckdb.DuckDBPyConnection) -> None:
    """Create the ``review`` and ``product`` tables if they do not already exist.

    Column types are chosen to match the Amazon Reviews 2023 JSONL schema.
    Using explicit DDL (rather than ``CREATE TABLE AS``) lets us INSERT from
    multiple category files into the same tables and keeps the timestamp
    conversion in one place.
    """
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


def _print_table_summary(con: duckdb.DuckDBPyConnection, table_name: str) -> None:
    """Print row count and column schema for *table_name*."""
    row_count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"\n{'=' * 80}")
    print(f"Table: {table_name}  ({row_count:,} rows)")
    print(f"{'=' * 80}")

    cols = con.execute(f"""
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_name = '{table_name}'
        ORDER BY ordinal_position
    """).fetchall()

    print(f"{'Column':<25} {'Type':<20} {'Nullable':<10}")
    print("-" * 55)
    for col_name, col_type, nullable in cols:
        print(f"{col_name:<25} {col_type:<20} {nullable:<10}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser with ``--data-dir`` and ``--db-path``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Ingest Amazon Reviews 2023 JSONL files into a DuckDB database. "
            "Expects <Category>.jsonl and meta_<Category>.jsonl file pairs."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing *.jsonl and meta_*.jsonl files",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="Output DuckDB database path (created if it does not exist)",
    )
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def ingest(data_dir: Path, db_path: Path) -> None:
    """Run the full ingestion pipeline.

    Parameters
    ----------
    data_dir : Path
        Directory with Amazon JSONL files.
    db_path : Path
        Path for the output DuckDB database.
    """
    data_dir = data_dir.expanduser().resolve()
    db_path = db_path.expanduser().resolve()

    if not data_dir.is_dir():
        print(f"ERROR: --data-dir does not exist or is not a directory: {data_dir}")
        sys.exit(1)

    # Discover category JSONL pairs
    pairs = _discover_category_pairs(data_dir)
    if not pairs:
        print(f"ERROR: no matched (Category.jsonl, meta_Category.jsonl) pairs found in {data_dir}")
        sys.exit(1)

    print(f"Found {len(pairs)} category pair(s) in {data_dir}:")
    for cat, rev, meta in pairs:
        print(f"  {cat}: {rev.name} + {meta.name}")

    # Open (or create) DuckDB database
    print(f"\nOpening database at {db_path} ...")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))

    try:
        _create_tables_if_not_exist(con)

        for category, reviews_path, meta_path in pairs:
            print(f"\n--- Ingesting category: {category} ---")

            t0 = time.perf_counter()
            print(f"  Loading reviews from {reviews_path.name} ...")
            _load_reviews_into_db(con, reviews_path)
            review_count = con.execute("SELECT COUNT(*) FROM review").fetchone()[0]
            elapsed = time.perf_counter() - t0
            print(f"  Reviews table now has {review_count:,} rows (loaded in {elapsed:.1f}s)")

            t0 = time.perf_counter()
            print(f"  Loading products from {meta_path.name} ...")
            _load_products_into_db(con, meta_path)
            product_count = con.execute("SELECT COUNT(*) FROM product").fetchone()[0]
            elapsed = time.perf_counter() - t0
            print(f"  Product table now has {product_count:,} rows (loaded in {elapsed:.1f}s)")

        # Print final summary
        print("\n" + "=" * 80)
        print("Ingestion complete")
        print("=" * 80)

        _print_table_summary(con, "review")
        _print_table_summary(con, "product")

        print(f"\nDatabase saved to: {db_path}")

    finally:
        con.close()


def main() -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    ingest(data_dir=args.data_dir, db_path=args.db_path)


if __name__ == "__main__":
    main()
