"""The paper's Amazon Reviews 2023 database (DuckDB, built by scripts/tools/ingest_amazon_data.py) as `SourceTables`.

A category is a `main_category` of the product table, matched case-insensitively with "_" read as " " (e.g.
"Movies & TV"). Only verified purchases count, and of several reviews by one user of one product the latest is kept,
as in the paper's `AmazonDB` (tag paper-reproduction), whose queries and row orders these are.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from textprefbench.errors import InputError, require
from textprefbench.text import amazon

from llms_for_md.sources import SourceTables, local_copy, object_strings

PRODUCTS = "SELECT p.* FROM product p WHERE LOWER(p.main_category) = ? ORDER BY p.parent_asin"
# The paper's order (user_id, parent_asin, timestamp) leaves reviews of one product by one user at the same timestamp
# in the order of DuckDB's parallel sort, which changes between runs; the later keys make the order total, so the
# review kept of such a tie (the last: the most helpful votes) is the same in every run, and is the release's.
REVIEWS = ("SELECT r.* FROM review r JOIN product p ON r.parent_asin = p.parent_asin "
           "WHERE LOWER(p.main_category) = ? AND r.verified_purchase = true "
           "ORDER BY r.user_id, r.parent_asin, r.timestamp, COALESCE(r.helpful_vote, 0), r.rating NULLS FIRST, "
           "r.title NULLS FIRST, r.text NULLS FIRST, r.asin NULLS FIRST, CAST(r.images AS VARCHAR) NULLS FIRST")


def load(db_path: Path | str, category: str, *, tmp_dir: Path | str | None = None,
         refresh_copy: bool = False) -> SourceTables:
    """The products of `category` and their verified-purchase reviews.

    Products are ordered by parent_asin, reviews by user_id, parent_asin, timestamp (one per user and product: the
    latest; of several at the latest timestamp, the one with the most helpful votes, then the last by rating, title,
    text, asin and images), with `review_id` = "<user_id>_<parent_asin>". The list and dict fields of the products
    are parsed strictly (`textprefbench.text.amazon`, never split into characters) and checked. With `tmp_dir`, the
    database is copied there first (DuckDB needs file locks; `llms_for_md.sources.local_copy`; `refresh_copy`: copy it
    again even when the copy looks current).
    """
    if not isinstance(category, str) or not category.strip():
        raise InputError(f"invalid Amazon category {category!r}: use a main_category such as 'Movies & TV'")
    duckdb = require("duckdb", "link")
    path = local_copy(db_path, tmp_dir, refresh=refresh_copy)
    key = category.lower().replace("_", " ")
    with duckdb.connect(str(path), read_only=True) as connection:
        products = object_strings(connection.execute(PRODUCTS, [key]).fetchdf())
        reviews = object_strings(connection.execute(REVIEWS, [key]).fetchdf())
    if products.empty:
        raise InputError(f"{path} has no product with main_category {category!r}: use the exact category name")
    for name in amazon.LIST_FIELDS:
        products[name] = [amazon.parse_list(v, field=name) for v in products[name]]
    products["details"] = [amazon.parse_dict(v, field="details") for v in products["details"]]
    amazon.check_records(products[list(amazon.LIST_FIELDS)].to_dict("records"))
    reviews = _latest(reviews)
    reviews.insert(0, "review_id", reviews["user_id"] + "_" + reviews["parent_asin"])
    reviews["rating"] = reviews["rating"].astype("float64")
    reviews["helpful_vote"] = pd.to_numeric(reviews["helpful_vote"]).fillna(0).astype("int64")
    reviews["verified_purchase"] = reviews["verified_purchase"].fillna(False).astype(bool)
    return SourceTables(source="amazon", category=category,
                        interactions=reviews.rename(columns={"parent_asin": "item_id"}),
                        items=products.rename(columns={"parent_asin": "item_id"}))


def _latest(reviews: pd.DataFrame) -> pd.DataFrame:
    """One review per (user_id, parent_asin): the last by timestamp (the paper loader's pandas steps); the sort is
    stable, so of reviews at the same timestamp the last in REVIEWS order."""
    reviews = reviews.copy()
    reviews["timestamp"] = pd.to_datetime(reviews["timestamp"])
    reviews = (reviews.sort_values(["user_id", "parent_asin", "timestamp"], kind="stable")
               .groupby(["user_id", "parent_asin"], as_index=False, sort=False).tail(1))
    return reviews.reset_index(drop=True)
