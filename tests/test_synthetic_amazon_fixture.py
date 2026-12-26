"""The Amazon fixture under ``tests/data/amazon`` is the output of ``scripts/tools/synthesize_amazon_test_data.py``."""
from __future__ import annotations

import json
from collections import Counter

import synthesize_amazon_test_data as synth

from _amazon_fixtures import FIXTURE_DIR


def _read(name: str) -> list[dict]:
    with open(FIXTURE_DIR / name, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def test_fixture_files_equal_the_generator_output():
    reviews, products = synth.generate(seed=0)
    assert _read("All_Beauty.jsonl") == reviews
    assert _read("meta_All_Beauty.jsonl") == products


def test_fixture_has_what_the_evaluation_split_needs():
    reviews, products = synth.generate(seed=0)
    assert len({r["parent_asin"] for r in reviews}) == len(products) == len(reviews)
    long_reviews = Counter(r["user_id"] for r in reviews if len(r["text"]) >= synth.LONG_REVIEW_LEN)
    short_reviews = Counter(r["user_id"] for r in reviews if len(r["text"]) < synth.LONG_REVIEW_LEN)
    users = {r["user_id"] for r in reviews}
    assert len(users) == len(synth.REVIEWS_PER_USER)
    assert all(long_reviews[u] >= synth.MIN_LONG_REVIEWS and short_reviews[u] >= synth.MIN_SHORT_REVIEWS for u in users)
    # list- and dict-valued product fields are exercised
    assert any(p["features"] for p in products) and any(p["description"] for p in products)
    assert any(p["categories"] for p in products) and any(p["details"] for p in products)
    assert any(p["price"] is None for p in products) and any(p["store"] is None for p in products)
