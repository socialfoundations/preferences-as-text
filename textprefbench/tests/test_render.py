"""text.render on synthetic records: items, reviews, item text, review selection, profiler inputs; and equality with
the benchmark's linking/{items,reviews,profiles}.py on seeded random records."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from textprefbench.errors import InputError, IntegrityError
from textprefbench.text import render
from textprefbench.text.amazon import AmazonMetadataError

AUTHORS = {"a1": "J.R.R. Tolkien", "a2": "Unknown"}
GENRES = {"fantasy, paranormal": 50, "children": 50, "history": 5, "fiction": -3}


def _book(**changes) -> dict:
    record = {"book_id": "1", "title": "The <i>Hobbit</i>",
              "authors": [{"author_id": "a1", "role": ""}, {"author_id": "a2", "role": "Illustrator"},
                          {"author_id": "zz", "role": ""}],
              "description": "A hobbit &amp; a dragon.\n\nThere and back.", "publication_year": "1937",
              "publication_month": "9", "num_pages": "310"}
    return record | changes


def _product(**changes) -> dict:
    record = {"parent_asin": "B1", "title": "Greatest Hits", "main_category": "Digital Music", "store": "Epic",
              "price": "9.9", "categories": ["CDs & Vinyl", "Rock"],
              "features": ["Remastered", "", "N/A", '["Bonus", "Live"]'],
              "description": ["London native.", "Second paragraph."], "details": {"Brand": "Sony"}}
    return record | changes


AMAZON_REVIEW = {"rating": 4.0, "title": '"Great"', "text": "Loved it.\nReally.", "helpful_vote": 3,
                 "verified_purchase": True}
BOOK_REVIEW = {"rating": 5, "review_text": "Classic   tale.\nTruly.", "n_votes": 12, "n_comments": 0}


def test_book_genres():
    assert render.book_genres(GENRES) == ["children", "fantasy"]     # the renamed genre goes last among ties
    assert "fantasy, paranormal" in GENRES                            # the input is not changed
    assert render.book_genres({}) == [] and render.book_genres({"a": 0, "b": -1}) == []
    assert render.book_genres({"a": 60, "b": 20, "c": 19, "d": 1}) == ["a", "b"]   # share >= 0.2


def test_render_book():
    item = render.render_book(_book(), AUTHORS, GENRES)
    assert item.full == ("Title: The Hobbit", "Author(s): J.R.R. Tolkien", "Published: September 1937", "Pages: 310",
                         "Genres: children, fantasy", "Summary:\nA hobbit & a dragon.\n\nThere and back.")
    assert item.concise == ("Title: The Hobbit | Author(s): J.R.R. Tolkien | Genres: children, fantasy | "
                            "Summary: A hobbit & a dragon. There and back.")
    assert item.metadata == {"title": "The Hobbit", "creators": ["J.R.R. Tolkien"],
                             "categories": ["children", "fantasy"],
                             "description": "A hobbit & a dragon.\n\nThere and back.", "publication_year": 1937,
                             "publication_month": 9, "num_pages": 310}
    assert render.render_item("goodreads", _book(), authors=AUTHORS, genre_counts=GENRES) == item


def test_render_book_missing_fields():
    item = render.render_book(_book(authors=[], publication_month="13", num_pages="0", description=None,
                                    publication_year=float("nan")), {}, {})
    assert item.full == ("Title: The Hobbit", "Author(s): Unknown")
    assert item.metadata["num_pages"] is None and item.metadata["publication_month"] == 13
    item = render.render_book(_book(publication_month=""), AUTHORS, {})
    assert item.full[2] == "Published: 1937"
    with pytest.raises(InputError, match="'publication_year'"):
        render.render_book({"title": "x", "authors": [], "description": ""}, {}, {})


def test_render_product():
    item = render.render_product(_product())
    assert item.full == ("Title: Greatest Hits", "Brand: Sony", "Categories: CDs & Vinyl, Rock", "Price: $9.90",
                         "Features:\n  - Remastered\n  - Bonus\n  - Live",
                         "Description:\nLondon native. Second paragraph.")
    assert item.concise == ("Title: Greatest Hits | Brand: Sony | Categories: CDs & Vinyl, Rock | Price: $9.90 | "
                            "Features: Remastered; Bonus; Live | Description: London native. Second paragraph.")
    assert item.metadata == {"title": "Greatest Hits", "creators": ["Sony"], "categories": ["CDs & Vinyl", "Rock"],
                             "description": "London native.\nSecond paragraph.",
                             "features": ["Remastered", "Bonus", "Live"], "price": "9.90",
                             "main_category": "Digital Music"}
    assert render.render_item("amazon", _product()) == item


def test_render_product_from_json_strings_equals_lists():
    """DuckDB rows hold the JSON columns as strings: the same text, never split into characters."""
    columns = ("categories", "features", "description", "details")
    row = _product(**{k: json.dumps(v) for k, v in _product().items() if k in columns})
    assert render.render_product(row) == render.render_product(_product())
    with pytest.raises(AmazonMetadataError, match="categories"):
        render.render_product(_product(categories="CDs & Vinyl"))   # a plain string is not a JSON array


def test_render_product_rules():
    item = render.render_product(_product(categories=[], details="{}", store="N/A", price=float("nan"),
                                          title="--", features=list("abcd"), description=["."]))
    assert item.full == ("Category: Digital Music", "Features:\n  - a, b, c, d")
    assert item.metadata["creators"] == [] and item.metadata["description"] is None
    assert render.render_product(_product(price="from 3.40", details={})).full[2:4] == (
        "Categories: CDs & Vinyl, Rock", "Price: $from 3.40")
    assert render.render_product(_product(price="Unavailable")).metadata["price"] is None
    long = render.render_product(_product(description=["word " * 1200]))
    assert len(long.concise.split("Description: ")[1]) == 2500 and long.concise.endswith("...")
    assert len(long.full[-1]) == len("Description:\n") + 5000 and long.full[-1].endswith("...")


def test_render_review():
    assert render.render_review("amazon", AMAZON_REVIEW) == (
        "Review: [Great] Loved it. Really. | Helpful votes: 3 | Verified purchase | User rating: 4 (out of 5)")
    assert render.render_review("goodreads", BOOK_REVIEW) == (
        "Review: Classic tale. Truly. | Likes: 12 | Comments: 0 | User rating: 5 (out of 5)")
    assert render.render_review("amazon", {"rating": 2, "text": None, "title": None, "helpful_vote": 0}) == (
        "User rating: 2 (out of 5)")
    assert render.render_review("goodreads", {"review_text": "x", "n_votes": float("nan"), "rating": None}) == (
        "Review: x")


def test_render_review_length():
    text = "a" * 12_000
    assert len(render.render_review("goodreads", {"review_text": text}, max_length=None)) == len("Review: ") + 12_000
    cut = render.render_review("goodreads", {"review_text": text})
    assert cut == "Review: " + "a" * 9_997 + "..."
    assert render.render_review("goodreads", {"review_text": "abc defgh"}, max_length=7) == "Review: abc..."
    with pytest.raises(InputError, match="max_length"):
        render.render_review("goodreads", {"review_text": text}, max_length=2)


def test_render_refusals():
    with pytest.raises(InputError, match="unknown source"):
        render.render_review("yelp", BOOK_REVIEW)
    with pytest.raises(InputError, match="'review_text'"):
        render.render_review("goodreads", {"text": "x"})
    with pytest.raises(InputError, match="rating"):
        render.render_review("amazon", {"text": "x", "rating": None})
    with pytest.raises(InputError, match="authors= and genre_counts="):
        render.render_item("goodreads", _book())
    with pytest.raises(InputError, match="no context"):
        render.render_item("amazon", _product(), authors={})


def test_item_text():
    item = render.render_book(_book(), AUTHORS, GENRES)
    assert render.item_text(item) == "\n".join(f"- {p};" for p in item.full)
    assert "Community User Reviews" not in render.item_text(item, [])     # the section is omitted, no "N/A"
    text = render.item_text(item, ["first", "second"])
    assert text.endswith(";\n- Community User Reviews:\n\t1. first.\n\t2. second.;")
    with pytest.raises(InputError, match="sequence"):
        render.item_text(item, "one review")
    for reviews in (np.array(["first", "second"]), pd.Series(["first", "second"]), ("first", "second")):
        assert render.item_text(item, reviews) == text                   # arrays and Series of rendered reviews
    assert render.item_text(item, np.array([], dtype=object)) == render.item_text(item)


def test_split_item_text_is_the_inverse_of_item_text():
    product, book = render.render_product(_product()), render.render_book(_book(), AUTHORS, GENRES)
    reviews = [render.render_review("amazon", AMAZON_REVIEW), "a review. With  two spaces", "x", "y.", "z"]
    for item in (product, book, render.RenderedItem({}, (), "")):
        for n in (0, 1, 5):
            text = render.item_text(item, reviews[:n])
            if not item.full and not n:
                continue
            assert render.split_item_text(text) == (render.item_text(item), reviews[:n])
    # A summary line that looks like the reviews part: the last part counts.
    tricky = render.RenderedItem({}, ("Summary:\nnot\n- Community User Reviews:\n\t1. a review.",), "")
    assert render.split_item_text(render.item_text(tricky, ["real"]))[1] == ["real"]


@pytest.mark.parametrize("text", ["- Title: x;\n- Community User Reviews:\n\t2. skipped.;",
                                  "- Title: x;\n- Community User Reviews:\n\t1. no end",
                                  "- Title: x;\n- Community User Reviews:\n\t1. a.\n\t3. c.;"])
def test_split_item_text_refuses_other_text(text):
    with pytest.raises(IntegrityError, match="link items"):
        render.split_item_text(text)


def test_concise_item_text_and_tag_text():
    product = render.render_product(_product())
    reviews = ["first  one", "second", "third", "fourth"]
    text = render.item_text(product, reviews)
    expected = (product.concise + " | Community User Reviews: | \t1. first one. | \t2. second. | \t3. third.")
    assert render.concise_item_text(product.concise, reviews[:3]) == expected
    assert render.tag_text("amazon", text, product.concise) == expected  # the first three reviews
    assert render.tag_text("amazon", render.item_text(product), product.concise) == product.concise  # no N/A part
    assert render.concise_item_text("a  b", ["r"]) == "a  b | Community User Reviews: | \t1. r."  # kept as given
    book = render.render_book(_book(), AUTHORS, GENRES)
    assert render.tag_text("goodreads", render.item_text(book, reviews)) == render.item_text(book, reviews)
    with pytest.raises(InputError, match="text_concise"):
        render.tag_text("amazon", text)
    with pytest.raises(InputError, match="unknown source"):
        render.tag_text("steam", text)
    assert render.TAG_REVIEWS == {"goodreads": 5, "amazon": 3}


def _reviews() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": ["u1", "u2", "u3", "u4", "u5", "u6", "u7"],
        "review_text": ["a", "b", "", "d", None, "f", "g"],
        "date_updated": ["t", "t", "t", None, "t", "t", "t"],
        "n_votes": [1, 5, 9, 9, 9, 5, None],
    }, index=[10, 11, 12, 13, 14, 15, 16])


def test_select_reviews():
    got = render.select_reviews(_reviews(), source="goodreads")
    assert got.index.tolist() == [11, 15, 10, 16]                 # most votes first, ties in row order, null = 0
    got = render.select_reviews(_reviews(), source="goodreads", max_reviews=2, exclude_users={"u2"})
    assert got.index.tolist() == [15, 10]
    assert render.select_reviews(_reviews(), source="goodreads", max_reviews=0).empty
    amazon = _reviews().rename(columns={"review_text": "text", "date_updated": "timestamp", "n_votes": "helpful_vote"})
    assert render.select_reviews(amazon, source="amazon").index.tolist() == [11, 15, 10, 16]
    with pytest.raises(InputError, match="'helpful_vote'"):
        render.select_reviews(_reviews(), source="amazon")
    with pytest.raises(InputError, match="collection"):
        render.select_reviews(_reviews(), source="goodreads", exclude_users="u2")
    with pytest.raises(InputError, match="max_reviews"):
        render.select_reviews(_reviews(), source="goodreads", max_reviews=-1)


def test_pandas_values():
    """Rows read through pandas: arrays for lists, NaN for missing values, numpy integers."""
    book = _book(authors=np.array(_book()["authors"], dtype=object))
    assert render.render_book(book, AUTHORS, GENRES) == render.render_book(_book(), AUTHORS, GENRES)
    got = render.select_reviews(_reviews(), source="goodreads", max_reviews=np.int64(2))
    assert got.index.tolist() == [11, 15]
    reviews = _reviews().astype({"user_id": "string", "review_text": "string"})
    assert render.select_reviews(reviews, source="goodreads", exclude_users=["u1"]).index.tolist() == [11, 15, 16]


def test_integral_floats_render_as_integers():
    """A count column with a null is float64 in pandas: its rows render as the JSON Lines rows do."""
    jsonl = [AMAZON_REVIEW | {"helpful_vote": 3}, AMAZON_REVIEW | {"helpful_vote": None}]
    frame = pd.DataFrame(jsonl).assign(user_id=["u1", "u2"], timestamp=[1, 2])
    assert frame["helpful_vote"].dtype == np.float64
    rows = render.select_reviews(frame, source="amazon")
    expected = [render.render_review("amazon", r) for r in jsonl]
    assert "Helpful votes: 3 |" in expected[0]
    assert [render.render_review("amazon", r) for r in rows.to_dict("records")] == expected
    assert [render.render_review("amazon", r) for _, r in rows.iterrows()] == expected
    assert render.render_review("amazon", AMAZON_REVIEW | {"helpful_vote": np.float32(2.0)}).count("votes: 2 |") == 1
    books = pd.DataFrame([_book(), _book(publication_year=None, publication_month=None, num_pages=None)])
    books = books.astype({"publication_year": float, "publication_month": float, "num_pages": float})
    assert books["publication_year"].iloc[0] == 1937.0
    got = [render.render_book(r, AUTHORS, GENRES) for r in books.to_dict("records")]
    assert got[0] == render.render_book(_book(), AUTHORS, GENRES)
    assert got[1] == render.render_book(_book(publication_year="", publication_month="", num_pages=""), AUTHORS,
                                        GENRES)
    assert render.render_book(_book(publication_year=1937.5), {}, {}).full[2] == "Published: September 1937.5"


def test_list_fields_given_as_strings():
    """A list field given as a string is never split into characters: JSON strings for Amazon categories, refused
    elsewhere."""
    product = render.render_product(_product())
    fields = product.metadata | {"text_concise": product.concise}
    as_json = fields | {"categories": json.dumps(fields["categories"])}
    assert render.profiler_input("amazon", [(as_json, AMAZON_REVIEW)]) == render.profiler_input(
        "amazon", [(fields, AMAZON_REVIEW)])
    with pytest.raises(AmazonMetadataError, match="categories"):
        render.profiler_input("amazon", [(fields | {"categories": "CDs & Vinyl"}, AMAZON_REVIEW)])
    book = render.render_book(_book(), AUTHORS, GENRES)
    fields = book.metadata | {"text_concise": book.concise}
    for key, value in (("creators", "Tolkien"), ("categories", '["fantasy"]'), ("creators", b"Tolkien")):
        with pytest.raises(InputError, match=f"'{key}' field is a string"):
            render.profiler_input("goodreads", [(fields | {key: value}, BOOK_REVIEW)])
    with pytest.raises(InputError, match="'authors' field is a string"):
        render.render_book(_book(authors='[{"author_id": "a1"}]'), AUTHORS, GENRES)


def test_profiler_input():
    item = render.render_book(_book(), AUTHORS, GENRES)
    fields = item.metadata | {"text_concise": item.concise}
    text = render.profiler_input("goodreads", [(fields, BOOK_REVIEW), (fields, BOOK_REVIEW | {"rating": 3})])
    assert text == (
        "User has read 2 books and gave an average rating of 4.0 (out of 5).\n\n"
        "Their most read genres are children, fantasy:\n"
        "- Children: User read 2 book(s), and gave an average star rating of 4.0.\n"
        "- Fantasy: User read 2 book(s), and gave an average star rating of 4.0.\n\n"
        "Their most read author is J.R.R. Tolkien:\n"
        "- J.R.R. Tolkien: User read 2 book(s), and gave an average star rating of 4.0.\n\n"
        "User's past books read and reviewed (from oldest to most recent read):\n"
        f"- {item.concise} | User's Review: Classic tale. Truly. | Likes: 12 | Comments: 0 | "
        "User rating: 5 (out of 5).\n"
        f"- {item.concise} | User's Review: Classic tale. Truly. | Likes: 12 | Comments: 0 | "
        "User rating: 3 (out of 5).")
    product = render.render_product(_product(categories=np.array([], dtype=object)))
    fields = product.metadata | {"text_concise": product.concise}
    text = render.profiler_input("amazon", [(fields, AMAZON_REVIEW)])
    assert text.startswith("User has reviewed 1 products and gave an average rating of 4.0 (out of 5).\n\n"
                           "Their most reviewed category is Digital Music:\n"
                           "- Digital Music: User reviewed 1 product(s), and gave an average star rating of 4.0.\n\n"
                           "User's past products reviewed (from oldest to most recent):\n- ")
    with pytest.raises(InputError, match="at least one"):
        render.profiler_input("amazon", [])
    with pytest.raises(InputError, match="rating"):
        render.profiler_input("amazon", [(fields, AMAZON_REVIEW | {"rating": None})])
    with pytest.raises(InputError, match="'text_concise'"):
        render.profiler_input("goodreads", [({"categories": []}, BOOK_REVIEW)])


# ---------------------------------------------------------------------------------------------------------------------
# Equality with the benchmark's linking package (by file path) on seeded random records
# ---------------------------------------------------------------------------------------------------------------------
_WORDS = ["Tom &amp; Jerry", "<b>bold</b>", "N/A", "--", "Unknown", "caf\u00c3\u00a9", "don\u00e2\u20ac\u2122t",
          "zero\u200bwidth", " spaced  out ", "line\nbreak", "tab\there", "\\\"quoted\\\"", "x", "", "9.9", "12.50",
          "from 3.40", '["a", "b"]', "Jane Doe (Actor), N/A (Director)", "-", "a" * 30, "Rock", "\u05d0\u200e"]


def _text(rng: random.Random, n: int = 4) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(0, n)))


def _random_product(rng: random.Random) -> dict:
    record = {"parent_asin": f"B{rng.randint(0, 99)}", "title": rng.choice([None, _text(rng)]),
              "main_category": rng.choice([None, _text(rng, 2)]), "store": rng.choice([None, _text(rng, 2)]),
              "price": rng.choice([None, _text(rng, 1), rng.randint(1, 99)]),
              "categories": [_text(rng, 2) for _ in range(rng.randint(0, 3))],
              "features": [rng.choice([_text(rng), "x", "N/A"]) for _ in range(rng.randint(0, 5))],
              "description": [_text(rng, 300) for _ in range(rng.randint(0, 3))],
              "details": rng.choice([{}, {"Brand": _text(rng, 2)}, {"brand": "Sony"}])}
    return {k: v for k, v in record.items() if rng.random() > 0.05}


def _random_book(rng: random.Random) -> dict:
    authors = [{"author_id": f"a{rng.randint(0, 3)}"} for _ in range(rng.randint(0, 3))]
    return {"book_id": "1", "title": _text(rng), "authors": authors,
            "description": _text(rng, 30), "publication_year": rng.choice(["", "1999", "2005"]),
            "publication_month": rng.choice(["", "0", "3", "12", "13"]), "num_pages": rng.choice(["", "0", "250"])}


def _random_review(rng: random.Random, source: str) -> dict:
    text = _text(rng, 3000 if rng.random() < 0.1 else 20)
    if source == "amazon":
        return {"rating": float(rng.randint(1, 5)), "title": rng.choice([None, _text(rng, 3), '"q"']), "text": text,
                "helpful_vote": rng.randint(0, 3), "verified_purchase": rng.random() < 0.5}
    return {"rating": rng.randint(0, 5), "review_text": text, "n_votes": rng.choice([None, 0, 7]),
            "n_comments": rng.choice([None, 2])}


@pytest.fixture(scope="module")
def old_linking(benchmark_root: Path):
    """The benchmark's linking package, imported by file path under a private name."""
    name = "_tpb_hf_linking"
    spec = importlib.util.spec_from_file_location(name, benchmark_root / "linking" / "__init__.py",
                                                  submodule_search_locations=[str(benchmark_root / "linking")])
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
        yield {m: importlib.import_module(f"{name}.{m}") for m in ("items", "reviews", "profiles")}
    finally:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


@pytest.mark.benchmark
def test_equal_to_benchmark_linking(old_linking):
    items, reviews, profiles = old_linking["items"], old_linking["reviews"], old_linking["profiles"]
    rng = random.Random(0)
    authors = {"a0": "Unknown", "a1": "Ann &amp; Bo", "a2": " Cy "}
    for _ in range(1000):
        record = _random_product(rng)
        metadata, full, short = items._amazon(record)
        got = render.render_product(record)
        assert (got.metadata, list(got.full)) == (metadata, full)
        assert got.concise == " | ".join(p.replace("\n", " | ").replace("  ", " ") for p in short)
        counts = {rng.choice(["fantasy, paranormal", "fantasy", "romance", "history"]): rng.randint(-2, 9)
                  for _ in range(4)}
        book = _random_book(rng)
        metadata, full, short = items._book(book, authors, {"1": items._genres(dict(counts))})
        got = render.render_book(book, authors, counts)
        assert (got.metadata, list(got.full)) == (metadata, full)
        for source in ("amazon", "goodreads"):
            review = _random_review(rng, source)
            assert render.render_review(source, review) == reviews.render_review(source, review)
            for limit in (5, 50):
                assert (render.render_review(source, review, max_length=limit)
                        == reviews.render_review(source, review, max_review_length=limit))
    for source in ("amazon", "goodreads"):
        for _ in range(200):
            entries, metadata = [], {}
            for k in range(rng.randint(1, 6)):
                item = (render.render_product(_random_product(rng)) if source == "amazon"
                        else render.render_book(_random_book(rng), authors, {"history": 3, "romance": 1}))
                metadata[f"i{k}"] = dict(item.metadata, text_concise=item.concise,
                                         main_category=item.metadata.get("main_category"))
                entries.append((f"i{k}", _random_review(rng, source)))
            old = [(None, None, None, item, None, row, None, None) for item, row in entries]
            assert (render.profiler_input(source, [(metadata[item], row) for item, row in entries])
                    == profiles._profiler_input(source, old, metadata))
