"""The rendering rules that make the item texts differ from the paper's (docs/paper_reproduction.md, "Differences
from the tag"): each one is the benchmark's, kept as it is."""
from __future__ import annotations

from textprefbench.text import render

BOOK = {"book_id": "1", "title": "A Life", "description": "", "publication_year": "",
        "authors": [{"author_id": "a1", "role": ""}, {"author_id": "a2", "role": "Translator"}]}
PRODUCT = {"parent_asin": "B1", "title": "A Film", "main_category": "Movies & TV", "store": "Jane Roe (Actor)",
           "price": None, "categories": [], "features": [], "description": [], "details": {}}


def test_authors_named_unknown_are_left_out():
    assert render.render_book(BOOK, {"a1": "Ann Bo", "a2": "Unknown"}, {}).full[1] == "Author(s): Ann Bo"
    assert render.render_book(BOOK, {"a1": "Unknown", "a2": " Unknown "}, {}).full[1] == "Author(s): Unknown"


def test_a_placeholder_brand_gives_way_to_the_next_source():
    item = render.render_product(PRODUCT | {"details": {"Brand": "Unknown"}})
    assert item.full[1] == "Brand: Jane Roe (Actor)"
    assert render.render_product(PRODUCT | {"details": {"Brand": "None", "brand": "Acme"}}).full[1] == "Brand: Acme"


def test_placeholder_descriptions_are_left_out():
    for value in (".", "nan", "n/a", "None"):
        assert not any(part.startswith("Description") for part in
                       render.render_product(PRODUCT | {"description": [value]}).full)


def test_description_entries_are_cleaned_one_by_one_before_they_are_joined():
    """The paper joined the raw entries ("Rocky (DVD) ]]> Amazon.com"); an entry the clean rules empty is dropped."""
    item = render.render_product(PRODUCT | {"description": ["Rocky (DVD)", "]]>", "Amazon.com"]})
    assert item.full[-1] == "Description:\nRocky (DVD) Amazon.com"


def test_texts_are_cleaned_before_they_are_cut():
    """The paper cut the raw text to the limit; markup no longer counts towards it."""
    text = "word " * 999                                        # 4,995 characters, 5,002 with the markup
    raw = "<b>" + text + "</b>"
    assert len(raw) > render.DESCRIPTION_LENGTH["full"] >= len(text)
    description = render.render_product(PRODUCT | {"description": [raw]}).full[-1]
    assert description == "Description:\n" + text.strip()      # not cut
    review = "<i>" + "a" * (render.REVIEW_LENGTH - 2) + "</i>"
    assert render.render_review("goodreads", {"review_text": review}) == "Review: " + "a" * (render.REVIEW_LENGTH - 2)
