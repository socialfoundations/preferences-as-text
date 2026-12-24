"""Fitting over-long profiler inputs to a token limit (`text.fit`) on synthetic users rendered by
`render.profiler_input`, with characters as tokens."""
import dataclasses
import itertools

import pytest

from textprefbench.errors import IntegrityError
from textprefbench.text import fit, render
from textprefbench.text.fit import FLOOR, Entry


def words(n: int, seed: int = 0) -> str:
    """About `n` characters of words."""
    return " ".join(f"w{seed}x{k}" for k in range(n // 6 + 1))[:n].strip()


def book(i: int, *, summary: int = 60, genres: bool = True) -> dict:
    record = {"book_id": str(i), "title": f"Book {i}", "authors": [{"author_id": "a", "role": ""}],
              "description": words(summary, i) if summary else None, "publication_year": "2001"}
    item = render.render_book(record, {"a": f"Author {i % 2}"}, {"fantasy": 9, "history": 1} if genres else {})
    return item.metadata | {"text_concise": item.concise}


def book_review(length: int, rating: int = 4, **fields) -> dict:
    return {"rating": rating, "review_text": words(length, rating) if length else None, **fields}


def product(i: int, **changes) -> dict:
    record = {"parent_asin": str(i), "title": f"Thing {i}", "main_category": "Toys", "store": f"Maker {i}",
              "price": "9.99", "categories": ["Toys", "Games"], "features": ["Small", "Red"],
              "description": [words(80, i)], "details": {}} | changes
    item = render.render_product(record)
    return item.metadata | {"text_concise": item.concise}


def product_review(length: int, rating: float = 5.0, **fields) -> dict:
    return {"rating": rating, "title": None, "text": words(length, int(rating)) if length else None, **fields}


def goodreads_user(reviews=(600, 2000, 3000), summary=60) -> str:
    """A rendered profiler input with one book per review length."""
    entries = [(book(i, summary=summary), book_review(n, 1 + i % 5, n_votes=i, n_comments=0))
               for i, n in enumerate(reviews)]
    return render.profiler_input("goodreads", entries)


SHORT = [{}, {"n_votes": 3}, {"n_comments": 1}, {"n_votes": 0, "n_comments": 2}]
AMAZON_SHORT = [{}, {"helpful_vote": 4}, {"verified_purchase": True}, {"helpful_vote": 1, "verified_purchase": True}]
PRODUCTS = [{}, {"title": None}, {"store": None}, {"title": None, "store": None}, {"categories": []},
            {"categories": [], "main_category": None}, {"price": None}, {"features": []}, {"description": []},
            {"title": None, "store": None, "categories": [], "main_category": None, "price": None, "features": [],
             "description": []}]
USERS = {
    "books": ("goodreads", render.profiler_input("goodreads", [
        (book(i, summary=summary, genres=genres), book_review(length, **short))
        for i, (summary, genres, length, short) in enumerate(itertools.product((0, 90), (False, True), (0, 40),
                                                                               SHORT))])),
    "products": ("amazon", render.profiler_input("amazon", [
        (product(i, **changes), product_review(length, **short) | ({"title": "Nice"} if i % 3 == 0 else {}))
        for i, (changes, length, short) in enumerate(itertools.product(PRODUCTS, (0, 50), AMAZON_SHORT))])),
}


@pytest.mark.parametrize("name", USERS)
def test_split_and_join_give_the_input_back(name):
    source, text = USERS[name]
    head, entries = fit.split_input(source, text)
    assert fit.join_input(head, entries) == text
    assert head.endswith(render.SECTION[source] + "\n") and len(entries) == text[len(head):].count("\n") + 1
    assert all(entry.fields.rpartition(" | ")[2].startswith("User rating: ") for entry in entries)
    assert all(not entry.main or entry.main.startswith(("Title: ", "Brand: ", *render.DETAILS[source]))
               for entry in entries)
    assert all(entry.main or not entry.details for entry in entries)  # no title or brand: the first part is the main
    assert all(not entry.details or entry.details.startswith(render.DETAILS[source]) for entry in entries)
    if source == "goodreads":
        assert {entry.main.partition(" | ")[2] for entry in entries} == {"Author(s): Author 0", "Author(s): Author 1"}


@pytest.mark.parametrize("edit", [
    lambda text: text.replace("(out of 5).\n- Title", "(out of 5)\n- Title", 1),  # an item line without its "."
    lambda text: text.replace(render.SECTION["goodreads"], "Books:"),
    lambda text: text.replace("User has read 3 books", "User has read 4 books"),
    lambda text: text.replace(" | User's Review: ", " | Review: ", 1),
])
def test_an_input_that_does_not_split_is_refused(edit):
    with pytest.raises(IntegrityError):
        fit.split_input("goodreads", edit(goodreads_user()))


def test_shorten():
    text = "alpha beta gamma delta"
    assert fit.shorten(text, 22) == text and fit.shorten(text, 100) == text
    assert fit.shorten(text, 16) == "alpha beta..." and fit.shorten(text, 13) == "alpha beta..."
    assert fit.shorten(text, 12) == "alpha..."
    assert fit.shorten("abcdefghij", 8) == "abcde..."  # no space: a hard cut
    assert fit.shorten("alpha | beta gamma", 12) == "alpha..." and fit.shorten("alpha || beta", 12) == "alpha..."
    assert fit.shorten(text, 3) == "" and fit.shorten(text, 0) == ""
    for cap in range(25):
        found = fit.shorten(text, cap)
        assert len(found) <= cap and (found == text or found == "" or found.endswith(render.CUT))


DETAILS = "Genres: Fantasy, Romance | Summary: a long story | told twice"


@pytest.mark.parametrize(("cap", "expected"), [
    (99, DETAILS), (len(DETAILS), DETAILS),
    (54, "Genres: Fantasy, Romance | Summary: a long story ..."),  # whole parts, then the marker
    (40, "Genres: Fantasy, Romance | Summary: a..."),  # the last kept part cut at a word
    (31, "Genres: Fantasy, Romance ..."),  # "Summary:..." would keep only its label
    (27, "Genres: Fantasy,..."), (24, "Genres: Fantasy,..."),  # a part that fits whole but leaves no room for a marker
    (9, "..."), (0, "..."),  # "Genres:..." would keep only its label: all left out
])
def test_details_keep_whole_parts_and_cut_only_the_last(cap, expected):
    assert fit._shorten_details(DETAILS, cap, render.DETAILS["goodreads"]) == expected
    assert fit._shorten_details("", cap, render.DETAILS["goodreads"]) == ""


def test_details_with_an_empty_part_end_without_a_separator():
    labels = render.DETAILS["goodreads"]
    details = "Summary: a b | | c d e f"  # a line break of the summary left an empty part
    assert [fit._shorten_details(details, cap, labels) for cap in (23, 20, 19)] == [
        "Summary: a b | | c d...", "Summary: a b ...", "Summary: a b ..."]
    assert fit._shorten_details("Genres: x | | | yyyyyy zzzzzz", 17, labels) == "Genres: x ..."


@pytest.mark.parametrize("text", ["x" * 50, "x" * 30 + " and more words"])
def test_a_detail_part_with_a_long_first_word_is_cut_hard(text):
    labels = render.DETAILS["goodreads"]
    details = "Summary: " + text
    assert fit._shorten_details(details, 12, labels) == fit.CUT  # no character past the label would be left
    for cap in range(13, len(details)):
        found = fit._shorten_details(details, cap, labels)
        assert found == "Summary: " + fit.shorten(text, cap - len("Summary: ")) and found.endswith(render.CUT)
    assert [fit._shorten_details(details, cap, labels) for cap in (13, 41)] == [
        "Summary: x...", "Summary: " + "x" * 29 + "..."]  # within the first word: a hard cut


def test_a_price_is_kept_whole_or_left_out():
    labels = render.DETAILS["amazon"]
    details = "Categories: Toys | Price: $129.99 | Features: Small"
    assert {fit._shorten_details(details, cap, labels) for cap in range(len("Categories: Toys ..."), 40)} == {
        "Categories: Toys ...", "Categories: Toys | Price: $129.99 ..."}


def _clean_details(old: str, new: str, labels: tuple[str, ...]) -> None:
    """`new` keeps the parts of `old` whole and in order, then at most one part cut (with text past its label) or CUT;
    never a dangling separator or a bare label."""
    if new == old:
        return
    *whole, last = new.split(" | ")
    parts = old.split(" | ")
    assert whole == parts[:len(whole)] and len(whole) < len(parts) and last.endswith(render.CUT)
    assert "|" + render.CUT not in new and "| " + render.CUT not in new
    if last[:-len(fit.GAP)] == parts[len(whole)]:  # whole parts, then GAP
        assert len(whole) + 1 < len(parts)
    elif last != render.CUT:  # the last kept part cut
        part = parts[len(whole)]
        label = next((label for label in labels if part.startswith(label)), "")
        assert part.startswith(last[:-len(render.CUT)]) and len(last) - len(render.CUT) > len(label)


@pytest.mark.parametrize("name", USERS)
def test_details_are_cut_cleanly_at_every_cap(name):
    source, text = USERS[name]
    _, entries = fit.split_input(source, text)
    for cap in range(max(len(entry.details) for entry in entries) + 2):
        for entry in entries:
            new = fit._shorten_details(entry.details, cap, render.DETAILS[source])
            _clean_details(entry.details, new, render.DETAILS[source])
            assert len(new) <= max(cap, len(render.CUT)) and (new == entry.details or bool(entry.details))


def test_an_item_without_title_or_brand_keeps_its_first_part():
    text = render.profiler_input("amazon", [(product(i, title=None, store=None), product_review(3000))
                                            for i in range(3)])
    head, entries = fit.split_input("amazon", text)
    assert [entry.main for entry in entries] == ["Categories: Toys, Games"] * 3
    found = fit.fit_input("amazon", text, len(head) + 3 * 100, len)
    assert found.detail_chars == 0  # every other part left out
    assert [entry.main for entry in fit.split_input("amazon", found.text)[1]] == ["Categories: Toys, Games"] * 3


def test_a_description_holding_a_review_start_stays_in_the_details():
    text = render.profiler_input("amazon", [(product(0, description=["great | User's Review: stuff"]),
                                             product_review(400))])
    entry = fit.split_input("amazon", text)[1][0]
    assert entry.details.endswith("Description: great | User's Review: stuff") and entry.text == words(400, 5)


def test_an_item_text_ending_with_the_marker_still_marks_its_review_left_out():
    """An item without details whose title ends with " ..." reads as one whose details were left out; its review
    left out gets its own marker."""
    bare = {"store": None, "categories": [], "main_category": None, "price": None, "features": [], "description": []}
    text = render.profiler_input("amazon", [(product(i, title=title, **bare), product_review(900, helpful_vote=3))
                                            for i, title in enumerate(("Plain title", "Cut title ..."))])
    assert [entry.details for entry in fit.split_input("amazon", text)[1]] == ["", render.CUT]
    found = fit.fit_input("amazon", text, 340, len)
    assert found.stage == "short_reviews"
    _check_kept(text, found, "amazon")
    assert [line.count(f"User's {render.CUT} | ") for line in found.text.splitlines()[-2:]] == [1, 1]


def test_an_input_within_the_limit_is_not_changed():
    text = goodreads_user()
    assert fit.fit_input("goodreads", text, len(text), len) is None


def rating(entry: Entry) -> str:
    return entry.fields.rpartition(" | ")[2]


def _check_kept(text: str, found: fit.Fit, source: str = "goodreads") -> tuple[list[Entry], list[Entry]]:
    """The entries before and after; asserts what fitting keeps, and that every part shortened or left out ends with
    CUT."""
    head, before = fit.split_input(source, text)
    fitted_head, after = fit.split_input(source, found.text)
    assert fitted_head == head and len(after) == len(before) and found.text.endswith("(out of 5).")
    assert [entry.main for entry in after] == [entry.main for entry in before]
    assert [rating(entry) for entry in after] == [rating(entry) for entry in before]
    for old, new in zip(before, after):
        assert new.text == old.text or (old.text and (new.text.endswith(render.CUT) or not new.text))
        assert bool(new.details) == bool(old.details)
        _clean_details(old.details, new.details, render.DETAILS[source])
        fields = rating(old) if found.stage == "ratings_only" else old.fields
        left_out = (old.text and not new.text) or fields != old.fields  # one marker: the GAP the fit adds, else
        marked = new.details == render.CUT and old.details != render.CUT  # a CUT part
        assert new.fields == (f"{render.CUT} | {fields}" if left_out and not marked else fields)
    return before, after


def test_long_reviews_are_cut_first_to_one_common_length():
    text = goodreads_user()
    found = fit.fit_input("goodreads", text, len(text) - 1500, len)
    assert (found.stage, found.tokens, found.detail_chars) == ("reviews", len(text), None)
    assert found.fitted_tokens == len(found.text) <= len(text) - 1500 and found.review_chars > FLOOR
    before, after = _check_kept(text, found)
    assert after[0] == before[0]  # the shortest review stays whole
    assert all(len(new.text) <= found.review_chars and new.text.endswith(render.CUT) for new in after[1:])
    assert [new.details for new in after] == [old.details for old in before]
    bigger = fit.join_input(fit.split_input("goodreads", text)[0], [
        dataclasses.replace(old, text=fit.shorten(old.text, found.review_chars + 1)) for old in before])
    assert len(bigger) > len(text) - 1500  # the largest cap that fits
    assert fit.fit_input("goodreads", text, len(text) - 1500, len) == found
    assert found.record() == {"tokens": len(text), "fitted_tokens": len(found.text), "stage": "reviews",
                              "review_chars": found.review_chars, "detail_chars": None}


def _forms(text: str, source: str = "goodreads") -> dict[str, int]:
    """Lengths of the forms at the end of each stage, with the markers of the parts left out."""
    head, entries = fit.split_input(source, text)
    floor = [dataclasses.replace(entry, text=fit.shorten(entry.text, FLOOR)) for entry in entries]
    none = [dataclasses.replace(entry, text="", details=entry.details and render.CUT,
                                fields=f"{render.CUT} | {entry.fields}" if entry.text and not entry.details else
                                entry.fields) for entry in entries]
    return {"reviews": len(fit.join_input(head, floor)),
            "details": len(fit.join_input(head, [dataclasses.replace(entry, details=entry.details and render.CUT)
                                                 for entry in floor])),
            "short_reviews": len(fit.join_input(head, none)),
            "ratings_only": len(fit.join_input(head, [dataclasses.replace(
                entry, fields=rating(entry) if entry.fields == rating(entry) or entry.details else
                f"{render.CUT} | {rating(entry)}") for entry in none]))}


def test_the_stages_follow_one_another():
    text = goodreads_user(reviews=(700, 900, 2600), summary=1500)
    forms = _forms(text)
    found = fit.fit_input("goodreads", text, forms["reviews"] - 1, len)
    longest = max(len(entry.details) for entry in fit.split_input("goodreads", text)[1])
    assert (found.stage, found.review_chars) == ("details", FLOOR) and 0 < found.detail_chars < longest
    _check_kept(text, found)
    found = fit.fit_input("goodreads", text, forms["details"] - 1, len)
    assert (found.stage, found.detail_chars) == ("short_reviews", 0) and 0 <= found.review_chars < FLOOR
    _check_kept(text, found)
    found = fit.fit_input("goodreads", text, forms["short_reviews"] - 1, len)
    assert (found.stage, found.review_chars, found.detail_chars) == ("ratings_only", 0, 0)
    assert found.fitted_tokens == forms["ratings_only"]
    before, after = _check_kept(text, found)
    assert all(entry.fields == rating(entry) and entry.details == render.CUT and not entry.text for entry in after)
    with pytest.raises(fit.TooLong, match="needs .* tokens even with no review text") as refused:
        fit.fit_input("goodreads", text, forms["ratings_only"] - 1, len)
    assert refused.value.tokens == forms["ratings_only"]


def test_a_kind_with_no_text_over_its_cap_is_recorded_as_not_cut():
    text = goodreads_user(reviews=(100, 100, 100), summary=3000)
    found = fit.fit_input("goodreads", text, len(text) - 2000, len)
    assert (found.stage, found.review_chars) == ("details", None) and found.detail_chars > 0
    text = render.profiler_input("goodreads", [(book(i, summary=0, genres=False), book_review(n, n_votes=3))
                                               for i, n in enumerate((600, 2000))])
    found = fit.fit_input("goodreads", text, _forms(text)["short_reviews"] - 1, len)
    assert (found.stage, found.review_chars, found.detail_chars) == ("ratings_only", 0, None)


def test_review_texts_left_out_are_recorded_as_cut_to_nothing():
    """A cap of 1 to len(CUT) leaves out every text over it, as 0 does: recorded as 0."""
    text = render.profiler_input("goodreads", [(book(i, summary=0, genres=False), book_review(600)) for i in range(50)])
    found = fit.fit_input("goodreads", text, _forms(text)["short_reviews"] + 1, len)
    assert (found.stage, found.review_chars, found.fitted_tokens) == ("short_reviews", 0, _forms(text)["short_reviews"])


@pytest.mark.parametrize("name", USERS)
def test_parts_left_out_leave_a_marker(name):
    source, text = USERS[name]
    found = fit.fit_input(source, text, _forms(text, source)["ratings_only"], len)
    assert found.stage == "ratings_only"
    before, after = _check_kept(text, found, source)
    for old, new, line in zip(before, after, found.text.rpartition(render.SECTION[source] + "\n")[2].split("\n")):
        marked = (bool(old.text) or old.fields != rating(old)) and not old.details  # else GAP marks them
        assert line.endswith(f"{render.REVIEW_START}{render.CUT} | {rating(old)}." if marked else
                             f"{render.REVIEW_START}{rating(old)}.")
        assert line.startswith(f"- {old.main}{fit.GAP}{render.REVIEW_START}" if old.details else
                               f"- {old.main}{render.REVIEW_START}")
    assert "|" + render.CUT not in found.text


@pytest.mark.parametrize("name", [*USERS, "long"])
def test_every_stage_cuts_cleanly(name):
    source, text = USERS.get(name) or ("goodreads", goodreads_user(reviews=(700, 900, 2600), summary=1500))
    forms, stages = _forms(text, source), set()
    for limit in range(forms["ratings_only"], len(text), (len(text) - forms["ratings_only"]) // 150 + 1):
        found = fit.fit_input(source, text, limit, len)
        assert found.fitted_tokens == len(found.text) <= limit
        _check_kept(text, found, source)
        stages.add(found.stage)
    assert stages == {"details", "short_reviews", "ratings_only"} | ({"reviews"} if name == "long" else set())
