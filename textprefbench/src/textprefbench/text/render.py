"""One renderer of items, reviews and profiler inputs for the benchmark, linking and the paper.

Ports of the benchmark's linking/{items,reviews,profiles}.py, which reproduce the release text byte for byte (the full
benchmark's `text_full`, `text_concise`, `profiler_input`). Records use the field names and value types of the
upstream JSON Lines files (Goodreads books and reviews, Amazon Reviews 2023 metadata and reviews); a missing value
(None, NaN, `pd.NA`) counts as absent, and integral floats (pandas columns with nulls) are written as integers.
Amazon list and dict fields may also be JSON strings (DuckDB rows): they are parsed strictly (`text.amazon`), never
split into characters. Other list fields given as a string are refused.
"""
from __future__ import annotations

import math
import numbers
import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from textprefbench.datasets import SOURCES
from textprefbench.errors import InputError, IntegrityError
from textprefbench.text import clean
from textprefbench.text.amazon import is_missing, parse_dict, parse_list

if TYPE_CHECKING:
    import pandas as pd

MONTHS = "January February March April May June July August September October November December".split()
GENRE_SHARE = 0.2  # a Goodreads genre is shown when it holds at least this share of the book's shelvings
REVIEW_LENGTH = 10_000
DESCRIPTION_LENGTH = {"concise": 2500, "full": 5000}  # Amazon descriptions, characters
REVIEWS_PART = "- Community User Reviews:\n"  # starts the reviews part of an item text
TAG_REVIEWS = {"goodreads": 5, "amazon": 3}  # community reviews in the text the paper embedded for item tags
# Columns select_reviews reads, per source: text, date, votes.
REVIEW_COLUMNS = {"goodreads": ("review_text", "date_updated", "n_votes"),
                  "amazon": ("text", "timestamp", "helpful_vote")}
# The parts of a profiler input that `text.fit` reads, as the renderers below write them.
CUT = "..."  # ends a shortened text
SECTION = {"goodreads": "User's past books read and reviewed (from oldest to most recent read):",
           "amazon": "User's past products reviewed (from oldest to most recent):"}  # the title before the items
REVIEW_START = " | User's "  # between the item and its review in an item line
REVIEW_TEXT = "Review: "
# The labels of the item parts after title and author or brand in `text_concise` (render_book, render_product)
DETAILS = {"goodreads": ("Genres: ", "Summary: "),
           "amazon": ("Categories: ", "Category: ", "Price: $", "Features: ", "Description: ")}
SHORT_FIELDS = {"goodreads": ("Likes: ", "Comments: "), "amazon": ("Helpful votes: ", "Verified purchase")}
RATING = "User rating: {} (out of 5)"  # the last part of a review in a profiler input


@dataclass(frozen=True)
class RenderedItem:
    """An item rendered for the benchmark.

    `metadata`: the full benchmark's item_metadata fields of the source (books: title, creators, categories,
    description, publication_year, publication_month, num_pages; products: title, creators, categories, description,
    features, price, main_category). `full`: the parts of `text_full` before the reviews. `concise`: `text_concise`.
    """
    metadata: dict
    full: tuple[str, ...]
    concise: str


def _get(record: Mapping, key: str):
    value = record.get(key)
    return None if is_missing(value) else value


def _items(value, field: str) -> list:
    """A list field as a list: missing -> [], arrays (pandas rows) -> their elements; a string is refused."""
    if is_missing(value):
        return []
    if isinstance(value, (str, bytes, bytearray)):
        raise InputError(f"the {field!r} field is a string, not a list: parse JSON columns first (a string is never "
                         "split into characters)")
    return list(value.tolist() if hasattr(value, "tolist") else value)


def _as_written(value):
    """A count or year as the JSON Lines files write it: an integral float (a pandas column with nulls) as an int."""
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        if math.isfinite(value) and float(value).is_integer():
            return int(value)
    return value


def _require(record: Mapping, keys: Sequence[str], what: str) -> None:
    if missing := [key for key in keys if key not in record]:
        raise InputError(f"{what} record has no {', '.join(map(repr, missing))} field: pass the upstream JSON Lines "
                         "fields")


def _check_source(source: str) -> None:
    if source not in SOURCES:
        raise InputError(f"unknown source {source!r}: use one of {', '.join(SOURCES)}")


def _normalized(text):
    return clean.normalise_string(text).replace("\t", " ") if isinstance(text, str) else text


def _field(value, one_line: bool = True, *, amazon: bool = False):
    return clean.clean_string(_normalized(value), one_line=one_line, amazon_field=amazon)


def _integer(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _concise(parts: Sequence[str]) -> str:
    return " | ".join(p.replace("\n", " | ").replace("  ", " ") for p in parts)


def book_genres(counts: Mapping[str, int]) -> list[str]:
    """The genres shown for a book: "fantasy, paranormal" renamed "fantasy"; those with at least GENRE_SHARE of the
    positive shelving counts, most shelved first (ties in input order, the renamed genre last)."""
    counts = dict(counts)
    if "fantasy, paranormal" in counts:
        counts["fantasy"] = counts.pop("fantasy, paranormal")
    total = sum(v for v in counts.values() if v > 0)
    ranked = sorted(counts, key=counts.__getitem__, reverse=True)
    return [k for k in ranked if total and counts[k] / total >= GENRE_SHARE]


def render_book(record: Mapping, authors: Mapping[str, str], genre_counts: Mapping[str, int]) -> RenderedItem:
    """A Goodreads book: `record` from goodreads_books_*.jsonl, `authors` author_id -> name, `genre_counts` the
    book's `genres` of goodreads_book_genres_initial.jsonl."""
    _require(record, ("title", "authors", "description", "publication_year"), "Goodreads book")
    names = [authors[a["author_id"]] for a in _items(record["authors"], "authors") if a["author_id"] in authors]
    names = [_field(name) for name in names if name.strip() != "Unknown"]
    title = _field(_get(record, "title") or None)
    categories = [_field(g) for g in book_genres(genre_counts)]
    desc = _field(_get(record, "description"), False)
    year, month, pages = (_integer(_get(record, k)) for k in ("publication_year", "publication_month", "num_pages"))
    # Goodreads uses a zero page count to indicate that the page count is unknown.
    metadata = dict(title=title, creators=names, categories=categories, description=desc,
                    publication_year=year, publication_month=month, num_pages=pages or None)
    full = [f"Title: {title}", "Author(s): " + (", ".join(names) if names else "Unknown")]
    short = full.copy()
    if published := _get(record, "publication_year"):
        prefix = MONTHS[month - 1] + " " if month and 1 <= month <= 12 else ""
        full.append(f"Published: {prefix}{_as_written(published)}")
    if pages:
        full.append(f"Pages: {pages}")
    if categories:
        for parts in (full, short):
            parts.append("Genres: " + ", ".join(categories))
    if desc:
        full.append("Summary:\n" + desc.strip())
        short.append("Summary: " + desc.replace("\n", " ").replace("   ", " ").strip())
    return RenderedItem(metadata, tuple(full), _concise(short))


def _product_field(value, one_line: bool = True):
    return _field(value, one_line, amazon=True)


def _brand(record: Mapping, details: Mapping) -> str | None:
    """The first of details Brand, details brand and store that is not a placeholder, as its byline name."""
    for name in (details.get("Brand"), details.get("brand"), _get(record, "store")):
        if name and str(_normalized(name)).strip() not in clean.PLACEHOLDERS | {"Unknown"}:
            if brand := clean.clean_byline(_product_field(str(name))):
                return brand
    return None


def _price(value) -> str | None:
    price = _product_field(str(value)) if value is not None and re.search(r"[0-9]", str(value)) else None
    if price and clean.ONE_DECIMAL_PRICE.fullmatch(price):
        price += "0"
    return price


def _features(values: list[str]) -> list[str]:
    features = [_product_field(s) for s in values if _normalized(s).strip() not in clean.PLACEHOLDERS]
    features = clean.expand_json_features(features)
    if len(features) >= 4 and all(len(s) == 1 for s in features):
        features = [", ".join(features)]
    return [v for v in features if v.strip() not in clean.MISSING_MARKERS]


def _description(values: list[str]) -> list[str]:
    if _normalized("\n".join(values)).strip() in clean.PLACEHOLDERS | {"."}:
        return []
    desc = [s for s in (_product_field(v, False) for v in values) if s]
    return [] if "\n".join(desc).strip() in clean.MISSING_MARKERS else desc


def _cut(value: str, limit: int) -> str:
    return value[:limit - len(CUT)].rstrip() + CUT if len(value) > limit else value


def render_product(record: Mapping) -> RenderedItem:
    """An Amazon product: `record` from meta_*.jsonl (or a DuckDB row of it: JSON strings are parsed strictly)."""
    title = _product_field(_get(record, "title"))
    if title in clean.MISSING_MARKERS:
        title = None
    brand = _brand(record, parse_dict(record.get("details"), field="details"))
    main = _product_field(_get(record, "main_category"))
    categories = [s for s in map(_product_field, parse_list(record.get("categories"), field="categories")) if s]
    price = _price(_get(record, "price"))
    features = _features(parse_list(record.get("features"), field="features"))
    desc = _description(parse_list(record.get("description"), field="description"))
    metadata = dict(title=title, creators=[brand] if brand else [], categories=categories,
                    description="\n".join(desc) or None, features=features, price=price, main_category=main)
    full = [f"Title: {title}"] if title else []
    if brand:
        full.append(f"Brand: {brand}")
    if categories:
        full.append("Categories: " + ", ".join(categories))
    elif main:
        full.append(f"Category: {main}")
    if price is not None:
        full.append(f"Price: ${price}")
    short = full.copy()
    if features:
        short.append("Features: " + "; ".join(features[:3]))
        full.append("Features:\n" + "\n".join("  - " + f for f in features))
    if desc:
        value = " ".join(desc).strip().replace("\n", " ").replace("   ", " ")
        short.append("Description: " + _cut(value, DESCRIPTION_LENGTH["concise"]))
        full.append("Description:\n" + _cut(value, DESCRIPTION_LENGTH["full"]))
    return RenderedItem(metadata, tuple(full), _concise(short))


def render_item(source: str, record: Mapping, **context) -> RenderedItem:
    """`render_book(record, **context)` (context: authors, genre_counts) or `render_product(record)`."""
    _check_source(source)
    if source == "goodreads":
        if set(context) != {"authors", "genre_counts"}:
            raise InputError("a Goodreads book needs exactly the context authors= and genre_counts=")
        return render_book(record, context["authors"], context["genre_counts"])
    if context:
        raise InputError(f"an Amazon product takes no context, got {', '.join(sorted(context))}")
    return render_product(record)


def _amazon_review(record: Mapping, text: str | None, title: str | None) -> list[str]:
    if (rating := _get(record, "rating")) is None:
        raise InputError("an Amazon review has no rating: every Amazon review needs one")
    parts = []
    if title or text:
        prefix = f"[{title}] " if title else ""
        parts.append(f"{REVIEW_TEXT}{prefix}{text or ''}".rstrip())
    votes_label, verified = SHORT_FIELDS["amazon"]
    if votes := _get(record, "helpful_vote"):
        parts.append(f"{votes_label}{_as_written(votes)}")
    if _get(record, "verified_purchase"):
        parts.append(verified)
    parts.append(RATING.format(f"{rating:.0f}"))
    return parts


def _goodreads_review(record: Mapping, text: str | None) -> list[str]:
    parts = [f"{REVIEW_TEXT}{text}"] if text else []
    for key, label in zip(("n_votes", "n_comments"), SHORT_FIELDS["goodreads"]):
        if (count := _get(record, key)) is not None:
            parts.append(f"{label}{int(count)}")
    if (rating := _get(record, "rating")) is not None:
        parts.append(RATING.format(int(rating)))
    return parts


def render_review(source: str, record: Mapping, *, max_length: int | None = REVIEW_LENGTH) -> str:
    """One review, for an item's community reviews or a profiler input; text longer than `max_length` characters is
    cut to `max_length` with "..." (None: never cut)."""
    _check_source(source)
    if max_length is not None and max_length < 3:
        raise InputError(f"max_length must be at least 3 or None, not {max_length!r}")
    amazon = source == "amazon"
    _require(record, ("text", "rating") if amazon else ("review_text",), f"{source} review")
    text, title = clean.clean_review_fields(source, _get(record, "text" if amazon else "review_text"),
                                            _get(record, "title"))
    if text:
        text = text.strip().replace("\n", " ").replace("   ", " ")
        if max_length is not None:
            text = _cut(text, max_length)
    return " | ".join(_amazon_review(record, text, title) if amazon else _goodreads_review(record, text))


def item_text(item: RenderedItem, reviews: Sequence[str] = ()) -> str:
    """`text_full`: one "- {part};" line per part, then "Community User Reviews:" with numbered reviews (rendered by
    `render_review`) only when there are some."""
    return _join_reviews("\n".join(f"- {p};" for p in item.full), _review_list(reviews))


def _review_list(reviews: Sequence[str]) -> list[str]:
    """`reviews` as a list (numpy arrays and Series too); InputError for one string."""
    if isinstance(reviews, str):
        raise InputError("reviews must be a sequence of rendered reviews, not one string")
    return list(reviews)


def _reviews_part(reviews: Sequence[str]) -> str:
    """The "Community User Reviews:" part of an item text (before its "- " and ";")."""
    return "Community User Reviews:\n" + "\n".join(f"\t{n}. {review}." for n, review in enumerate(reviews, 1))


def _join_reviews(head: str, reviews: list[str]) -> str:
    if not reviews:
        return head
    return (head + "\n" if head else "") + f"- {_reviews_part(reviews)};"


def split_item_text(text_full: str) -> tuple[str, list[str]]:
    """(the text without its reviews, the rendered community reviews in display order): the inverse of
    `item_text`. IntegrityError unless the two give `text_full` back."""
    if not isinstance(text_full, str):
        raise InputError(f"an item text must be a string, not {type(text_full).__name__}")
    head, reviews = text_full, []
    if text_full.startswith(REVIEWS_PART):
        start = 0
    elif (found := text_full.rfind("\n" + REVIEWS_PART)) >= 0:
        start = found + 1
    else:
        start = -1
    if start >= 0:  # the last reviews part: a review is one line, so none holds one
        block = text_full[start + len(REVIEWS_PART):]
        lines = block[:-1].split("\n")  # without the final ";"
        if not (block.endswith(".;") and all(line.startswith(f"\t{n}. ") and line.endswith(".")
                                             for n, line in enumerate(lines, 1))):
            raise IntegrityError("an item text has a reviews part that item_text does not write: rebuild the item "
                                 "text with `textprefbench link items`")
        head = text_full[:max(start - 1, 0)]
        reviews = [line[len(f"\t{n}. "):-1] for n, line in enumerate(lines, 1)]
    if _join_reviews(head, reviews) != text_full:
        raise IntegrityError("an item text does not split into its parts and reviews: rebuild the item text with "
                             "`textprefbench link items`")
    return head, reviews


def concise_item_text(text_concise: str, reviews: Sequence[str]) -> str:
    """The paper's concise text with community reviews (`AmazonProduct.describe(concise=True,
    max_reviews=len(reviews))`): `text_concise`, then the reviews part with each line break as " | " and double
    spaces made single. No reviews: `text_concise` (the release drops the paper's "N/A (no reviews found)" part)."""
    reviews = _review_list(reviews)
    if not reviews:
        return text_concise
    part = _concise([_reviews_part(reviews)])  # text_concise is joined already: not rewritten again
    return f"{text_concise} | {part}" if text_concise else part


def tag_text(source: str, text_full: str, text_concise: str | None = None) -> str:
    """The item text the paper embedded to tag an item: Goodreads `text_full` (`Book.describe(max_reviews=5)`);
    Amazon `text_concise` with the first TAG_REVIEWS["amazon"] community reviews of `text_full`
    (`AmazonProduct.describe(concise=True, max_reviews=3)`)."""
    _check_source(source)
    if source == "goodreads":
        return text_full
    if not isinstance(text_concise, str):
        raise InputError("an Amazon tag text needs text_concise (item_metadata): run `textprefbench link items`")
    return concise_item_text(text_concise, split_item_text(text_full)[1][:TAG_REVIEWS[source]])


def select_reviews(reviews: pd.DataFrame, *, source: str, max_reviews: int = 5,
                   exclude_users: Collection[str] = ()) -> pd.DataFrame:
    """The community reviews shown with an item (the paper's rule): rows with a non-empty text and a date, not by
    `exclude_users`, most votes first (missing votes = 0; ties in row order), at most `max_reviews`.

    Columns read: user_id and, per source, REVIEW_COLUMNS. Returns those rows of `reviews` in display order."""
    import numpy as np
    import pandas as pd

    _check_source(source)
    if isinstance(exclude_users, str):
        raise InputError("exclude_users must be a collection of user ids, not one string")
    if not isinstance(max_reviews, numbers.Integral) or max_reviews < 0:
        raise InputError(f"max_reviews must be a non-negative integer, not {max_reviews!r}")
    text_column, date_column, vote_column = REVIEW_COLUMNS[source]
    if missing := [c for c in ("user_id", text_column, date_column, vote_column) if c not in reviews.columns]:
        raise InputError(f"{source} reviews have no column {', '.join(map(repr, missing))}")
    texts = reviews[text_column].to_numpy(dtype=object)
    shown = np.fromiter((isinstance(v, str) and v != "" for v in texts), dtype=bool, count=len(texts))
    shown &= reviews[date_column].notna().to_numpy()
    if len(exclude_users):
        shown &= ~reviews["user_id"].isin(list(exclude_users)).to_numpy()
    votes = pd.to_numeric(reviews[vote_column], errors="coerce").fillna(0).to_numpy(dtype=float)
    rows = np.flatnonzero(shown)
    rows = rows[np.argsort(-votes[rows], kind="stable")][:max_reviews]
    return reviews.iloc[rows]


def _summary(ratings: Mapping[str, list], singular: str, plural: str, action: str, noun: str) -> str:
    # Stable sorting breaks equal counts by first appearance in the profile.
    top = sorted(ratings, key=lambda name: -len(ratings[name]))[:3]
    label = plural + " are" if len(top) > 1 else singular + " is"
    lines = [f"Their most {action} {label} {', '.join(top)}:"]
    for name in top:
        values = ratings[name]
        title = name.capitalize() if singular == "genre" else name
        lines.append(f"- {title}: User {action} {len(values)} {noun}(s), "
                     f"and gave an average star rating of {sum(values) / len(values):.1f}.")
    return "\n".join(lines)


def profiler_input(source: str, entries: Sequence[tuple[Mapping, Mapping]]) -> str:
    """The profiler input of one user: a stats header, then one line per reviewed item, oldest first.

    `entries`: (item fields {text_concise, categories, creators, main_category} as in item_metadata, review record),
    in profile order. Amazon categories may be JSON strings (`text.amazon.parse_list`); other list fields must be
    lists."""
    _check_source(source)
    if not entries:
        raise InputError("a profiler input needs at least one reviewed item")
    books = source == "goodreads"
    action, noun = ("read", "book") if books else ("reviewed", "product")
    categories: defaultdict[str, list] = defaultdict(list)
    authors: defaultdict[str, list] = defaultdict(list)
    lines = []
    total = 0
    for fields, row in entries:
        _require(fields, ("text_concise",), "item fields")
        if (rating := _get(row, "rating")) is None:
            raise InputError("a profile review has no rating: the profiler input needs every rating")
        total += rating
        main = _get(fields, "main_category")
        listed = (_items(fields.get("categories"), "categories") if books
                  else parse_list(fields.get("categories"), field="categories"))
        for category in listed or ([main] if main else []):
            categories[category].append(rating)
        if books:
            for author in _items(fields.get("creators"), "creators"):
                authors[author].append(rating)
        lines.append(f"- {fields['text_concise']}{REVIEW_START}{render_review(source, row)}.")
    sections = [f"User has {action} {len(entries)} {noun}s and gave an average rating of "
                f"{total / len(entries):.1f} (out of 5)."]
    if books:
        sections.append(_summary(categories, "genre", "genres", action, noun))
        sections.append(_summary(authors, "author", "authors", action, noun))
    else:
        sections.append(_summary(categories, "category", "categories", action, noun))
    sections.append("\n".join([SECTION[source], *lines]))
    return "\n\n".join(sections)
