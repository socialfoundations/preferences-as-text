"""Fit an over-long profiler input to a token limit, without cutting its end.

A profiler input (`render.profiler_input`) is split into its head (the summary statistics and the section title) and
one entry per reviewed item. Its longest parts are shortened, in this order, until the prompt fits:

- (a) "reviews": the review texts, down to FLOOR characters;
- (b) "details": the item details (genres, summary; categories, price, features, description), down to nothing;
- (c) "short_reviews": the review texts, down to nothing;
- (d) "ratings_only": the reviews' short fields (likes, comments; helpful votes, verified purchase).

Each stage cuts every text of its kind to one common length (only the longest are shortened), the largest that fits,
found by binary search on token counts. Cuts end at a word boundary (none within the cap: a hard cut) with CUT. The
details keep their " | "-separated parts whole, in order; then the next part is cut within its text after the label
(its CUT also stands for the parts after it; a price is not cut), or GAP follows the last part kept (the main part if
no detail is left). Each item line marks the parts left out once: the GAP of an item with no detail left also covers
its review parts left out (the text, the short fields); otherwise these are marked by one CUT part before the fields
that stay ("User's ... | User rating: 4 (out of 5)"). The head, and every item line with its title, author or brand
(an item with neither keeps its first part, such as its categories) and the user's rating, stay in order.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

from textprefbench.errors import InputError, IntegrityError
from textprefbench.text.render import CUT, DETAILS, RATING, REVIEW_START, REVIEW_TEXT, SECTION, SHORT_FIELDS

GAP = f" {CUT}"  # after an item part: the parts after it are left out
FLOOR = 500  # review characters stage (a) keeps: the paper's profiles used reviews of at least 500 characters
WHOLE = ("Price: $",)  # detail parts kept whole or left out: a cut price would read as another price
_HEADER = re.compile(r"User has (?:read|reviewed) (\d+) (?:books|products) ")


@dataclass(frozen=True)
class Entry:
    """One reviewed item of a profiler input: "- {main} | {details} | User's Review: {text} | {fields}." ("" for a
    part that is absent; details CUT: all left out, written as GAP after the main part)."""
    main: str  # title and author or brand, else the first item part
    details: str
    text: str
    fields: str  # the short fields and the rating

    def line(self) -> str:
        item = self.main + GAP if self.details == CUT else " | ".join(filter(None, (self.main, self.details)))
        review = f"{REVIEW_TEXT}{self.text} | {self.fields}" if self.text else self.fields
        return f"- {item}{REVIEW_START}{review}."


def _review_pattern(source: str) -> re.Pattern:
    """A review as `render.render_review` writes it in a profiler input, its text read lazily so that the short
    fields are read from the end."""
    number = "-?[0-9]+"
    fields = "".join(f"(?:{re.escape(label)}{number if label.endswith(': ') else ''} \\| )?"
                     for label in (CUT, *SHORT_FIELDS[source]))  # CUT: review parts left out (fitted inputs)
    rating = re.escape(RATING).replace(r"\{\}", number)
    return re.compile(f"(?:{re.escape(REVIEW_TEXT)}(?P<text>.+?) \\| )?(?P<fields>{fields}{rating})\\.")


def _details_pattern(source: str) -> re.Pattern:
    """Where the item details start: " | " before a DETAILS label, or a final GAP (fitted inputs: details left out)."""
    return re.compile(f" \\| (?={'|'.join(map(re.escape, DETAILS[source]))})| (?={re.escape(CUT)}\\Z)")


def _entry(line: str, review: re.Pattern, details: re.Pattern) -> Entry:
    """The review starts at the last REVIEW_START whose remainder is a review: a description may hold one too."""
    end = len(line)
    while (start := line.rfind(REVIEW_START, 0, end)) >= 0:
        if found := review.fullmatch(line, start + len(REVIEW_START)):
            item = line[2:start]
            split = details.search(item)
            main, rest = (item[:split.start()], item[split.end():]) if split else (item, "")
            return Entry(main, rest, found["text"] or "", found["fields"])
        end = start
    raise IntegrityError("an item line has no review")


def split_input(source: str, text: str) -> tuple[str, list[Entry]]:
    """(head, entries) of a profiler input; IntegrityError unless `join_input` gives `text` back."""
    marker = f"\n\n{SECTION[source]}\n"
    end = text.rfind(marker)
    count = _HEADER.match(text)
    if end < 0 or count is None:
        raise IntegrityError("a profiler input has no stats header or no section title")
    head, lines = text[:end + len(marker)], text[end + len(marker):].split("\n")
    if len(lines) != int(count[1]) or not all(line.startswith("- ") for line in lines):
        raise IntegrityError("a profiler input has another number of item lines than its header says")
    review, details = _review_pattern(source), _details_pattern(source)
    entries = [_entry(line, review, details) for line in lines]
    if join_input(head, entries) != text:
        raise IntegrityError("a profiler input does not split into its parts")
    return head, entries


def join_input(head: str, entries: list[Entry]) -> str:
    return head + "\n".join(entry.line() for entry in entries)


def shorten(text: str, cap: int) -> str:
    """`text` if it has at most `cap` characters; else its longest start of at most `cap - len(CUT)` characters that
    ends before a space (no space: a hard cut), without a trailing " |", with CUT. "" if nothing is left."""
    if len(text) <= cap:
        return text
    room = cap - len(CUT)
    if room < 1:
        return ""
    space = text.rfind(" ", 0, room + 1)
    kept = (text[:space] if space > 0 else text[:room]).rstrip(" |")
    return kept + CUT if kept else ""


def _shorten_details(details: str, cap: int, labels: tuple[str, ...]) -> str:
    """`details` if it has at most `cap` characters. Else its first " | "-separated parts that fit whole, then the next
    part with its text after the label shortened (not a WHOLE part), if some is left, else GAP after the parts kept
    (CUT if none)."""
    if len(details) <= cap:
        return details
    parts, whole = details.split(" | "), 0
    while len(" | ".join(parts[:whole + 1]) + GAP) <= cap:
        whole += 1
    kept, part = " | ".join(parts[:whole]), parts[whole]
    label = next((label for label in labels if part.startswith(label)), "")
    # Below len(part): the part is always cut, so its CUT marks the parts after it.
    room = min(cap - len(f"{kept} | ") if kept else cap, len(part) - 1)
    if label not in WHOLE and (text := shorten(part[len(label):], room - len(label))):
        return f"{kept} | {label}{text}" if kept else label + text
    kept = kept.rstrip(" |")
    return kept + GAP if kept else CUT


def _shortened(entry: Entry, review_cap: int | None, detail_cap: int | None, ratings_only: bool,
               labels: tuple[str, ...]) -> Entry:
    """`entry` with its review text and details shortened to these caps (None: kept) and, with `ratings_only`, only
    the rating of its fields. Review parts left out entirely get a CUT part before the fields, unless the GAP this
    fit adds after an item with no detail left marks them (an item text that ends with GAP reads as such an item)."""
    details = entry.details if detail_cap is None else _shorten_details(entry.details, detail_cap, labels)
    text = entry.text if review_cap is None else shorten(entry.text, review_cap)
    fields = entry.fields.rpartition(" | ")[2] if ratings_only else entry.fields
    left_out = (entry.text and not text) or fields != entry.fields
    marked = details == CUT and entry.details != CUT  # by the GAP this fit adds
    return Entry(entry.main, details, text, f"{CUT} | {fields}" if left_out and not marked else fields)


@dataclass(frozen=True)
class Fit:
    """A fitted profiler input: `text`, the tokens of the prompt before and after, the stage reached and the
    character caps of the review texts and item details (None: none of that kind shortened)."""
    text: str
    tokens: int
    fitted_tokens: int
    stage: str
    review_chars: int | None
    detail_chars: int | None

    def record(self) -> dict:
        """Everything but the text."""
        return {key: value for key, value in asdict(self).items() if key != "text"}


class TooLong(InputError):
    """Even the shortest form of the input exceeds the limit; `tokens`: its tokens."""

    def __init__(self, tokens: int, limit: int, items: int) -> None:
        super().__init__(f"the profiler input needs {tokens} tokens even with no review text, no item details and only "
                         f"ratings ({items} items), over the limit of {limit}")
        self.tokens = tokens


def _search(fits: Callable[[int], bool], low: int, high: int) -> int:
    """The cap a binary search finds between `low` (fits) and `high` (does not)."""
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low


def fit_input(source: str, text: str, limit: int, count: Callable[[str], int], tokens: int | None = None) -> Fit | None:
    """The profiler input shortened until `count` (the tokens of the prompt that holds it) is at most `limit`; None if
    it fits already. `tokens`: `count(text)`, if known. TooLong if no form fits, IntegrityError if the input does not
    split into its parts."""
    tokens = count(text) if tokens is None else tokens
    if tokens <= limit:
        return None
    head, entries = split_input(source, text)
    counts: dict[tuple, tuple[str, int]] = {}

    def form(reviews: int | None, details: int | None = None, ratings_only: bool = False) -> tuple[str, int]:
        if (key := (reviews, details, ratings_only)) not in counts:
            found = join_input(head, [_shortened(entry, *key, DETAILS[source]) for entry in entries])
            counts[key] = found, count(found)
        return counts[key]

    def fits(*caps, **flags) -> bool:
        return form(*caps, **flags)[1] <= limit

    longest_review = max(len(entry.text) for entry in entries)
    longest_details = max(len(entry.details) for entry in entries)
    caps: tuple[int, int | None]
    if longest_review > FLOOR and fits(FLOOR):
        stage, caps = "reviews", (_search(fits, FLOOR, longest_review), None)
    elif fits(FLOOR, 0):
        stage, caps = "details", (FLOOR, _search(lambda cap: fits(FLOOR, cap), 0, longest_details))
    elif fits(0, 0):
        low = len(CUT) + 1  # the smallest cap that keeps a cut text: below it, every text over the cap is left out
        cap = _search(lambda cap: fits(cap, 0), low, min(longest_review, FLOOR)) if fits(low, 0) else 0
        stage, caps = "short_reviews", (cap, 0)
    elif fits(0, 0, ratings_only=True):
        stage, caps = "ratings_only", (0, 0)
    else:
        raise TooLong(form(0, 0, ratings_only=True)[1], limit, len(entries))
    fitted, fitted_tokens = form(*caps, ratings_only=stage == "ratings_only")
    review_chars, detail_chars = (None if cap is None or cap >= length else cap
                                  for cap, length in zip(caps, (longest_review, longest_details)))
    return Fit(fitted, tokens, fitted_tokens, stage, review_chars, detail_chars)
