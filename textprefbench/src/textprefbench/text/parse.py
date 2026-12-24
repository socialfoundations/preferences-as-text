"""Score and profile-tag parsing of replies.

Scores (rule 2, `SCORING_RULE`): the answer is the text after the last end-of-reasoning marker (`split_reply`); its
first `[[n]]` divided by 10 and clipped to [0, 1] is the score. With marker "" the answer is the whole reply, which is
the rule of the paper and of the benchmark's `text_llm.py`. Only replies that stopped on their own are scored (the
caller checks `finish_reason`).

Profile tags (the rule of the released profiles): the last innermost bracket pair of the answer, split at commas,
each part stripped and unquoted, then normalised (`normalise_tag_list`).
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

from textprefbench.text.clean import BIDI, INVISIBLE, RTL

SCORING_RULE = 2
MAX_SCORE = 10.0  # the prompts' 0-10 scale
# The answer pattern of the paper and the benchmark, `\[\[([0-9]+[.]?[0-9]*)\]\]`, written with possessive quantifiers:
# it matches the same strings, in linear rather than quadratic time on a long digit run with no closing brackets.
ANSWER = re.compile(r"\[\[(?P<interaction>[0-9]++(?:[.][0-9]*+)?)\]\]")
INNERMOST_BRACKET = re.compile(r"\[([^\[\]]*)\]")
FINAL_PLAIN_LIST = re.compile(r"\[([^\[\]]*)\]\s*$")
NO_BREAK_SPACE = re.compile("[\u00a0\u202f]")
_SPACE_CONTROLS = frozenset({0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x85, 0x2028, 0x2029})
_QUOTE = "[`\"'\u201c\u201d\u2018\u2019]"


def split_reply(text: str, marker: str) -> tuple[str, str | None]:
    """(reasoning, answer). Without the marker there is no answer: a score quoted while reasoning must not count.
    Some models mention it while reasoning, so the last one counts, and none that stands directly between quotes."""
    if not marker:
        return "", text
    escaped = re.escape(marker)
    found = list(re.finditer(f"(?<!{_QUOTE}){escaped}|{escaped}(?!{_QUOTE})", text))
    return (text[:found[-1].start()], text[found[-1].end():]) if found else (text, None)


def parse_score(answer: str | None) -> float | None:
    """The first `[[n]]` of the answer divided by MAX_SCORE and clipped to [0, 1]; None if absent or not finite."""
    match = ANSWER.search(answer or "")
    if match is None:
        return None
    score = float(match.group("interaction")) / MAX_SCORE
    return min(max(score, 0.0), 1.0) if math.isfinite(score) else None


def _unquote(tag: str) -> str:
    """A tag wholly wrapped in one pair of straight double quotes (a JSON string) loses that pair."""
    if len(tag) > 1 and tag[0] == '"' and tag[-1] == '"' and '"' not in tag[1:-1]:
        return tag[1:-1].strip()
    return tag


def _split(comma_separated: str) -> list[str]:
    return [tag.strip() for tag in comma_separated.split(",")]


def parse_tags(text: str | None) -> list[str] | None:
    """The tag list as written: the last innermost `[...]` of the text, split at commas, each part stripped and
    unquoted (empty parts kept); None when the text has no bracket pair."""
    groups = INNERMOST_BRACKET.findall(text or "")
    return [_unquote(tag) for tag in _split(groups[-1])] if groups else None


def _normalise_tag(tag: str) -> str:
    """White space other than U+0020 becomes a space; other control and format characters are removed; stripped."""
    if tag.isascii() and tag.isprintable():
        return tag.strip()
    out = []
    for ch in tag:
        category = unicodedata.category(ch)
        if ch != " " and (ord(ch) in _SPACE_CONTROLS or category == "Zs"):
            out.append(" ")
        elif category not in ("Cc", "Cf"):
            out.append(ch)
    return "".join(out).strip()


def normalise_tag_list(tags: Sequence[str]) -> list[str]:
    """Every tag normalised (invisible and control characters removed, unusual spaces written as a space, stripped);
    empty tags and repeats dropped, the first occurrence kept, order kept."""
    seen: set[str] = set()
    out = []
    for tag in tags:
        new = _normalise_tag(tag)
        if new and new not in seen:
            seen.add(new)
            out.append(new)
    return out


def profile_tags(text: str | None) -> list[str] | None:
    """The released tag rule: `normalise_tag_list(parse_tags(text))`; None when there is no list or it is empty."""
    return normalise_tag_list(parse_tags(text) or []) or None


def clean_profile_text(text: str, tags: Sequence[str]) -> str:
    """The released profile text: the writer's answer with three changes and nothing else.

    Invisible characters are removed (zero-width space, word joiner, byte order mark, soft hyphen, object
    replacement, private use; direction marks unless the text holds Hebrew or Arabic letters); a no-break space
    becomes a space; a final tag list written as a JSON array (`["a", "b"]`) becomes the plain list `[a, b]`, but only
    when its unquoted entries are exactly `tags`.
    """
    new = INVISIBLE.sub("", text)
    if not RTL.search(new):
        new = BIDI.sub("", new)
    new = NO_BREAK_SPACE.sub(" ", new)
    tags = list(tags)
    match = FINAL_PLAIN_LIST.search(new)
    if match is not None:
        written = _split(match.group(1))
        if written != tags and [_unquote(tag) for tag in written] == tags:
            new = new[:match.start()] + "[" + ", ".join(tags) + "]" + new[match.end():]
    return new
