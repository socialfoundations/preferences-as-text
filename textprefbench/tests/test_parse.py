"""text.parse: reply splitting, score parsing, the released tag rule and the profile-text rule."""
from __future__ import annotations

import pytest

from textprefbench.text import parse

THINK = "</think>"


@pytest.mark.parametrize("text, marker, expected", [
    ("plain [[7]]", "", ("", "plain [[7]]")),                                     # no marker: the whole reply
    ("thinking [[3]] only", THINK, ("thinking [[3]] only", None)),                # marker never reached: no answer
    ("a</think>b</think> [[8]]", THINK, ("a</think>b", " [[8]]")),                # the last marker counts
    ('a</think> [[6]] then "</think>" quoted', THINK, ("a", ' [[6]] then "</think>" quoted')),
    ("only `</think>` quoted [[2]]", THINK, ("only `</think>` quoted [[2]]", None)),
    ('x"</think> [[4]]', THINK, ('x"', " [[4]]")),                                # one quote is not quoting
    ("r\u201c</think>\u201d [[1]]", THINK, ("r\u201c</think>\u201d [[1]]", None)),  # typographic quotes too
    ("a [/THINK] [[5]]", "[/THINK]", ("a ", " [[5]]")),                           # the marker is literal text
])
def test_split_reply(text, marker, expected):
    assert parse.split_reply(text, marker) == expected


@pytest.mark.parametrize("answer, expected", [
    ("Score: [[7]]", 0.7), ("[[7.5]]", 0.75), ("[[7.]]", 0.7), ("[[0]]", 0.0), ("[[12]]", 1.0),
    ("[[3]] then [[9]]", 0.3),                                   # the first one of the answer
    ("[[ 7 ]]", None), ("[[-1]]", None), ("[7]", None), ("", None), (None, None),
    ("[[" + "9" * 400 + "]]", None),                             # not finite
])
def test_parse_score(answer, expected):
    assert parse.parse_score(answer) == expected


def test_parse_score_is_linear_on_unclosed_digit_runs():
    """A degenerate reply ("[[" then a long digit run with no closing brackets) is parsed in linear time."""
    import time

    start = time.perf_counter()
    for reply in ("[[" + "1" * 200_000, "[[" + "1" * 100_000 + "." + "2" * 100_000, ("[[" + "3" * 1000) * 200):
        assert parse.parse_score(reply) is None
    assert time.perf_counter() - start < 2.0    # a backtracking pattern takes over a minute on the first reply


@pytest.mark.parametrize("text, expected", [
    ("I like books.\n[fantasy, slow burn, found family]", ["fantasy", "slow burn", "found family"]),
    ("Prose.\n[[fantasy, romance]]", ["fantasy", "romance"]),                      # wrapped in a second pair
    ('Prose.\n["fantasy", "dark academia"]', ["fantasy", "dark academia"]),       # JSON string quotes
    ("I like [this] series.\n[x, y]", ["x", "y"]),                               # a bracket in the prose
    ("I like [this] series.", ["this"]),
    ('["say "hi"", b]', ['"say "hi""', "b"]),                                     # inner quotes: kept as written
    ("[]", [""]), ("no list here", None), (None, None),
])
def test_parse_tags(text, expected):
    assert parse.parse_tags(text) == expected


def test_normalise_tag_list():
    tags = [" a\u00a0b ", "zero\u200bwidth", "tab\there", "a b", "", "\u200b", "x\u2028y", "soft\u00adhyphen",
            "Caf\u00e9", "  a  b  ", "emoji \u2764\ufe0f"]
    assert parse.normalise_tag_list(tags) == ["a b", "zerowidth", "tab here", "x y", "softhyphen", "Caf\u00e9",
                                              "a  b", "emoji \u2764\ufe0f"]
    assert parse.normalise_tag_list(parse.normalise_tag_list(tags)) == parse.normalise_tag_list(tags)


def test_profile_tags():
    assert parse.profile_tags("Text.\n[ fantasy , fantasy, \u200b]") == ["fantasy"]
    assert parse.profile_tags("Text.\n[ , ]") is None
    assert parse.profile_tags("no list") is None
    assert parse.profile_tags(None) is None


@pytest.mark.parametrize("text, tags, expected", [
    ("I like it.\n[a, b]", ["a", "b"], "I like it.\n[a, b]"),
    ('I like it.\n["a", "b"]', ["a", "b"], "I like it.\n[a, b]"),                 # JSON list written plainly
    ('I like it.\n["a", "b"]  ', ["a", "b"], "I like it.\n[a, b]"),            # trailing space goes too
    ('I like it.\n["a", "c"]', ["a", "b"], 'I like it.\n["a", "c"]'),             # other entries: kept
    ("No\u00a0break\u202fspaces\u200b.\n[a]", ["a"], "No break spaces.\n[a]"),
    ("Mark\u200e here.\n[a]", ["a"], "Mark here.\n[a]"),
    ("\u05d0 mark\u200e.\n[a]", ["a"], "\u05d0 mark\u200e.\n[a]"),                 # Hebrew text keeps its marks
])
def test_clean_profile_text(text, tags, expected):
    assert parse.clean_profile_text(text, tags) == expected


def test_scoring_rule():
    assert parse.SCORING_RULE == 2
    reasoning, answer = parse.split_reply("hm [[2]] </think>Final: [[9]]", THINK)
    assert parse.parse_score(answer) == 0.9 and parse.parse_score(reasoning) == 0.2


@pytest.mark.benchmark
def test_released_profiles_follow_the_rules(benchmark_root):
    """The released profiles: the tag rule gives their tags, and the profile-text rule leaves their text unchanged."""
    import pyarrow.parquet as pq

    from textprefbench.datasets import DATASETS, SPLITS, table_path

    for dataset in DATASETS:
        for split in SPLITS:
            table = pq.read_table(benchmark_root / table_path(dataset, "profiles", split)).to_pydict()
            pairs = list(zip(table["profile_text"], table["tags"]))
            n_tags = sum(parse.profile_tags(text) != list(tags) for text, tags in pairs)
            n_text = sum(parse.clean_profile_text(text, tags) != text for text, tags in pairs)
            assert (n_tags, n_text) == (0, 0), f"{dataset} {split}: {n_tags} tag lists, {n_text} texts differ"
