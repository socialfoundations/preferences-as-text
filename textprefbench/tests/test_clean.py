"""text.clean: the clean rules of the release text, one case per rule, and equality with the benchmark's clean.py."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

from textprefbench.text import clean


@pytest.mark.parametrize("text, expected", [
    ("a\r\nb\rc", "a\nb\nc"),                       # line ends
    ("don\xe2\x80\x99t \x93q\x94", "don’t “q”"),      # UTF-8 read as Latin-1, then Windows-1252 C1 code points
    ("a \x01 b\x02c", "a bc"),                       # control characters
    (None, None), ("", ""), (5, 5),                  # anything that is not a non-empty string is kept
])
def test_normalise_string(text, expected):
    assert clean.normalise_string(text) == expected


@pytest.mark.parametrize("text, one_line, amazon, expected", [
    ("<p>One</p><b>two</b><br/>three", False, False, "One\ntwo\nthree"),
    ("<p>One</p><b>two</b><br/>three", True, False, "One two three"),
    ("a<script type='x'>evil()</script>b", True, False, "ab"),
    ("Tom &amp; Jerry &#39;s &amp;amp; &nbsp x &quo;y&quot; &#x41;", True, False, "Tom & Jerry 's & x \"y\" A"),
    ("&lt;em&gt;hi&lt;/em&gt;", True, False, "hi"),                  # a tag written escaped
    ('He said \\"no\\"', True, False, 'He said "no"'),               # quote escapes only
    ("line\\nnext \\u00e9", False, True, "line\nnext é"),            # Amazon fields: any escape
    ("line\\nnext", False, False, "line\\nnext"),                     # elsewhere: kept
    ("donâ€™t", True, False, "don’t"),                               # mojibake
    ("zero\u200bwidth\u200e mark", True, False, "zerowidth mark"),     # invisible and direction marks
    ("\u05d0\u200e b", True, False, "\u05d0\u200e b"),                 # direction marks kept in Hebrew text
    ("  a \t b\n\nc  ", True, False, "a b c"),
    ("  a \t b\n\nc  ", False, False, "a \t b\n\nc"),
])
def test_clean_string(text, one_line, amazon, expected):
    assert clean.clean_string(text, one_line=one_line, amazon_field=amazon) == expected


def test_clean_string_rules_names_the_changes():
    assert clean.clean_string_rules("<b>x</b> &amp;", one_line=True) == ("x &", ["entities", "markup"])
    assert clean.clean_string_rules(None, one_line=True) == (None, [])


def test_byline_keeps_names_and_drops_placeholders():
    byline = "Jane Doe (Actor), N/A (Director), Bob (Producer) & 0 more Format: DVD"
    assert clean.clean_byline(byline) == "Jane Doe (Actor), Bob (Producer) Format: DVD"
    assert clean.clean_byline("Sony") == "Sony"
    assert clean.clean_byline("none (Artist)") is None
    assert clean.clean_byline(3) == 3


def test_json_string_lists():
    assert clean.json_string_list('["a", 2]') == ["a", "2"]
    assert clean.json_string_list("['x', 'y']") == ["x", "y"]
    for value in ("[true]", "[]", "plain", None, '["a", ["b"]]'):
        assert clean.json_string_list(value) is None
    assert clean.expand_json_features(["a", '["a", "b"]', "c"]) == ["a", "b", "c"]


@pytest.mark.parametrize("source, text, title, expected", [
    ("amazon", "Great\tproduct &amp; fast", '"Five stars"', ("Great product & fast", "Five stars")),
    ("amazon", "x", "'hi'", ("x", "hi")),
    ("amazon", "x", '"A" and "B"', ("x", "“A” and “B”")),
    ("goodreads", "<br>", "t", ("<br>", "t")),        # a review that cleaning would empty keeps its text
])
def test_clean_review_fields(source, text, title, expected):
    assert clean.clean_review_fields(source, text, title) == expected


def test_constants():
    assert "N/A" in clean.PLACEHOLDERS and "--" in clean.MISSING_MARKERS
    assert clean.ONE_DECIMAL_PRICE.fullmatch("9.9") and not clean.ONE_DECIMAL_PRICE.fullmatch("9.99")


_ALPHABET = ("abc XYZ 019 .,;:!?'\"&#<>/\\[]{}()=_-\t\n\r" "\x00\x01\x7f\x85\x93\x94\xa0\xad\xc2\xc3\xa9\xe2\x80\x99"
             "\u200b\u200e\u2028\u05d0\ue000\ufeff\u20ac\u2019\u201c")
_SNIPPETS = ("<p>", "</p>", "<br/>", "<b class='x'>", "&amp;", "&amp;amp;", "&#39;", "&#x41;", "&nbsp", "&quo;", "\\n",
             "\\\"", "\\u00e9", "â€™", "Ã©", "<![CDATA[", "]]>", "<script>x</script>", " & 0 more", " (Actor)",
             '["a", "b"]', "['x']", "N/A", "--")


def _fuzz(rng: random.Random) -> str:
    parts = []
    for _ in range(rng.randint(0, 12)):
        parts.append(rng.choice(_SNIPPETS) if rng.random() < 0.4 else
                     "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(1, 6))))
    return "".join(parts)


@pytest.mark.benchmark
def test_equal_to_benchmark_clean_py(benchmark_root: Path):
    """Every public function equals the benchmark's linking/clean.py on 5,000 seeded fuzz strings."""
    spec = importlib.util.spec_from_file_location("_tpb_hf_clean", benchmark_root / "linking" / "clean.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rng = random.Random(0)
    for _ in range(5000):
        text = _fuzz(rng)
        assert clean.normalise_string(text) == old.normalise_string(text)
        for one_line in (False, True):
            for amazon in (False, True):
                assert (clean.clean_string_rules(text, one_line=one_line, amazon_field=amazon)
                        == old.clean_string_rules(text, one_line=one_line, amazon_field=amazon))
        assert clean.clean_byline(text) == old.clean_byline(text)
        assert clean.json_string_list(text) == old.json_string_list(text)
        assert clean.clean_review_fields("amazon", text, text) == old.clean_review_fields("amazon", text, text)
        assert clean.clean_review_fields("goodreads", text) == old.clean_review_fields("goodreads", text)
