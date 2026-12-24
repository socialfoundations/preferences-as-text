"""text.amazon: the list and dict parsers (cases of the paper's test_amazon_schema and test_amazon_integrity), strict
by default, and the check against lists split into characters."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from textprefbench.errors import InputError, IntegrityError
from textprefbench.text import amazon
from textprefbench.text.amazon import AmazonMetadataError, parse_dict, parse_list

LOGGER = "textprefbench.text.amazon"


@pytest.mark.parametrize("value, expected", [
    ('["CDs & Vinyl","Rock"]', ["CDs & Vinyl", "Rock"]),
    ('["Description paragraph 1","Paragraph 2"]', ["Description paragraph 1", "Paragraph 2"]),
    ("[]", []), (None, []), ("null", []), (float("nan"), []), (pd.NA, []), (np.float32("nan"), []),
    (["a", "b", "c"], ["a", "b", "c"]), (("a",), ["a"]),
    (["a", None, 3, float("nan")], ["a", "3"]),
    (np.array(["x", "y"]), ["x", "y"]), (pd.Series(["x", "y"]), ["x", "y"]),
    ('"Rock"', ["Rock"]), ("123", ["123"]),
    (b'["a","b"]', ["a", "b"]), ('["a",null]', ["a"]),
    ('["only one"]', ["only one"]), ('["R&B","Children\'s Music"]', ["R&B", "Children's Music"]),
])
def test_parse_list(value, expected):
    got = parse_list(value)
    assert got == expected and type(got) is list


@pytest.mark.parametrize("value", ["hello", '{"a":1}', "['CDs & Vinyl', 'Rock']", 3.5, object()])
def test_parse_list_strict_by_default(value):
    with pytest.raises(AmazonMetadataError, match="features") as error:
        parse_list(value, field="features")
    assert isinstance(error.value, InputError)


def test_parse_list_lenient_keeps_the_value_whole(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert parse_list("hello", field="lenient_one", strict=False) == ["hello"]
        assert parse_list('{"a":1}', field="lenient_one", strict=False) == ['{"a":1}']
        value = "['CDs & Vinyl', 'Rock']"
        assert parse_list(value, field="lenient_one", strict=False) == [value]
    assert len(caplog.records) == 3 and all("lenient_one" in r.getMessage() for r in caplog.records)


def test_lenient_warnings_capped_per_field(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        for _ in range(amazon.MAX_WARNINGS + 3):
            parse_list("x y z", field="capped_field", strict=False)
        parse_list("x y z", field="other_field", strict=False)
    fields = [r.getMessage().split("'")[1] for r in caplog.records]
    assert fields == ["capped_field"] * amazon.MAX_WARNINGS + ["other_field"]


def test_nested_lists_always_raise():
    for value in (["a", ["nested"]], '["a", ["nested"]]', ["a", {"b": 1}], [np.array(["x"])]):
        for strict in (True, False):
            with pytest.raises(AmazonMetadataError, match="nested"):
                parse_list(value, strict=strict)


def test_numpy_scalar_elements():
    """Elements of a list made from a numpy array are scalars, not nested values; they come back as plain str."""
    assert parse_list([np.int64(3), np.float64(1.5), np.True_, np.float64("nan")], field="features") == [
        "3", "1.5", "True"]
    assert parse_list([np.datetime64("NaT", "s"), np.array("x")]) == ["x"]               # 0-d arrays are scalars too
    got = parse_list(list(np.array(["a", "b"])))
    assert got == ["a", "b"] and all(type(v) is str for v in got)
    assert all(type(v) is str for v in parse_list(np.array(["a", "b"])))


@pytest.mark.parametrize("value", ["hello", "null", '"Rock"', "123", '{"a":1}', "['a', 'b']", "[]", '["ab"]'])
def test_never_char_split(value):
    result = parse_list(value, strict=False)
    assert result != list(value) or len(value) <= 1


@pytest.mark.parametrize("value, expected", [
    ('{"Brand":"Sony","Label":"Epic"}', {"Brand": "Sony", "Label": "Epic"}), ("{}", {}), (None, {}), ("null", {}),
    (float("nan"), {}), (pd.NA, {}), (b'{"a": 1}', {"a": 1}),
    ('{"Brand":"Sony","Dimensions":{"W":10,"H":5}}', {"Brand": "Sony", "Dimensions": {"W": 10, "H": 5}}),
])
def test_parse_dict(value, expected):
    assert parse_dict(value) == expected


def test_parse_dict_passes_a_dict_through():
    original = {"a": 1}
    assert parse_dict(original) is original


@pytest.mark.parametrize("value", ["not valid json", "{'Brand': 'Sony'}", "[1]", '["a","b"]', 7])
def test_parse_dict_strict_and_lenient(value, caplog: pytest.LogCaptureFixture):
    with pytest.raises(AmazonMetadataError, match="details"):
        parse_dict(value, field="details")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert parse_dict(value, field=f"details_{value!r}", strict=False) == {}
    assert caplog.records


@pytest.mark.parametrize("value", [
    list('["CDs & Vinyl","Rock"]'), list("[]"), list('["a"]'), list("plain text that was split"),
    tuple("[]"), np.array(list("[ab]")),
])
def test_char_split_lists(value):
    assert amazon.is_char_split_list(value)


@pytest.mark.parametrize("value", [
    [], ["CDs & Vinyl", "Rock"], ["a"], ["a", "b", "c"], ["[", "x"], ["1", "2", "3", "4", "5", "6", "7"],
    ["ab", "c", "d", "e", "f", "g", "h", "i", "j"], None, "[]", [1, 2, 3, 4, 5, 6, 7, 8, 9],
])
def test_clean_values(value):
    assert not amazon.is_char_split_list(value)


def test_check_records():
    clean = {"categories": ["CDs & Vinyl", "R&B"], "features": [], "description": ["London native."]}
    assert amazon.check_records([clean, clean]) == 2
    assert amazon.check_records([]) == 0
    split = {"categories": list('["a"]'), "features": [], "description": list("[]"), "parent_asin": "B0SECRET"}
    with pytest.raises(IntegrityError, match=r"1 of 3 .*categories 1, description 1; first: record 1") as error:
        amazon.check_records([clean, split, clean])
    assert "B0SECRET" not in str(error.value)  # source ids never appear in messages


def test_list_fields():
    assert amazon.LIST_FIELDS == ("categories", "features", "description")


@pytest.mark.parametrize("value, expected", [
    (None, True), (float("nan"), True), (np.nan, True), (np.float32("nan"), True), (pd.NA, True), (pd.NaT, True),
    (0, False), ("", False), ("nan", False), (np.float64(1.0), False), ([], False),
])
def test_is_missing(value, expected):
    assert amazon.is_missing(value) is expected
