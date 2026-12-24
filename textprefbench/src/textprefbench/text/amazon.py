"""Parsers of the Amazon list and dict fields, strict by default, and the check against lists split into characters.

DuckDB returns the JSON columns `categories`, `features`, `description` and `details` as strings. A string is parsed
as JSON and never split into characters: iterating over it was the metadata garbling of the paper's first Amazon runs.
A list of single characters in a record means a column was not parsed; `check_records` refuses it.
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping

from textprefbench.errors import InputError, IntegrityError

LIST_FIELDS = ("categories", "features", "description")
MAX_WARNINGS = 5  # per field and process, in non-strict mode

logger = logging.getLogger(__name__)
_fallbacks: dict[str, int] = {}


class AmazonMetadataError(InputError):
    """An Amazon metadata field that cannot be parsed safely."""


def is_missing(value: object) -> bool:
    """None, a float NaN, `pd.NA` or `pd.NaT` (the markers of a missing value in pandas rows)."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    name = type(value).__name__
    if name in ("NAType", "NaTType"):
        return True
    return name in ("float16", "float32", "longdouble") and bool(value != value)  # numpy floats not float subclasses


def _unparseable(kind: str, value: object, field: str | None, strict: bool) -> None:
    """Raise in strict mode; else count the value and warn for the first MAX_WARNINGS of its field."""
    preview = repr(value)
    if len(preview) > 120:
        preview = preview[:117] + "..."
    message = f"Amazon field {field or '?'!r}: cannot parse {type(value).__name__} value as a JSON {kind} ({preview})"
    if strict:
        raise AmazonMetadataError(f"{message}; fix the value, or pass strict=False to keep it whole")
    key = f"{kind}:{field or '?'}"
    _fallbacks[key] = count = _fallbacks.get(key, 0) + 1
    if count <= MAX_WARNINGS:
        logger.warning("%s: %s, never split into characters%s", message,
                       "kept as one element" if kind == "list" else "dropped",
                       "; further warnings for this field are not shown" if count == MAX_WARNINGS else "")


def _elements(values: Iterable, field: str | None) -> list[str]:
    """The elements as plain `str`; missing elements dropped; numpy scalars converted to Python values first; a nested
    list, tuple, dict or array (ndim > 0) is an error."""
    out = []
    for value in values:
        if isinstance(value, (list, tuple, dict)) or getattr(value, "ndim", 0) > 0:
            raise AmazonMetadataError(f"Amazon field {field or '?'!r}: nested {type(value).__name__} inside a list "
                                      "value; flatten the field first")
        if hasattr(value, "item") and getattr(value, "ndim", None) == 0:  # numpy scalars and 0-d arrays
            value = value.item()
        if not is_missing(value):
            out.append(str(value))
    return out


def _json_list(value: str, field: str | None, strict: bool) -> list[str]:
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = {}  # reported below, as a JSON object is
    if parsed is None:
        return []
    if isinstance(parsed, list):
        return _elements(parsed, field)
    if isinstance(parsed, dict):
        _unparseable("list", value, field, strict)
        return [value]
    return [str(parsed)]


def parse_list(value, *, field: str | None = None, strict: bool = True) -> list[str]:
    """A metadata value as `list[str]`; a string is never split into characters.

    - missing (None, NaN, `pd.NA`) or JSON `null` -> `[]`; `bytes` are decoded as UTF-8 first
    - a JSON array, list, tuple or array -> its elements as `str` (missing ones dropped; nested lists raise)
    - a JSON scalar -> `[str(scalar)]`
    - a JSON object, invalid JSON or another type -> AmazonMetadataError; with `strict=False`, the value as one
      element and a warning (at most MAX_WARNINGS per field)
    """
    if is_missing(value):
        return []
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8")
    if isinstance(value, str):
        return _json_list(value, field, strict)
    if isinstance(value, (list, tuple)):
        return _elements(value, field)
    if hasattr(value, "tolist"):  # numpy arrays, pandas Series
        as_list = value.tolist()
        if isinstance(as_list, list):
            return _elements(as_list, field)
    _unparseable("list", value, field, strict)
    return [str(value)]


def parse_dict(value, *, field: str | None = None, strict: bool = True) -> dict:
    """A metadata value as `dict`: missing or JSON `null` -> `{}`; a dict is returned as it is; a JSON object string
    -> the parsed dict; anything else -> AmazonMetadataError, or with `strict=False` `{}` and a warning."""
    if is_missing(value):
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        if parsed is None:
            return {}
        if isinstance(parsed, dict):
            return parsed
    _unparseable("object", value, field, strict)
    return {}


def is_char_split_list(value) -> bool:
    """Whether `value` looks like `list(json_string)`: at least two one-character strings that either start with "["
    and end with "]" (a split JSON array, the empty one included) or number at least eight."""
    if not isinstance(value, (list, tuple)) and hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return False
    if not all(isinstance(elem, str) and len(elem) == 1 for elem in value):
        return False
    return (value[0] == "[" and value[-1] == "]") or len(value) >= 8


def check_records(records: Iterable[Mapping]) -> int:
    """The number of records checked; IntegrityError if a list field of any record is split into characters.

    The message gives counts and the position of the first such record, never an id."""
    n_records = n_split = 0
    per_field = dict.fromkeys(LIST_FIELDS, 0)
    first = -1
    for record in records:
        fields = [name for name in LIST_FIELDS if is_char_split_list(record.get(name))]
        if fields:
            if not n_split:
                first = n_records
            n_split += 1
            for name in fields:
                per_field[name] += 1
        n_records += 1
    if n_split:
        counts = ", ".join(f"{name} {n:,}" for name, n in per_field.items() if n)
        raise IntegrityError(f"{n_split:,} of {n_records:,} Amazon records have lists split into characters "
                             f"({counts}; first: record {first:,}): parse the JSON columns with "
                             "textprefbench.text.amazon.parse_list")
    return n_records
