"""Clean the original item and review fields for the benchmark: the rules of the release text.

A verbatim port of the benchmark's linking/clean.py, so the released bytes stay reachable. The order matters: rules
1-6 normalise encodings and control characters and resolve missing fields, and only then do rules 7-15 decode markup,
HTML entities and escapes and fix white space. One-line fields and multiline descriptions have different whitespace
rules.
"""
from __future__ import annotations

import ast
import html.entities
import json
import re
from typing import Any

CONTROL = "\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
_CONTROL_BETWEEN_SPACES = re.compile(f" [{CONTROL}]+(?= )")
_CONTROL = re.compile(f"[{CONTROL}]")
_C1 = re.compile("[\x80-\x9f]")
_UTF8_AS_LATIN1 = re.compile("[\xc2-\xf4][\x80-\xbf]{1,3}")
CP1252 = {0x80: "€", 0x82: "‚", 0x83: "ƒ", 0x84: "„", 0x85: "…", 0x86: "†", 0x87: "‡",
          0x88: "ˆ", 0x89: "‰", 0x8a: "Š", 0x8b: "‹", 0x8c: "Œ", 0x8e: "Ž", 0x91: "‘",
          0x92: "’", 0x93: "“", 0x94: "”", 0x95: "•", 0x96: "–", 0x97: "—", 0x98: "˜",
          0x99: "™", 0x9a: "š", 0x9b: "›", 0x9c: "œ", 0x9e: "ž", 0x9f: "Ÿ"}
_C1_TABLE = {c: CP1252.get(c) for c in range(0x80, 0xa0)}            # None deletes the undefined ones
PLACEHOLDERS = frozenset({"nan", "None", "none", "null", "NULL", "N/A", "n/a"})  # raw field values


def _decode_run(match: re.Match) -> str:
    run = match.group(0)
    if not _C1.search(run):
        return run
    try:
        return run.encode("latin-1").decode("utf-8")
    except UnicodeDecodeError:
        return run


def normalise_string(text: Any) -> Any:
    """Line ends to \\n, UTF-8 read as Latin-1 decoded in runs that hold C1 characters (other C1 as Windows-1252),
    control characters removed."""
    if not isinstance(text, str) or not text:
        return text
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if _C1.search(text):
        text = _UTF8_AS_LATIN1.sub(_decode_run, text)
        if _C1.search(text):                                          # decoding can itself yield a C1 code point
            text = text.translate(_C1_TABLE)
    if _CONTROL.search(text):
        text = _CONTROL.sub("", _CONTROL_BETWEEN_SPACES.sub("", text))
    return text


# Markup
CDATA = re.compile(r"<!\[CDATA\[|\]\]>")
SCRIPT = re.compile(r"<script\b[^>]{0,300}>.*?</script\s*>"
                    r"|window\.addEventListener\(\s*['\"][\w-]+['\"]\s*,\s*function\s*\(\s*\)"
                    r"\s*\{.*?\}\s*\)\s*;?", re.I | re.S)
BLOCK_TAGS = ("br", "p", "div", "li", "ul", "ol", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
              "blockquote", "dl", "dt", "dd")
INLINE_TAGS = ("b", "i", "u", "em", "strong", "span", "font", "a", "sup", "sub", "small", "big", "center", "strike",
               "tt", "code", "pre", "img")
_TAG = (r"<\s*/?\s*(?:{})(?:\s+[A-Za-z][\w:-]*\s*=\s*"
        r"(?:\"[^\"<>\n]{{0,300}}\"|'[^'<>\n]{{0,300}}'|[^\s<>\"']{{1,300}}))*\s*/?\s*>")
BLOCK_TAG = re.compile(_TAG.format("|".join(BLOCK_TAGS)), re.I)
INLINE_TAG = re.compile(_TAG.format("|".join(INLINE_TAGS)), re.I)
# Entities
_H5 = {k[:-1]: v for k, v in html.entities.html5.items() if k.endswith(";")}
ENTITY = re.compile(r"&(?:#(\d{1,7})|#[xX]([0-9a-fA-F]{1,6})|([A-Za-z][A-Za-z0-9]{1,31}));")
ENTITY_NO_SEMI = re.compile(r"&(amp|quot|lt|gt|nbsp|#39)(?![A-Za-z0-9;])")
_NO_SEMI = {"amp": "&", "quot": '"', "lt": "<", "gt": ">", "nbsp": "\u00a0", "#39": "'"}
# Escapes
QUOTE_ESCAPE = re.compile(r"\\(['\"])")
ANY_ESCAPE = re.compile(r"\\(?:r\\n|[nrt'\"]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})")
# Mojibake
_CONT = ("\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013\u2014\u2018-\u201e"
         "\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122")
MOJIBAKE_RUN = re.compile(f"[\u00c2-\u00f4][{_CONT}]{{1,3}}")
A_REMNANT = re.compile("(?<=\\S)\u00c2(?=[ \u00a0]|$)")
# Invisible characters
INVISIBLE = re.compile("[\u200b\u2060\ufeff\u00ad\ufffc\ue000-\uf8ff\U000f0000-\U0010ffff]")
BIDI = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
RTL = re.compile("[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefe]")
LINE_SEP = re.compile("[\u2028\u2029]")
# White space
WS_RUN = re.compile("[\\s\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
ONE_LINE_WS = re.compile("[\\t\\n\\r\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]|  ")
AND_0_MORE = re.compile(r"\s*&\s*0\s+more\b")
PLACEHOLDER_NAMES = frozenset({"none", "na", "n/a", "nan", "null", ""})  # byline names, compared casefolded
# The roles of the Amazon byline scrape (`Name (Role, Role), Name (Role) & N more Rated: ... Format: ...`).
BYLINE_ROLES = ("Actor", "Director", "Producer", "Writer", "Narrator", "Artist", "Composer", "Conductor", "Performer",
                "Orchestra", "Ensemble", "Author", "Editor", "Illustrator", "Contributor", "Lyricist", "Arranger")
_ROLES = "(?:" + "|".join(BYLINE_ROLES) + ")"
# One entry: a name without comma or parenthesis, then its roles from the list in parentheses; only at the start of
# the byline or after ", ", so that a parenthesis of the name itself is never taken for a role.
BYLINE_ENTRY = re.compile(r"(?:^|(?<=, ))([^,()]*?)\s*\((" + _ROLES + r"(?:, " + _ROLES + r")*)\)(?:, )?")

MISSING_MARKERS = frozenset({"-", "--", "NA", "na", ""})  # cleaned values
ONE_DECIMAL_PRICE = re.compile(r"\d+\.\d")


def _decode_entity(m: re.Match, one_line: bool) -> str:
    dec, hexa, name = m.groups()
    if name is not None:
        return _H5.get(name, m.group(0))
    cp = int(dec) if dec is not None else int(hexa, 16)
    if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
        return m.group(0)
    if cp in (9, 10, 13):
        return " " if one_line or cp == 9 else "\n"
    if cp < 0x20 or 0x7F <= cp <= 0x9F:
        return ""
    return chr(cp)


def decode_entities(text: str, one_line: bool = False) -> str:
    """Decode HTML entities (up to three nested levels)."""
    for _ in range(3):
        new = ENTITY.sub(lambda m: _decode_entity(m, one_line), text.replace("&quo;", "&quot;"))
        new = ENTITY_NO_SEMI.sub(lambda m: _NO_SEMI[m.group(1)], new)
        if new == text:
            break
        text = new
    return text


def _mojibake_fix(m: re.Match) -> str:
    run = m.group(0)
    for k in range(len(run), 1, -1):
        try:
            dec = run[:k].encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if dec and all(0xA0 <= ord(c) <= 0x24F or 0x2000 <= ord(c) <= 0x206F or ord(c) in (0x20AC, 0x2122)
                       for c in dec):
            return dec + run[k:]
        return run
    return run


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 read as Windows-1252 (up to three levels)."""
    for _ in range(3):
        new = MOJIBAKE_RUN.sub(_mojibake_fix, text)
        if new == text:
            break
        text = new
    return A_REMNANT.sub("", text)


def _decode_escape(m: re.Match) -> str:
    s = m.group(0)
    if s in ("\\n", "\\r\\n", "\\r"):
        return "\n"
    if s == "\\t":
        return " "
    if s in ("\\'", '\\"'):
        return s[1]
    cp = int(s[2:], 16)
    return "" if cp < 0x20 or 0x7F <= cp <= 0x9F else chr(cp)


def unescape(text: str, amazon_field: bool) -> str:
    """Remove backslash escapes when every backslash of the text belongs to one."""
    n = text.count("\\")
    if not n:
        return text
    if len(QUOTE_ESCAPE.findall(text)) == n:
        return QUOTE_ESCAPE.sub(r"\1", text)
    if amazon_field and sum(m.group(0).count("\\") for m in ANY_ESCAPE.finditer(text)) == n:
        return ANY_ESCAPE.sub(_decode_escape, text)
    return text


def clean_string_rules(text: Any, *, one_line: bool, amazon_field: bool = False) -> tuple[Any, list[str]]:
    """Return the cleaned string and a list of changes (`markup`, `entities`, `escapes`,
    `mojibake`, `invisible`, `white_space`). Anything that is not a non-empty string is returned as it is."""
    if not isinstance(text, str) or not text:
        return text, []
    fired = []

    def step(name, new):
        nonlocal text
        if new != text:
            fired.append(name)
            text = new
    if "<" in text or "]]>" in text or "addEventListener" in text:
        step("markup", INLINE_TAG.sub("", BLOCK_TAG.sub(" " if one_line else "\n",
                                                        CDATA.sub("", SCRIPT.sub("", text)))))
    if "&" in text:
        step("entities", decode_entities(text, one_line))
        if "<" in text:                                   # a tag that was written escaped (`&lt;em&gt;`)
            step("markup", INLINE_TAG.sub("", BLOCK_TAG.sub(" " if one_line else "\n", text)))
    if "\\" in text:
        step("escapes", unescape(text, amazon_field))
    if not text.isascii():
        step("mojibake", fix_mojibake(text))
        new = INVISIBLE.sub("", text)
        step("invisible", new if RTL.search(new) else BIDI.sub("", new))
        step("white_space", LINE_SEP.sub(" " if one_line else "\n", text))
    step("white_space", WS_RUN.sub(" ", text).strip() if one_line else text.strip())
    return text, sorted(set(fired))


def clean_string(text: Any, *, one_line: bool, amazon_field: bool = False) -> Any:
    """The cleaned string of `clean_string_rules`, without the list of changes."""
    return clean_string_rules(text, one_line=one_line, amazon_field=amazon_field)[0]


def clean_byline(value: Any) -> Any:
    """Keep the brand or store name from an Amazon byline."""
    if not isinstance(value, str):
        return value
    value = AND_0_MORE.sub("", value)
    removed = []

    def entry(m: re.Match) -> str:
        name = m.group(1).strip()
        if name.casefold() in PLACEHOLDER_NAMES or not re.search(r"[^\W_]", name):
            removed.append(name)
            return ""
        return m.group(0)
    if "(" in value:
        new = BYLINE_ENTRY.sub(entry, value)
        if removed:
            new = re.sub(r",\s*(?=$|Rated:|Format:|&)", " ", new)
            value = WS_RUN.sub(" ", new).strip(" ,")
    value = WS_RUN.sub(" ", value).strip()
    return value or None


def json_string_list(value: object) -> list[str] | None:
    """The elements, as strings, of a whole value that is a JSON array or a Python list literal of strings or numbers;
    None otherwise."""
    s = value.strip() if isinstance(value, str) else ""
    if len(s) < 3 or s[0] != "[" or s[-1] != "]":
        return None
    for parse in (json.loads, ast.literal_eval):
        try:
            got = parse(s)
        except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
            continue
        if isinstance(got, list) and got and all(isinstance(x, (str, int, float)) and not isinstance(x, bool)
                                                 for x in got):
            return [x if isinstance(x, str) else str(x) for x in got]
    return None


def expand_json_features(features: list[str]) -> list[str]:
    """Replace each feature that is a whole JSON (or Python) list by its elements not already present."""
    out, have = [], set(features)
    for f in features:
        parts = json_string_list(f)
        if parts is None:
            out.append(f)
        else:
            out.extend(p for p in parts if p not in have)
    return out


def _typographic(title: str) -> str:
    if title.count('"') % 2:
        return title
    parts = title.split('"')
    return "".join(p + ("\u201c" if i % 2 == 0 else "\u201d") if i < len(parts) - 1 else p for i, p in enumerate(parts))


def clean_review_title(title: Any) -> Any:
    """A title wholly in one pair of matching quotes (non-empty inside) loses them; else a title starting with a
    straight double quote gets typographic double quotes when its double quotes pair up, and one in single quotes
    gets typographic single quotes."""
    if not isinstance(title, str) or len(title) < 2:
        return title
    for q in ('"', "'"):
        if title[0] == q and title[-1] == q and q not in title[1:-1] and title[1:-1].strip():
            return title[1:-1].strip()
    if title[0] == '"':
        return _typographic(title)
    if title[0] == "'" and title[-1] == "'":
        return "\u2018" + title[1:-1] + "\u2019"
    return title


def clean_review_fields(source: str, text: str, title: str | None = None) -> tuple[str, str | None]:
    """Apply the review rules without changing which reviews are displayed."""
    text = normalise_string(text)
    if isinstance(text, str):
        text = text.replace("\t", " ")
    value = clean_string(text, one_line=False)
    if not value and isinstance(text, str) and text.strip():
        value = text
    if source == "amazon" and isinstance(title, str):
        title = clean_review_title(clean_string(normalise_string(title).replace("\t", " "), one_line=True))
    return value, title
