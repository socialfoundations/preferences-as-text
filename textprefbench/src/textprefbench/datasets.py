"""Dataset names, splits, the table layout of a download, and the writer of dataset directories.

Any directory written by `write_dataset` opens as a `Benchmark`; dataset names are not limited to `DATASETS`, but
start with a source (`amazon_…`, `goodreads_…`).
"""
from __future__ import annotations

import contextlib
import difflib
import json
import os
import re
import sys
import time
import uuid
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING

from textprefbench import fileio
from textprefbench.errors import InputError, unwritable

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import pyarrow as pa

DATASETS = ("amazon_movies_tv", "amazon_toys_games", "amazon_digital_music", "goodreads_fantasy_paranormal",
            "goodreads_history_biography", "goodreads_mystery_thriller_crime")
SPLITS = ("test", "train")
SOURCES = ("amazon", "goodreads")
LAYER = {"item_metadata": "item_metadata", "item_text": "review_text", "profiler_inputs": "review_text"}  # else "core"

# Columns every writer of a core table must provide (others may follow), with their Arrow types.
COLUMNS: Mapping[str, Mapping[str, str]] = {
    "candidates": {"user_id": "string", "item_id": "string", "label": "int8"},
    "profiles": {"user_id": "string", "profile_text": "string", "tags": "list<element: string>",
                 "writer_model": "string"},
    "history": {"user_id": "string", "item_id": "string"},
    "items": {"item_id": "string", "rating_count": "int32"},
    "item_tags": {"item_id": "string", "vocabulary": "string", "tags": "list<element: string>"},
    "item_descriptions": {"item_id": "string", "description": "string"},
    "item_metadata": {"item_id": "string", "text_concise": "string"},  # the full benchmark has more columns
    "cooccurrences": {"item_id": "string", "other_item_id": "string", "n_users": "int32"},
}
COMPRESSION_LEVEL = 9  # zstd; fixed writer settings: content, not bytes, matches the benchmark
ROW_GROUP_SIZE = 65_536
LOCK = ".MANIFEST.lock"  # held by the writer of root/MANIFEST.json: a dataset writer, a download (`hub.download`)
LOCK_TIMEOUT = 300.0  # seconds to wait for another writer of the same root
ORDER_TYPES = ("uint16", "uint32")  # of a saved user_order: the smaller one that holds the row numbers
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


def source_of(dataset: str) -> str:
    """The source of a dataset name: its prefix before the first "_"."""
    source, _, rest = dataset.partition("_")
    if source not in SOURCES or not rest or not _NAME.fullmatch(dataset):
        close = difflib.get_close_matches(dataset, DATASETS, n=3)
        hint = f"did you mean {', '.join(close)}?" if close else f"names start with {' or '.join(SOURCES)}_"
        raise InputError(f"unknown dataset {dataset!r}: {hint}")
    return source


def check_split(split: str, what: str = "split") -> None:
    """InputError unless `split` is one of SPLITS; `what` names it in the message ("split", "vocabulary")."""
    if split not in SPLITS:
        raise InputError(f"unknown {what} {split!r}: use {' or '.join(SPLITS)}")


def training_splits(split: str) -> list[str]:
    """The splits whose users the benchmark MLP trains on when it evaluates `split`."""
    return ["train", "test"] if split == "test" else ["train"]


def link_command(task: str, dataset: str, out: object = None) -> str:
    """The `textprefbench link` command that writes the tables of `task` for `dataset` into `out` (DIR if None), in
    backticks, for messages; RAW stands for the folder of the upstream files."""
    return f"`textprefbench link {task} {dataset} --raw RAW --out {'DIR' if out is None else out}`"


def table_path(dataset: str, table: str, split: str) -> str:
    """Path of a table inside a download: "data/<layer>/<dataset>/<table>/<split>.parquet"."""
    for part in (dataset, table, split):
        if not _NAME.fullmatch(part):
            raise InputError(f"invalid name {part!r}: use lower-case letters, digits, '_', '.' and '-'")
    return f"data/{LAYER.get(table, 'core')}/{dataset}/{table}/{split}.parquet"


def user_order_path(dataset: str, split: str) -> str:
    """Path of the sampling order of a split's profiles inside a download."""
    table_path(dataset, "profiles", split)
    return f"linking/keys/{dataset}/user_order_{split}.npy"


def write_parquet(arrow: pa.Table, where) -> None:
    """Write `arrow` as Parquet with the benchmark's writer settings (zstd level COMPRESSION_LEVEL, row groups of
    ROW_GROUP_SIZE)."""
    import pyarrow.parquet as pq

    pq.write_table(arrow, where, compression="zstd", compression_level=COMPRESSION_LEVEL, row_group_size=ROW_GROUP_SIZE)


def read_parquet(path, columns: Sequence[str] | None = None) -> pa.Table:
    """The Parquet file `path` (its `columns`, all if None) as written: without the columns that pyarrow before 27
    infers from `key=value` folder names in the path (Hive partitions), such as `k=5/`."""
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=None if columns is None else list(columns), partitioning=None)


def is_string_type(arrow_type: pa.DataType) -> bool:
    """string, large_string or string_view."""
    import pyarrow as pa

    return pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type) or pa.types.is_string_view(arrow_type)


def is_list_type(arrow_type: pa.DataType) -> bool:
    """list, large_list or fixed_size_list."""
    import pyarrow as pa

    return pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type)


def without_string_view(arrow: pa.Table) -> pa.Table:
    """The table with text columns written as string_view (pyarrow's Utf8View) read as large_string, and lists of
    them as lists of large_string; the table digest treats both alike."""
    import pyarrow as pa

    fields = []
    for field in arrow.schema:
        kind = field.type
        if pa.types.is_string_view(kind):
            kind = pa.large_string()
        elif is_list_type(kind) and pa.types.is_string_view(kind.value_type):
            kind = pa.large_list(pa.large_string())
        fields.append(field.with_type(kind))
    schema = pa.schema(fields)
    return arrow if schema.equals(arrow.schema) else arrow.cast(schema)


def is_permutation(order: np.ndarray, n: int) -> bool:
    """Whether `order` is a 1-D integer array holding each of range(n) once: a valid user_order."""
    import numpy as np

    return order.ndim == 1 and np.issubdtype(order.dtype, np.integer) and np.array_equal(np.sort(order), np.arange(n))


def type_name(arrow_type: pa.DataType) -> str:
    """The MANIFEST.json name of an Arrow type, e.g. "string" or "list<element: string>"."""
    return str(arrow_type)


def write_dataset(root: Path, dataset: str, tables: Mapping[tuple[str, str], pd.DataFrame], *,
                  user_order: Mapping[str, np.ndarray] | None = None) -> Path:
    """Write tables in the benchmark's layout and add them to `root/MANIFEST.json`; returns `root`.

    `tables` maps (table, split) to a DataFrame, e.g. ("candidates", "test"). Columns are stored with canonical Arrow
    types (strings as `string`, lists as `list<element: …>`, no pandas metadata), so the content does not depend on
    the pandas version. Integer columns of the core tables are cast to their declared type (`COLUMNS`). Each split's
    `user_order` (default `arange`: rows already in sampling order) is written for every profiles table given.

    A file that exists with the same content (same Arrow schema and values, whatever library wrote it) is kept with
    its MANIFEST entry, so file digests do not change; one with other content is refused, never overwritten.
    Several processes may write to one `root` at a time: the MANIFEST update is done under the lock file `LOCK`.

    Dataset directories hold source user ids and review text: `root` must be outside a clone of the repository or
    ignored by git (`fileio.check_private`, also each file, with no link out of `root`); new folders are created
    0700 and new files 0600. A failed write leaves no temporary file and is
    `errors.unwritable` (RunStopped for a full disk or quota).
    """
    import numpy as np

    root = Path(root)
    check_destination(root, dataset, tables)  # before any work
    orders = dict(user_order or {})
    if unknown := sorted(set(orders) - {split for table, split in tables if table == "profiles"}):
        raise InputError(f"user_order for {', '.join(unknown)} needs the profiles table of that split in the same call")
    # Converted and checked first, so that a mistake leaves the directory as it was.
    arrows = {(table, split): to_arrow(frame, table, where=table_path(dataset, table, split))
              for (table, split), frame in sorted(tables.items())}
    checked = {split: _check_order(orders.get(split), arrows[table, split].num_rows, dataset, split)
               for table, split in arrows if table == "profiles"}
    written: dict[str, tuple[Path, dict, object]] = {}  # rel: (temporary file, MANIFEST entry, content)
    temporaries: list[Path] = []  # each one before it is written, so that a failed write leaves none
    try:
        fileio.make_private_dirs(root)
        for (table, split), arrow in arrows.items():
            rel = table_path(dataset, table, split)
            temporaries.append(temporary := _partial(root, rel))
            write_parquet(arrow, temporary)
            written[rel] = temporary, {
                "bytes": temporary.stat().st_size, "sha256": fileio.sha256_file(temporary), "rows": arrow.num_rows,
                "columns": {field.name: type_name(field.type) for field in arrow.schema},
                "dataset": dataset, "table": table, "split": split}, arrow
        for split, order in checked.items():
            rel = user_order_path(dataset, split)
            temporaries.append(temporary := _partial(root, rel))
            with open(temporary, "wb") as file:
                np.save(file, order, allow_pickle=False)
            entry = {"bytes": temporary.stat().st_size, "sha256": fileio.sha256_file(temporary)}
            written[rel] = temporary, entry, order
        with manifest_lock(root):
            manifest = _read_manifest(root / "MANIFEST.json")  # again: another writer may have changed it
            entries, keep = {}, set()
            for rel, (temporary, entry, content) in written.items():
                if (root / rel).exists():
                    entries[rel] = _existing_entry(root / rel, rel, entry, content, manifest["files"].get(rel))
                    keep.add(rel)
                else:
                    entries[rel] = entry
            for rel, (temporary, _, _) in written.items():
                if rel not in keep:
                    temporary.replace(root / rel)
            _update_manifest(root / "MANIFEST.json", manifest, entries)
    except OSError as error:
        raise unwritable(error, f"cannot write the dataset directory {root}", "write it elsewhere") from None
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
    return root


def check_destination(root: Path, dataset: str, tables: Iterable[tuple[str, str]], *,
                      flag: str = "the dataset directory") -> None:
    """The checks `write_dataset` makes before it writes the (table, split) keys `tables` into `root` (named `flag`
    in errors): a known dataset, the directory and each file it would write (also the user_order of a profiles
    table and the lock file) private and writable (`fileio.check_private`, with no link out of `root`), and no
    foreign MANIFEST.json.
    A script that runs paid or long work before its write calls it first, so that a destination it cannot use costs
    nothing. A file that is already there is compared with the data only at the write (it may be a rerun's own), but
    one that cannot hold the data is refused here (`_check_existing`)."""
    source_of(dataset)
    root = Path(root)
    fileio.check_private(root, flag, "write it elsewhere")
    _read_manifest(root / "MANIFEST.json")
    keys = list(tables)
    files = {table_path(dataset, *key): key[0] for key in keys}
    files |= {user_order_path(dataset, split): None for table, split in keys if table == "profiles"}
    for rel in [*files, LOCK]:  # the lock file: `root` itself must be writable, for it and MANIFEST.json
        fileio.check_private(root / rel, "", "write it elsewhere", file=True, within=root)
    _present(root / LOCK)
    for rel, table in files.items():
        _check_existing(root / rel, table)


def _check_existing(path: Path, table: str | None) -> None:
    """InputError if a file at `path` cannot be the `table` (None: a user_order) that a write puts there: not a
    regular file (`_present`), a table that is not Parquet or lacks a column of COLUMNS with its type, a user_order
    that `_check_order` cannot give. Such a file would be refused at the write, after the work; one that can is
    compared with the data there."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not _present(path):
        return
    what = ("a user_order (a permutation of its row numbers, uint16 up to 65,536 rows, else uint32)" if table is None
            else "a Parquet file")
    try:
        if table is None:
            if not _is_order_file(path):
                raise ValueError("not a user_order")
            return
        schema = pq.read_schema(path)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, pa.ArrowException) as error:
        if fileio.failed_call(error):  # a failed system call (EACCES, EIO), not bad content
            raise
        raise InputError(f"{path} exists and is not {what}: move it away, or write the dataset elsewhere") from None
    columns = {field.name: type_name(field.type) for field in schema}
    if wrong := [name for name, kind in COLUMNS.get(table, {}).items() if columns.get(name) != kind]:
        raise InputError(f"{path} exists and is not a {table} table (column {wrong[0]}): move it away, or write the "
                         "dataset elsewhere")


def _present(path: Path) -> bool:
    """Whether a file is at `path`; InputError if it is not a regular file (a pipe, say, which reading would block
    on; checked without opening it)."""
    try:
        mode = os.stat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False
    if not S_ISREG(mode):
        raise InputError(f"{path} exists and is not a regular file: move it away, or write the dataset elsewhere")
    return True


def _is_order_file(path: Path) -> bool:
    """Whether the file at `path` holds an array `_check_order` may give: a permutation of its length's row numbers,
    of the type of that length (not an .npz archive, say)."""
    import numpy as np

    order = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(order, np.ndarray):
        order.close()
        return False
    return order.ndim == 1 and order.dtype == _order_type(len(order)) and is_permutation(order, len(order))


def register_files(root: Path, rels: Iterable[str]) -> None:
    """Add files already under `root` (e.g. weights, predictions) to its MANIFEST.json with bytes and SHA-256."""
    root = Path(root)
    entries = {}
    for rel in rels:
        path = root / rel
        if not path.is_file() or fileio.outside_paths([Path(rel).as_posix()]):
            raise InputError(f"{rel} is not a file inside {root}")
        entries[Path(rel).as_posix()] = {"bytes": path.stat().st_size, "sha256": fileio.sha256_file(path)}
    with manifest_lock(root):
        _update_manifest(root / "MANIFEST.json", _read_manifest(root / "MANIFEST.json"), entries)


def _existing_entry(path: Path, rel: str, entry: dict, content, old: dict | None) -> dict:
    """The MANIFEST entry of a file that already exists at `rel`: its old entry if the file still matches it, else
    `entry` with the file's size and SHA-256. InputError if the file's content differs from `content` (an Arrow
    table or a user_order array): bytes may differ (writer version, zstd build) where content does not."""
    sha256 = fileio.sha256_file(path)
    if sha256 != entry["sha256"] and not _same_content(path, content):
        what = (f"the {entry['table']} table ({entry['split']}) of {entry['dataset']}" if "table" in entry
                else f"the user_order ({Path(rel).stem.removeprefix('user_order_')}) of {Path(rel).parent.name}")
        raise InputError(f"{path} ({what}) exists with other content: move it away or write the dataset elsewhere")
    if old is not None and old.get("sha256") == sha256 and old.get("bytes") == path.stat().st_size:
        return old
    return entry | {"bytes": path.stat().st_size, "sha256": sha256}


def _same_content(path: Path, content) -> bool:
    """True if the file at `path` holds `content`: an Arrow table (same schema and values; float values compared by
    their bits, so that NaN equals NaN) or a numpy array (same dtype and values)."""
    import numpy as np
    import pyarrow as pa

    try:
        if isinstance(content, np.ndarray):
            existing = np.load(path, allow_pickle=False)
            return (isinstance(existing, np.ndarray) and existing.dtype == content.dtype
                    and np.array_equal(existing, content))
        existing = read_parquet(path)
    except (OSError, ValueError, pa.ArrowException):
        return False
    if not existing.schema.remove_metadata().equals(content.schema.remove_metadata()):
        return False
    return all(_bits(a).equals(_bits(b)) for a, b in zip(existing.columns, content.columns))


def _bits(column: pa.ChunkedArray) -> pa.ChunkedArray:
    """The column with floating-point values viewed as integers of the same width (also inside lists)."""
    import pyarrow as pa

    def integers(arrow_type: pa.DataType) -> pa.DataType:
        if pa.types.is_floating(arrow_type):
            return {16: pa.int16(), 32: pa.int32()}.get(arrow_type.bit_width, pa.int64())
        if pa.types.is_list(arrow_type):
            return pa.list_(arrow_type.value_field.with_type(integers(arrow_type.value_type)))
        if pa.types.is_large_list(arrow_type):
            return pa.large_list(arrow_type.value_field.with_type(integers(arrow_type.value_type)))
        return arrow_type

    target = integers(column.type)
    if target == column.type:
        return column
    return pa.chunked_array([chunk.view(target) for chunk in column.chunks], type=target)


@contextlib.contextmanager
def manifest_lock(root: Path, timeout: float | None = None, *, waiting: str | None = None) -> Iterator[None]:
    """Hold `root/LOCK` (created once by hard link, so it works on file systems without locks). A lock left by a
    dead process of this host and PID namespace (`fileio.holder_gone`) is taken over, by one writer only
    (`fileio.take_over`); one held longer than `timeout` (default `LOCK_TIMEOUT`) is InputError. `waiting`: the start
    of a line printed once if another process holds the lock, which goes on to name the lock and its holder."""
    path = root / LOCK
    me = fileio.lock_owner()
    deadline = time.monotonic() + (LOCK_TIMEOUT if timeout is None else timeout)
    delay = 0.01
    held = f"{path} was taken by other writers each time: wait for them to finish"
    while not fileio.claim_json(path, me):
        holder = _read_lock(path)
        if holder is not None:  # else released in the meantime: tried again, within the same timeout
            if fileio.holder_gone(holder) and fileio.take_over(path, holder, me):
                break
            held = (f"{path} is held by process {holder.get('pid')} on {holder.get('host')}: wait for that writer "
                    "to finish, or delete the file if no writer is running")
            if waiting is not None:
                print(f"{waiting}: {held}", file=sys.stderr, flush=True)
                waiting = None
        if time.monotonic() > deadline:
            raise InputError(held)
        time.sleep(delay)
        delay = min(2 * delay, 0.5)
    try:
        yield
    finally:
        if _read_lock(path) == me:
            path.unlink(missing_ok=True)


def _read_lock(path: Path) -> dict | None:
    return fileio.read_holder(path, "write to another folder")


def _update_manifest(path: Path, manifest: dict, entries: Mapping[str, dict]) -> None:
    manifest["files"] = dict(sorted((manifest["files"] | dict(entries)).items()))
    fileio.write_json_atomic(path, manifest)


def _read_manifest(path: Path) -> dict:
    try:
        file = fileio.open_file(path, "write the dataset to another directory")  # a pipe would block
    except (FileNotFoundError, NotADirectoryError):
        return {"files": {}}
    with file:
        text = file.read()  # a failed read (EIO) is a system error, as a failed open is
    try:
        manifest = json.loads(text.decode("utf-8"))
    except ValueError:
        manifest = None
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict)
            or fileio.outside_paths(manifest["files"])):
        raise InputError(f"{path} is not a benchmark MANIFEST.json: write the dataset to another directory")
    return manifest


def _partial(root: Path, rel: str) -> Path:
    """A temporary name next to `rel`, unique so that concurrent writers never share one."""
    path = root / f"{rel}.{uuid.uuid4().hex[:12]}.partial"
    fileio.make_private_dirs(path.parent)
    fileio.create_private(path)
    return path


def to_arrow(frame: pd.DataFrame, table: str | None = None, *, where: str = "table") -> pa.Table:
    """The DataFrame as an Arrow table with canonical column types and no pandas metadata. For a core `table`, its
    declared columns (`COLUMNS`) must be present; integer columns, and columns without any value (all missing, or
    lists that are all empty), are cast to the declared type. Conversion errors are InputError naming `where`, the
    column and the first row that differs in type, never a value: values may be source ids or private text."""
    import pyarrow as pa

    declared_columns = COLUMNS.get(table, {}) if table else {}
    declared = {name: _arrow_type(text) for name, text in declared_columns.items()}
    if frame.columns.duplicated().any() or not all(isinstance(name, str) for name in frame.columns):
        raise InputError(f"{where}: column names must be unique strings")
    if missing := [name for name in declared if name not in frame.columns]:
        raise InputError(f"{where} needs the columns {', '.join(missing)}")
    try:
        arrow = pa.Table.from_pandas(frame, preserve_index=False)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        raise InputError(f"{where}: {_unconvertible(frame)}") from None
    columns = [_cast_column(column, field, declared.get(field.name), where)
               for field, column in zip(arrow.schema, arrow.columns)]
    arrow = pa.table(columns, names=arrow.column_names)
    for name, expected in declared_columns.items():
        if (have := type_name(arrow.schema.field(name).type)) != expected:
            raise InputError(f"{where}: column {name} must be {expected}, not {have}")
    return arrow.replace_schema_metadata(None)


def _arrow_type(text: str) -> pa.DataType:
    """The Arrow type of a `COLUMNS` type name."""
    import pyarrow as pa

    if text.startswith("list<element: ") and text.endswith(">"):
        return pa.list_(pa.field("element", _arrow_type(text[len("list<element: "):-1])))
    return pa.type_for_alias(text)


def _cast_column(column: pa.ChunkedArray, field: pa.Field, declared: pa.DataType | None, where: str
                 ) -> pa.ChunkedArray:
    """The column with its declared type (integer columns and columns without values), else its canonical type."""
    import pyarrow as pa

    target = declared
    if target is None or not (_only_missing(field.type)
                              or pa.types.is_integer(field.type) and pa.types.is_integer(target)):
        target = _canonical_type(field.type, f"{where}: column {field.name}")
    try:
        return column.cast(target, safe=True)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        raise InputError(f"{where}: column {field.name} ({type_name(field.type)}) does not fit "
                         f"{type_name(target)}") from None


def _unconvertible(frame: pd.DataFrame) -> str:
    """Why Arrow cannot store `frame`: the first column it cannot convert, with the Python types of its values and
    the first row (from 0) whose type differs from the first value's."""
    import pyarrow as pa

    for name in frame.columns:
        try:
            pa.array(frame[name], from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            present = frame[name].notna().to_numpy()
            kinds = [type(value).__name__ for value in frame[name].to_numpy(dtype=object)[present]]
            other = next((row for row, kind in zip(present.nonzero()[0], kinds) if kind != kinds[0]), None)
            found = ", ".join(sorted(set(kinds)))
            if other is None:
                return f"column {name} holds values Arrow cannot store ({found})"
            return (f"column {name} mixes value types ({found}; row {other}, from 0, is the first of another type "
                    "than the first value): give it values of one type")
    return "Arrow cannot store the table"


def _only_missing(arrow_type: pa.DataType) -> bool:
    """True for the types inferred from data without any value: null, or lists (at any depth) of null."""
    import pyarrow as pa

    while is_list_type(arrow_type):
        arrow_type = arrow_type.value_type
    return pa.types.is_null(arrow_type)


def _canonical_type(arrow_type: pa.DataType, where: str) -> pa.DataType:
    import pyarrow as pa

    if pa.types.is_dictionary(arrow_type):
        arrow_type = arrow_type.value_type
    if is_string_type(arrow_type):
        return pa.string()
    if is_list_type(arrow_type):
        return pa.list_(pa.field("element", _canonical_type(arrow_type.value_type, f"{where} values")))
    if pa.types.is_null(arrow_type):
        raise InputError(f"{where} holds only missing values: give it a dtype")
    return arrow_type


def _check_order(order, n_rows: int, dataset: str, split: str):
    """The sampling order as an unsigned integer array; must be a permutation of range(n_rows)."""
    import numpy as np

    if order is None:
        order = np.arange(n_rows)
    order = np.asarray(order)
    if not is_permutation(order, n_rows):
        raise InputError(f"user_order of {dataset} {split} must be a permutation of range({n_rows}), the profile rows")
    return order.astype(_order_type(n_rows))


def _order_type(n_rows: int) -> str:
    """The type of a saved user_order of `n_rows` rows: the smaller of ORDER_TYPES that holds the row numbers."""
    return ORDER_TYPES[0] if n_rows <= 1 << 16 else ORDER_TYPES[1]
