"""What defines a run's benchmark inputs: canonical JSON, file and table digests, known manifests.

A run records, per dataset and split, the digests of the files and prompts it uses (`Benchmark.inputs`), never the
digest of MANIFEST.json as a whole: a commit that only adds result rows changes MANIFEST.json but no input. Runs of
prefs-bench 0.1-0.3 recorded only that MANIFEST digest; `resolve_inputs` maps it to file digests through the current
download or `resources/known_manifests.json`.

`table_digest` hashes a table's content (format `tpb-table-v1`), so that a link output verifies under any pyarrow,
pandas or zstd version, row-group size or writer.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets, fileio
from textprefbench.errors import InputError, TextPrefBenchError

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

PAIR_INPUTS = ("candidates", "user_order", "public_users")  # what evaluate compares: they fix pairs and labels
LINKED_UNKNOWN = "linked:unknown"  # items of a legacy linked run whose item text digest this package cannot know
USERS_UNKNOWN = "ids:unknown"  # public_users of a legacy run on other profiles or another user_order
TABLE_FORMAT = "tpb-table-v1"
BLOCK_ROWS = 1 << 20  # rows per block of the table digest: a constant of the format
CANONICAL_NAN = 0x7FF8000000000000  # the bits every NaN is hashed as
_LEGACY_ITEMS = {"public descriptions": "descriptions", "linked text and reviews": "linked"}  # runner run.json
_table_digests: dict[tuple, str] = {}  # fileio.content_key -> digest, per process


def canonical_json(value) -> bytes:
    """UTF-8 JSON with sorted keys and no spaces: equal values give equal bytes. NaN and infinity are refused."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def uses_user_order(task: str, max_users: int | None, users: str = "sample", linked: bool = False) -> bool:
    """Whether user_order decides a run's users or what they are asked, so that it is one of the run's inputs: it
    samples the users of a score run (`max_users`), orders and shards those of a profile run, and maps the rows of a
    link output's profiler inputs to public users. Not for a score run of all users, nor for a profile run of a
    dataset directory's profiler inputs in file order (`users` "profiler_inputs")."""
    if task == "profile":
        return users == "sample" or linked
    return max_users is not None


def saved_uses_user_order(run: dict, inputs: Mapping) -> bool:
    """`uses_user_order` of a saved shard run.json with its resolved `inputs`: a profile run without published
    profiles took the profiler inputs in file order, of a link output if their digest is "linked:"."""
    task = run.get("task", "score")
    by_file = task == "profile" and inputs.get("profiles") is None
    return uses_user_order(task, run.get("max_users"), "profiler_inputs" if by_file else "sample",
                           str(inputs.get("profiler_inputs")).startswith("linked:"))


def ids_digest(ids: Iterable[str]) -> str:
    """"ids:" + the hex SHA-256 of the canonical JSON of a list of ids, in order (names no id)."""
    return "ids:" + hashlib.sha256(canonical_json([str(value) for value in ids])).hexdigest()


def inputs_sha256(inputs: Mapping) -> str:
    """Hex SHA-256 of the canonical JSON of a run's inputs."""
    return hashlib.sha256(canonical_json(dict(inputs))).hexdigest()


def differing(saved: Mapping, current: Mapping, keys: Iterable[str] | None = None) -> list[str]:
    """Sorted names among `keys` (default: the keys of both) whose values differ; a missing key counts as None."""
    names = set(saved) | set(current) if keys is None else set(keys)
    return sorted(name for name in names if saved.get(name) != current.get(name))


# --- table digest --------------------------------------------------------------------------------------------


def table_digest(table: pa.Table | Path) -> str:
    """"tpb-table-v1:<hex>": a digest of a table's column names, column types and values, in order.

    Independent of compression, row groups, chunking, writer and pandas metadata, list field names, dictionary
    encoding and integer or float width; column names, column order and row order are content. A Parquet file is
    read one column block (1,048,576 rows) at a time; its digest is kept per process while the file stays the same.

    Layout: sha256 over b"tpb-table-v1\\0", u64 rows, u32 columns; per column its length-prefixed name and type tag
    ("string", "int", "float", "bool", "list<tag>"), then per block one validity byte per row and the values: int
    as int64, float as float64 (null as 0, every NaN as one bit pattern), bool as uint8, string as int64 byte
    lengths then the UTF-8 bytes, list as int64 lengths then the block's child values encoded the same way (validity,
    then values). Nulls count as 0, "" or an empty list. All integers little-endian. Other types (uint64, dates,
    timestamps, structs, …) are TypeError.
    """
    if not isinstance(table, (str, os.PathLike)):
        arrow = table
        return _digest_columns(arrow.num_rows, arrow.schema, lambda name: _blocks(arrow.column(name).chunks))
    import pyarrow.parquet as pq

    path = Path(table)
    stat = path.stat()
    key = fileio.content_key(path.resolve(), stat)
    if key is not None and key in _table_digests:
        return _table_digests[key]
    with pq.ParquetFile(path) as file:
        digest = _digest_columns(
            file.metadata.num_rows, file.schema_arrow,
            lambda name: _blocks(batch.column(0) for batch in file.iter_batches(BLOCK_ROWS, columns=[name])))
    if key is not None:
        _table_digests[key] = digest
    return digest


def _digest_columns(rows: int, schema: pa.Schema, column_blocks: Callable[[str], Iterator[pa.Array]]) -> str:
    names = schema.names
    if len(set(names)) != len(names):
        raise TypeError("table_digest: column names must be unique")
    tags = [_tag(field.type) for field in schema]  # every type is checked before any data is read
    digest = hashlib.sha256(TABLE_FORMAT.encode() + b"\0" + struct.pack("<QI", rows, len(names)))
    for name, field, tag in zip(names, schema, tags):
        digest.update(_prefixed(name.encode()) + _prefixed(tag.encode()))
        for block in column_blocks(name):
            for part in _encode(block, field.type):
                digest.update(part)
    return f"{TABLE_FORMAT}:{digest.hexdigest()}"


def _prefixed(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


def _tag(arrow_type: pa.DataType) -> str:
    import pyarrow as pa

    types = pa.types
    is_string = datasets.is_string_type
    if is_string(arrow_type) or types.is_dictionary(arrow_type) and is_string(arrow_type.value_type):
        return "string"
    if types.is_integer(arrow_type) and arrow_type != pa.uint64():
        return "int"
    if types.is_floating(arrow_type):
        return "float"
    if types.is_boolean(arrow_type):
        return "bool"
    if datasets.is_list_type(arrow_type):
        return f"list<{_tag(arrow_type.value_type)}>"
    raise TypeError(f"table_digest: unsupported column type {datasets.type_name(arrow_type)}")


def _blocks(chunks: Iterable[pa.Array]) -> Iterator[pa.Array]:
    """The chunks regrouped into arrays of exactly BLOCK_ROWS rows (the last one shorter)."""
    import pyarrow as pa

    pending: list[pa.Array] = []
    size = 0
    for chunk in chunks:
        while len(chunk):
            take = min(len(chunk), BLOCK_ROWS - size)
            pending.append(chunk.slice(0, take))
            chunk, size = chunk.slice(take), size + take
            if size == BLOCK_ROWS:
                yield pa.concat_arrays(pending)
                pending, size = [], 0
    if size:
        yield pa.concat_arrays(pending)


def _encode(array: pa.Array, arrow_type: pa.DataType) -> Iterator[bytes]:
    """Validity bytes, then the values of one block (see table_digest)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    if array.null_count:
        yield array.is_valid().to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
    else:
        yield b"\1" * len(array)
    if not len(array):  # e.g. the child values of a block of empty lists
        return
    tag = _tag(arrow_type)
    if tag == "int":
        yield array.cast(pa.int64()).fill_null(0).to_numpy().astype("<i8", copy=False).tobytes()
    elif tag == "float":
        values = array.cast(pa.float64()).fill_null(0).to_numpy(zero_copy_only=False).astype("<f8")
        bits = values.view("<u8").copy()
        bits[np.isnan(values)] = CANONICAL_NAN
        yield bits.tobytes()
    elif tag == "bool":
        yield array.fill_null(False).to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
    elif tag == "string":
        strings = array.cast(pa.large_string()).fill_null("")
        offsets = np.frombuffer(strings.buffers()[1], dtype="<i8")[strings.offset:strings.offset + len(strings) + 1]
        yield np.diff(offsets).astype("<i8", copy=False).tobytes()
        if len(strings) and offsets[-1] > offsets[0]:
            yield memoryview(strings.buffers()[2])[offsets[0]:offsets[-1]].tobytes()
    else:  # a list: lengths, then the child values of the block
        lists = array.cast(pa.large_list(arrow_type.value_type))
        yield pc.list_value_length(lists).fill_null(0).to_numpy().astype("<i8", copy=False).tobytes()
        yield from _encode(lists.flatten(), arrow_type.value_type)


# --- known manifests and link references -----------------------------------------------------------------------


@functools.cache
def _resource(name: str) -> dict:
    return json.loads(resources.files("textprefbench").joinpath("resources", name).read_text(encoding="utf-8"))


def known_manifest(manifest_sha256: str) -> dict | None:
    """The `resources/known_manifests.json` entry of a MANIFEST.json digest: {revision, date, revisions, files:
    {path: sha256}}: the first commit holding it and its date, every commit holding it (oldest first) and the
    run-relevant files only (revision and date null and revisions empty for copies that were never a Hub commit);
    None if unknown."""
    return copy.deepcopy(_resource("known_manifests.json")["manifests"].get(manifest_sha256))


def link_reference(manifest_in_sha256: str | None) -> dict | None:
    """`resources/link_reference.json` (digests and row counts of the full-benchmark tables) if it was built for the
    download whose linking/local/MANIFEST.json.in has this SHA-256, else None."""
    reference = _resource("link_reference.json")
    if manifest_in_sha256 is None or reference.get("manifest_in_sha256") != manifest_in_sha256:
        return None
    return copy.deepcopy(reference)


# --- inputs of saved runs ------------------------------------------------------------------------------------


def resolve_inputs(run: dict, bench: Benchmark) -> dict:
    """The inputs of a saved shard run.json: its own `inputs`, or, for prefs-bench 0.1-0.3 runs, the ones its
    `benchmark_manifest_sha256` stands for (the current download's MANIFEST.json, else a known manifest). The
    `items` of a run on linked item text may be LINKED_UNKNOWN (see `_legacy_linked_items`)."""
    if "inputs" in run:
        return dict(run["inputs"])
    from textprefbench.text import prompts

    dataset, split, items, where = _legacy_run(run)
    manifest = run["benchmark_manifest_sha256"]
    files = _legacy_files(manifest, bench, where)

    def digest(rel: str) -> str:
        if rel not in files:
            raise InputError(f"{where}: benchmark manifest {manifest[:12]} has no {rel}; pass --data with the copy "
                             "it was run with")
        return "sha256:" + files[rel]

    order, profiles = datasets.user_order_path(dataset, split), datasets.table_path(dataset, "profiles", split)
    inputs = {"candidates": digest(datasets.table_path(dataset, "candidates", split)),
              "user_order": digest(order) if run.get("max_users") is not None else None,
              "public_users": _legacy_public_users(bench, dataset, split, files, [order, profiles]),
              "profiles": digest(profiles)}
    if items == "descriptions":
        inputs["items"] = digest(datasets.table_path(dataset, "item_descriptions", "items"))
    else:
        inputs["items"] = _legacy_linked_items(bench, dataset)
    inputs["prompt"] = prompts.PROMPTS_V1[(datasets.source_of(dataset), "score")]
    return inputs


def _legacy_public_users(bench: Benchmark, dataset: str, split: str, files: Mapping[str, str],
                         rels: list[str]) -> str:
    """The `public_users` of a prefs-bench run, which sampled its users from the published profiles (rows under
    user_order, the files `rels`): the download's if both files are the download's, else USERS_UNKNOWN, which equals
    no current input."""
    if all(files.get(rel) == bench.manifest["files"].get(rel, {}).get("sha256") for rel in rels):
        return bench.input_digest(dataset, "public_users", split)
    return USERS_UNKNOWN


def _legacy_linked_items(bench: Benchmark, dataset: str) -> str:
    """The `items` input of a prefs-bench run on linked item text, which checked that text by the file SHA-256 of
    the download's linking/local/MANIFEST.json.in: "linked:" + the reference table digest; without one, the digest
    of the link output passed as `linked` if it matches the reference; else LINKED_UNKNOWN. Never raises, so that
    the run's other inputs (PAIR_INPUTS, which evaluate compares) still resolve; LINKED_UNKNOWN equals no current
    input, so such a run does not resume."""
    try:
        reference = bench.link_reference(dataset, "item_text", "items")
        if reference.get("digest") is not None:
            return "linked:" + reference["digest"]
        if bench.linked is not None:
            return bench._linked_input(dataset, "item_text", "items")[1]
    except TextPrefBenchError:  # no reference at this revision, or a link output that differs from it
        pass
    return LINKED_UNKNOWN


def _legacy_run(run: dict) -> tuple[str, str, str, str]:
    """(dataset, split, "descriptions" | "linked", how messages name the run) of a prefs-bench run.json."""
    dataset, split = run.get("dataset"), run.get("split")
    if not isinstance(dataset, str) or split not in datasets.SPLITS:
        raise InputError("a run.json without inputs needs its dataset and split: it was not written by prefs-bench")
    where = f"the run.json of {dataset} {split}"
    if not isinstance(run.get("benchmark_manifest_sha256"), str):
        raise InputError(f"{where} records no inputs and no benchmark manifest: start again in another run folder")
    if run.get("task", "score") != "score" or run.get("profiles", "benchmark") != "benchmark":
        raise InputError(f"{where} has a task or profiles but no inputs: it was not written by prefs-bench; start "
                         "again in another run folder")
    items = _LEGACY_ITEMS.get(run.get("items", "public descriptions"))
    if items is None:
        raise InputError(f"{where} has unknown items {run.get('items')!r}: it was not written by prefs-bench")
    return dataset, split, items, where


def _legacy_files(manifest: str, bench: Benchmark, where: str) -> Mapping[str, str]:
    """path -> SHA-256 of the files of the MANIFEST.json with digest `manifest`: the download's, or a known one."""
    if manifest == bench.manifest_sha256():
        return {rel: entry["sha256"] for rel, entry in bench.manifest["files"].items()}
    if (known := known_manifest(manifest)) is not None:
        return known["files"]
    from textprefbench._version import __version__

    raise InputError(f"{where} names benchmark manifest {manifest[:12]}, unknown to textprefbench {__version__}: "
                     "upgrade the package, or pass --data with the copy it was run with")
