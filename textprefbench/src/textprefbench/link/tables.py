"""Writing and checking linked tables: content digests by default, file SHA-256 too with --strict.

A link output is checked against the reference of the download it is built from (`reference`): the package's
`resources/link_reference.json` when it was built for the download's `linking/local/MANIFEST.json.in` (row counts and
`identity.table_digest` of the full benchmark's 96 tables), else the digests MANIFEST.json.in itself may carry.
Content checks hold under any pandas, pyarrow or zstd version. `--strict` also compares the size and SHA-256 that
MANIFEST.json.in records, which hold only for files written in the pinned environment of `linking/requirements.txt`.

Files are written with fixed settings, through a private temporary file that is checked first and then hard-linked
into place: an existing file is checked, never overwritten. Link outputs hold private text: folders are created
0700 (an empty --out is made 0700) and files 0600 from the start, and `LINKED.json` marks the folder as a link output
of one benchmark revision.
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets, fileio, identity
from textprefbench._version import __version__
from textprefbench.errors import InputError, IntegrityError, RunStopped, unwritable

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

MANIFEST_IN = "linking/local/MANIFEST.json.in"
REQUIREMENTS = "linking/requirements.txt"
LINKED = "LINKED.json"
PARTIAL = ".partial"  # suffix of the temporary file of a table being written
STRICT_PYTHON = (3, 11)
ROW_GROUP_SIZE = 65_536
COMPRESSION_LEVEL = {"profiles": 1, "profiler_inputs": 1}  # zstd; 9 for every other table
REVIEWS = "{dataset}-{part}-reviews.parquet"  # `link reviews` output, part = split or "both"
NO_REFERENCE = (f"textprefbench {__version__} has no reference for this benchmark revision: upgrade it, or use "
                "--strict in the pinned environment")


@dataclass(frozen=True)
class Reference:
    """What a link output is checked against, for one download. `tables`: table path -> {"rows", "digest", "bytes",
    "sha256"} (None where unknown); `derived`: "<dataset>/reviews/<split|both>" -> {"rows", "digest"}."""
    manifest_in_sha256: str
    revision: str | None
    tables: Mapping[str, Mapping]
    derived: Mapping[str, Mapping]

    def entry(self, rel: str, *, strict: bool) -> Mapping:
        """The reference of one table; InputError if the check of this mode is not possible."""
        entry = self.tables.get(rel)
        if entry is None:
            raise InputError(f"the benchmark lists no linked table {rel}: check the dataset name")
        if strict and not (entry["sha256"] and entry["bytes"] is not None):
            raise InputError(f"{MANIFEST_IN} records no SHA-256 for {rel}: drop --strict")
        if not strict and not entry["digest"]:
            raise InputError(NO_REFERENCE)
        return entry

    def derived_entry(self, key: str, *, strict: bool) -> Mapping | None:
        """The reference of a derived output ("<dataset>/reviews/<split|both>"); InputError if there is none in
        content mode, None if there is none under `strict` (the pinned environment stands in for it)."""
        entry = self.derived.get(key)
        if entry is None and not strict:
            raise InputError(NO_REFERENCE)
        return entry

    def dataset_names(self) -> list[str]:
        """The datasets with linked tables, in benchmark order."""
        present = {rel.split("/")[2] for rel in self.tables}
        return [name for name in datasets.DATASETS if name in present] + sorted(present - set(datasets.DATASETS))

    def of(self, dataset: str) -> list[str]:
        """The table paths of one dataset's linked tables, sorted."""
        return sorted(rel for rel in self.tables if rel.split("/")[2] == dataset)


def reference(bench: Benchmark) -> Reference:
    """The reference of the download's link outputs (see the module docstring)."""
    entry = bench.manifest["files"].get(MANIFEST_IN)
    if not isinstance(entry, dict) or not entry.get("sha256"):
        raise InputError(f"{bench.root} has no {MANIFEST_IN}: download the linking part (`textprefbench download "
                         "--include linking`)")
    try:
        listed = json.loads(bench.file(MANIFEST_IN).read_text(encoding="utf-8"))["files"]
        listed = {rel: dict(value) for rel, value in listed.items() if rel.endswith(".parquet")}
    except (KeyError, TypeError, ValueError):
        raise IntegrityError(f"{MANIFEST_IN} of {bench.root} is not a manifest: download the linking part again"
                             ) from None
    packaged = identity.link_reference(entry["sha256"]) or {"tables": {}, "derived": {}}
    tables = {}
    for rel, value in sorted(listed.items()):
        known = packaged["tables"].get(rel, {})
        tables[rel] = {"rows": known.get("rows", value.get("rows")),
                       "digest": known.get("digest") or value.get("digest"),
                       "bytes": value.get("bytes"), "sha256": value.get("sha256")}
    return Reference(entry["sha256"], _revision(bench), tables, dict(packaged["derived"]))


def _revision(bench: Benchmark) -> str | None:
    """The commit of the download: its Hugging Face snapshot or source.json, else, for a plain copy, the first commit
    that served its MANIFEST.json (resources/known_manifests.json); None if unknown."""
    if bench.revision is not None:
        return bench.revision
    known = identity.known_manifest(bench.manifest_sha256())
    return known["revision"] if known is not None else None


# --- the pinned environment of --strict --------------------------------------------------------------------------


def check_strict_environment(bench: Benchmark) -> list[str]:
    """What differs from the pinned environment of `linking/requirements.txt` (and Python 3.11); empty = ok."""
    from importlib import metadata

    problems = []
    if sys.version_info[:2] != STRICT_PYTHON:
        problems.append(f"Python {sys.version_info.major}.{sys.version_info.minor} (needs "
                        f"{'.'.join(map(str, STRICT_PYTHON))})")
    for line in bench.file(REQUIREMENTS).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, pin, version = (part.strip() for part in line.partition("=="))
        if not pin:
            raise IntegrityError(f"{REQUIREMENTS} pins {line!r} loosely: download the linking part again")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            problems.append(f"{name} {installed or 'not installed'} (needs {version})")
    return problems


def require_strict_environment(bench: Benchmark) -> None:
    """InputError unless this is the pinned environment: --strict checks this before any download or read."""
    if problems := check_strict_environment(bench):
        raise InputError(f"--strict needs the pinned environment ({'; '.join(problems)}): use Python "
                         f"{'.'.join(map(str, STRICT_PYTHON))} and pip install -r {bench.root / REQUIREMENTS}")


# --- checking and writing ----------------------------------------------------------------------------------------


def check(path: Path, rel: str, *, strict: bool, reference: Reference) -> None:
    """IntegrityError unless the file at `path` holds the reference table `rel` (rows and content digest; with
    `strict` also size and SHA-256)."""
    if problem := _difference(Path(path), reference.entry(rel, strict=strict), strict):
        raise IntegrityError(f"{path} {problem}: delete it and rerun the link command")


def save(out: Path, rel: str, table: pa.Table, *, strict: bool, reference: Reference) -> Path:
    """Write `table` as `out/rel` with the fixed writer settings, checked against the reference before it takes its
    place; an existing file is checked instead, never overwritten. Returns the path."""
    import pyarrow as pa

    entry = reference.entry(rel, strict=strict)
    path = Path(out) / rel
    if path.exists():
        check(path, rel, strict=strict, reference=reference)
        return path
    if entry["rows"] is not None and table.num_rows != entry["rows"]:
        raise IntegrityError(f"the rebuilt {rel} has {table.num_rows:,} rows, the reference {entry['rows']:,}: check "
                             "the upstream files with --recheck")
    name = rel.split("/")[3]
    if name == "profiler_inputs":  # the writers of the release: pandas metadata, and list<item> for profile tags
        table = pa.Table.from_pandas(table.to_pandas(), preserve_index=False)
    elif name == "profiles":
        index = table.schema.get_field_index("tags")
        table = table.set_column(index, "tags", table.column(index).cast(pa.list_(pa.string())))

    def checked(partial: Path) -> None:
        if problem := _difference(partial, entry, strict):
            raise IntegrityError(f"the rebuilt {rel} {problem}: check the upstream files with --recheck")

    if not write_new(path, table, compression_level=COMPRESSION_LEVEL.get(name, 9), verify=checked, within=out):
        check(path, rel, strict=strict, reference=reference)  # written meanwhile by another process
    return path


def write_new(path: Path, table: pa.Table, *, compression_level: int | None,
              row_group_size: int | None = ROW_GROUP_SIZE, verify: Callable[[Path], None] | None = None,
              within: Path | None = None) -> bool:
    """Write `table` (zstd; None: pyarrow's default level or row groups) to `path` unless it exists: to a private
    temporary file (created 0600, so no other user can read it at any time), checked by `verify`, then hard-linked
    into place (moved, on a file system without hard links). False if `path` existed (nothing written). A file system
    error is `errors.unwritable`; `path` is checked first as `fileio.check_private` checks a file (in `within`)."""
    import pyarrow.parquet as pq

    path = Path(path)
    fileio.check_private(path, "", "choose another --out", file=True, within=within)
    make_private_dirs(path.parent)
    partial = fileio.own_temporary(path, PARTIAL)
    try:
        try:
            descriptor = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(descriptor, "wb") as file:
                pq.write_table(table, file, compression="zstd", compression_level=compression_level,
                               row_group_size=row_group_size)
            os.chmod(partial, 0o600)  # the umask may have removed the owner's bits
        except OSError as error:
            raise _unwritable(path, error) from None
        if verify is not None:
            verify(partial)
        try:
            return fileio.link_new(partial, path)
        except OSError as error:
            raise _unwritable(path, error) from None
    finally:
        partial.unlink(missing_ok=True)


def _unwritable(path: Path, error: OSError) -> InputError | RunStopped | OSError:
    return unwritable(error, f"cannot write {path}", "choose an --out you can write")


def _difference(path: Path, entry: Mapping, strict: bool) -> str | None:
    """How the file at `path` differs from a reference entry, or None."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        rows = pq.ParquetFile(path).metadata.num_rows
        digest = identity.table_digest(path) if entry["digest"] else None
    except (OSError, pa.ArrowException, TypeError) as error:
        return f"is not a readable table ({error})"
    if entry["rows"] is not None and rows != entry["rows"]:
        return f"has {rows:,} rows, the reference {entry['rows']:,}"
    if digest is not None and digest != entry["digest"]:
        return "differs from the reference (content digest)"
    if strict and (path.stat().st_size != entry["bytes"] or fileio.sha256_file(path) != entry["sha256"]):
        return "differs from the reference file SHA-256 (--strict)"
    return None


# --- output folders ----------------------------------------------------------------------------------------------


def protected(bench: Benchmark, linked: Path | None = None) -> list[tuple[Path, str]]:
    """The folders no output may be inside, each with what it is: the download, the link output (`linked`, default
    `bench.linked`), the download's folder in a Hugging Face cache, the Hugging Face cache and the installed
    package."""
    from huggingface_hub import constants

    root = bench.root.resolve()
    linked = bench.linked if linked is None else Path(linked)
    return [(root, f"the benchmark download {bench.root}"),
            *([(linked.resolve(), f"the link output {linked}")] if linked is not None else []),
            *([(root.parents[1], f"the Hugging Face cache folder of {bench.root}")] if root.parent.name == "snapshots"
              else []),
            (Path(constants.HF_HUB_CACHE).resolve(), "the Hugging Face cache"),
            (Path(__file__).resolve().parents[1], "the textprefbench package")]


def check_outside(bench: Benchmark, path: Path, flag: str, fix: str, *, linked: Path | None = None) -> Path:
    """`path` resolved; InputError if a write of it would land inside a `protected` folder (`linked`: the link
    output, default `bench.linked`), also through a final symbolic link or at the link's own name
    (`fileio.destinations`)."""
    places = protected(bench, linked)
    for found in fileio.destinations(path, flag):
        for place, what in places:
            if found.is_relative_to(place):
                raise InputError(f"{f'{flag} ' if flag else ''}{path} is inside {what}: {fix}")
    return fileio.resolved(path, flag)


def check_locations(bench: Benchmark, out: Path, raw: Path | None = None, *, flag: str = "--out",
                    private: bool = True, files: Iterable[Path] = ()) -> None:
    """InputError if `out` (named `flag` in messages) or `raw` is inside a `protected` folder or, unless git ignores
    it, a clone of the repository (`fileio.check_private`; for `out` only if `private`: it will hold private text or
    user ids), if `out` holds the download, or if `raw` is `out`; also if a write of one of `files` (under `out`: the
    files the caller writes, those it replaces included) would land inside a protected folder, which a link or a
    protected folder inside `out` would allow, or, if `private`, `fileio.check_private` refuses it in `out` (else
    `fileio.check_writable`: `out` must not be a file, nor a file a folder or in one this user cannot write, also
    where it exists). The writers that take a benchmark check their folder and files with this before their
    work."""
    def check(path: Path, flag: str, fix: str, private: bool = True) -> Path:
        path = check_outside(bench, path, flag, fix)
        return fileio.check_private(path, flag, fix) if private else fileio.check_writable(path, flag, fix)

    resolved = check(out, flag, "choose a folder outside it", private)
    if bench.root.is_relative_to(resolved):
        raise InputError(f"{flag} {resolved} holds the benchmark download: choose a folder outside it")
    if raw is not None:
        raw = check(raw, "--raw", "keep the upstream files outside it")
        if raw == resolved:
            raise InputError("--raw and --out are the same folder: choose separate folders")
    for path in files:
        check_outside(bench, path, "", "write it elsewhere")
        if private:
            fileio.check_private(path, "", "write it elsewhere", file=True, within=out, replace=True)
        else:
            fileio.check_writable(path, file=True, replace=True)


def open_out(bench: Benchmark, out: Path, reference: Reference, *, raw: Path | None = None) -> Path:
    """Prepare `out` for link outputs: an empty or new folder (created 0700), or an earlier link output of the same
    benchmark revision (its LINKED.json), where the temporary tables that killed link tasks left are removed or
    named (`fileio.remove_orphans`). Returns `out`."""
    check_locations(bench, out, raw)
    out = Path(out)
    marker = out / LINKED
    if marker.exists():
        try:
            built = json.loads(marker.read_text(encoding="utf-8")).get("manifest_in_sha256")
        except (OSError, ValueError, AttributeError):
            built = None
        if built != reference.manifest_in_sha256:
            raise InputError(f"{out} holds a link output of another benchmark revision: choose a new --out")
        fileio.remove_orphans(out.rglob(f"*{PARTIAL}"), PARTIAL, "a link task")
        return out
    if out.exists() and not out.is_dir():
        raise InputError(f"--out {out} is a file: choose a folder")
    if out.exists() and any(out.iterdir()):
        raise InputError(f"{out} is not empty and holds no {LINKED}: choose an empty folder or an earlier link "
                         "output")
    if out.is_dir():  # an empty folder of the user's: private from now on, as a new one would be
        try:
            os.chmod(out, 0o700)
        except OSError as error:
            raise InputError(f"cannot make --out {out} private ({error}): choose a folder of your own") from None
    make_private_dirs(out)
    record(out, reference)
    return out


def record(out: Path, reference: Reference) -> None:
    """Rewrite `out/LINKED.json`: version, benchmark revision, MANIFEST.json.in SHA-256 and the tables present."""
    out = Path(out)
    tables = [rel for rel in reference.tables if (out / rel).is_file()]
    tables += sorted(path.name for path in out.glob(REVIEWS.format(dataset="*", part="*")))
    try:
        fileio.write_json_atomic(out / LINKED, {"version": __version__, "benchmark_revision": reference.revision,
                                                "manifest_in_sha256": reference.manifest_in_sha256, "tables": tables})
        os.chmod(out / LINKED, 0o600)
    except OSError as error:
        raise _unwritable(out / LINKED, error) from None


def make_private_dirs(path: Path) -> None:
    """`fileio.make_private_dirs`; a folder that cannot be made is `_unwritable`."""
    try:
        fileio.make_private_dirs(path)
    except OSError as error:
        raise _unwritable(Path(error.filename or path), error) from None


def rels(dataset: str, names: Iterable[tuple[str, str]]) -> list[str]:
    """Table paths of (table, split) pairs of one dataset."""
    return [datasets.table_path(dataset, table, split) for table, split in names]
