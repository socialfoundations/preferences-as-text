"""The paper's source databases as DataFrames: `SourceTables`, read by `goodreads.load` and `amazon.load`.

Tables keep the field names of the upstream JSON Lines files (Goodreads books and interactions, Amazon Reviews 2023
metadata and reviews), except that the item key (`book_id`, `parent_asin`) is called `item_id` in both tables. Row
order is part of the data: the paper protocol (`llms_for_md.protocol`) makes its random draws in that order.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from textprefbench import fileio
from textprefbench.datasets import SOURCES
from textprefbench.errors import InputError
from textprefbench.text.render import REVIEW_COLUMNS


@dataclass(frozen=True)
class Fields:
    """The upstream fields of one source that the protocol reads. The review fields are those the renderer reads
    (`textprefbench.text.render.REVIEW_COLUMNS`)."""
    text: str                       # review text; a review is a profile review when long enough
    date: str                       # review date (pandas datetime; missing sorts first)
    votes: str                      # votes that rank an item's community reviews
    popularity: tuple[str, ...]     # item popularity: the first non-missing of these item fields, else 0
    discard: tuple[str, ...]        # fields cleared when the split discards a review's text


FIELDS: Mapping[str, Fields] = {
    "goodreads": Fields(*REVIEW_COLUMNS["goodreads"], popularity=("ratings_count", "text_reviews_count"),
                        discard=("review_text",)),
    "amazon": Fields(*REVIEW_COLUMNS["amazon"], popularity=("rating_number",), discard=("text", "title")),
}


@dataclass(frozen=True, eq=False)
class SourceTables:
    """One category of a source database.

    `interactions`: one row per interaction with `user_id`, `item_id`, `review_id` (unique), `rating` and the
    source's text and date fields (`FIELDS`); users in order of first appearance, each user's rows in source order
    (the protocol sorts them by date, stably). `items`: the catalogue, one row per `item_id`, in catalogue order,
    with the popularity fields. `authors`: Goodreads author_id -> name (empty for Amazon).
    """
    source: str
    category: str
    interactions: pd.DataFrame
    items: pd.DataFrame
    authors: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise InputError(f"unknown source {self.source!r}: use one of {', '.join(SOURCES)}")
        fields = FIELDS[self.source]
        _require_columns(self.interactions,
                         ("user_id", "item_id", "review_id", "rating", fields.text, fields.date, fields.votes),
                         f"{self.source} interactions")
        _require_columns(self.items, ("item_id", *fields.popularity), f"{self.source} items")
        for column in ("user_id", "item_id", "review_id"):
            if self.interactions[column].isna().any():
                raise InputError(f"{self.source} interactions have rows without {column}: drop them in the loader")
        if self.interactions["review_id"].duplicated().any():
            raise InputError(f"{self.source} interactions repeat a review_id: every interaction needs its own id")
        if self.items["item_id"].isna().any() or self.items["item_id"].duplicated().any():
            raise InputError(f"{self.source} items need one row per item_id")
        if not self.interactions["item_id"].isin(self.items["item_id"]).all():
            raise InputError(f"{self.source} interactions name items missing from the catalogue: load the items "
                             "of every interaction")

    @property
    def fields(self) -> Fields:
        return FIELDS[self.source]

    def popularity(self) -> np.ndarray:
        """Popularity per catalogue row (float64): the first non-missing popularity field, else 0."""
        values = pd.Series(np.nan, index=self.items.index, dtype="float64")
        for column in reversed(self.fields.popularity):
            numbers = pd.to_numeric(self.items[column], errors="coerce").astype("float64")
            values = numbers.where(numbers.notna(), values)
        if np.isinf(values.to_numpy()).any() or (values < 0).any():
            raise InputError(f"{self.source} items have negative or infinite popularity counts: fix the source table")
        return values.fillna(0.0).to_numpy(dtype="float64")


def _require_columns(frame: pd.DataFrame, columns, what: str) -> None:
    if missing := [c for c in columns if c not in frame.columns]:
        raise InputError(f"{what} have no column {', '.join(missing)}: load the upstream fields")


def local_copy(db_path: Path | str, tmp_dir: Path | str | None, *, refresh: bool = False) -> Path:
    """`db_path`, or its copy in `tmp_dir`, for file systems without locks. The copy is reused while the source keeps
    the size, times and inode recorded in `<copy>.source`, written only for a source settled
    (`textprefbench.fileio.SETTLED_S`) before the copy began, so a changed or other database is never read in its
    place. `refresh`: copy again. Copies are atomic and private (`_private_path`, files 0600); processes copying one
    database take turns (`<copy>.lock`, where locks work)."""
    db_path = Path(db_path).expanduser()
    if not db_path.is_file():
        raise InputError(f"{db_path} is not a database file: pass the path of the source database")
    if tmp_dir is None or Path(tmp_dir).expanduser().resolve() == db_path.parent.resolve():
        return db_path
    source = db_path.resolve()
    key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    copy = Path(tmp_dir).expanduser() / f"{db_path.stem}-{key}{db_path.suffix}"
    stamp = copy.with_name(copy.name + ".source")

    def version(stat: os.stat_result) -> str:
        return "".join(f"{v}\n" for v in (source, stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns))

    def reusable() -> bool:  # the copy is whole and of the source as it is now
        with contextlib.suppress(OSError):
            stat = source.stat()
            return not refresh and stamp.read_text() == version(stat) and copy.stat().st_size == stat.st_size
        return False

    _private_path(copy, "the copy")
    if reusable():
        return copy
    with _locked(copy.with_name(copy.name + ".lock")):
        if reusable():  # made by another process while this one waited
            return copy
        stamp.unlink(missing_ok=True)
        before, start = source.stat(), time.time()

        def copy_whole(partial: Path) -> None:
            os.close(fileio.create_private(partial))
            shutil.copyfile(source, partial)
            if version(source.stat()) != version(before) or os.stat(partial).st_size != before.st_size:
                raise InputError(f"{db_path} changed while it was copied to {copy.parent}, or the copy is short: "
                                 "check the free space there and run again")

        fileio.write_atomic(copy, copy_whole)
        if start - max(before.st_mtime, before.st_ctime) >= fileio.SETTLED_S:
            with open(stamp, "w", opener=_private) as file:
                file.write(version(before))
    return copy


def _private_path(db_path: Path, flag: str) -> Path:
    """`db_path` resolved, for a source database or its copy (reviews and source user ids): refused in a clone of the
    repository that does not ignore its folder (`textprefbench.fileio.check_private`), where its side files (journal,
    WAL, spill folder, lock, stamp) go too; missing folders are made 0700."""
    path = fileio.check_private(db_path, flag, "write it elsewhere", file=True, git_ignored=False)
    for folder in dict.fromkeys([path.parent, fileio.resolved(db_path.parent, flag)]):
        fileio.check_private(folder, flag, "write it in a folder git ignores")
    fileio.make_private_dirs(path.parent)
    return path


def _private(path, flags: int) -> int:
    """The opener of a file that only its owner can read."""
    return os.open(path, flags, 0o600)


@contextlib.contextmanager
def new_database(db_path: Path | str, flag: str = "--db-path") -> Iterator[Path]:
    """A new source database at `db_path` (`_private_path`; an existing one is refused, before and after): the block
    writes it at the path it gets, in a new folder next to `db_path` that only the owner can open, as do its side
    files; when the block ends without an error, the database (0600) takes the name `db_path` and the folder goes."""
    path = _private_path(Path(db_path).expanduser(), flag)
    if os.path.lexists(path):
        raise InputError(f"{path} exists: write the database to a new path")
    folder = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        yield folder / path.name
        os.chmod(folder / path.name, 0o600)
        try:
            os.link(folder / path.name, path)  # never replaces a database made there meanwhile
        except FileExistsError:
            raise InputError(f"{path} was made by another run meanwhile: write the database to a new path") from None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """An exclusive lock on `path` (created if missing) where the platform and file system support it."""
    try:
        import fcntl
    except ImportError:  # no POSIX locks: the temporary file and the rename still keep copies whole
        fcntl = None
    with open(path, "a", opener=_private) as file:
        locked = False
        if fcntl is not None:
            try:
                fcntl.flock(file, fcntl.LOCK_EX)
                locked = True
            except OSError:  # a file system without locks
                pass
        try:
            yield
        finally:
            if locked:
                fcntl.flock(file, fcntl.LOCK_UN)


def object_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """Text columns as object arrays with None for missing values, on pandas 2 and 3 alike."""
    frame = frame.copy()
    for i, dtype in enumerate(frame.dtypes):
        if isinstance(dtype, pd.StringDtype) or dtype == object:
            column = frame.iloc[:, i].astype(object)
            frame.isetitem(i, column.where(column.notna(), None))
    return frame
