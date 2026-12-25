import errno
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

import fakes
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from textprefbench import datasets, fileio
from textprefbench.errors import InputError, RunStopped


def profiles(n=3):
    return pd.DataFrame({"user_id": [f"u{k}" for k in range(n)], "profile_text": ["likes x"] * n,
                         "tags": [["x", "y"]] * n, "writer_model": ["m"] * n})


def candidates():
    return pd.DataFrame({"user_id": ["u0", "u0", "u1", "u1"], "item_id": ["a1", "a2", "a1", "a3"],
                         "label": [1, 0, 0, 1]})


def manifest(root):
    return json.loads((root / "MANIFEST.json").read_text())["files"]


def test_source_of():
    assert datasets.source_of("amazon_movies_tv") == "amazon"
    assert datasets.source_of("goodreads_x") == "goodreads"
    with pytest.raises(InputError, match="did you mean amazon_movies_tv"):
        datasets.source_of("amazom_movies_tv")
    for name in ("yelp_x", "amazon", "amazon_", "Amazon_X", "amazon_x/../y"):
        with pytest.raises(InputError, match="unknown dataset"):
            datasets.source_of(name)


def test_table_path_layers():
    assert datasets.table_path("amazon_x", "candidates", "test") == "data/core/amazon_x/candidates/test.parquet"
    assert datasets.table_path("amazon_x", "item_text", "items") == "data/review_text/amazon_x/item_text/items.parquet"
    assert (datasets.table_path("amazon_x", "profiler_inputs", "train")
            == "data/review_text/amazon_x/profiler_inputs/train.parquet")
    assert (datasets.table_path("amazon_x", "item_metadata", "items")
            == "data/item_metadata/amazon_x/item_metadata/items.parquet")
    assert datasets.user_order_path("amazon_x", "test") == "linking/keys/amazon_x/user_order_test.npy"
    for parts in (("../x", "candidates", "test"), ("amazon_x", "a/b", "test"), ("amazon_x", "candidates", "")):
        with pytest.raises(InputError, match="invalid name"):
            datasets.table_path(*parts)


def test_link_command_is_a_complete_command(tmp_path):
    """The `textprefbench link` command that messages name has every required option."""
    import shlex

    from textprefbench import cli
    from textprefbench.sources import TASKS

    for task in TASKS:
        line = datasets.link_command(task, "amazon_x", tmp_path / "out").strip("`").replace("RAW", str(tmp_path))
        args = cli.build_parser("link").parse_args(shlex.split(line)[1:])
        assert (args.task, args.dataset, args.raw, args.out) == (task, "amazon_x", tmp_path, tmp_path / "out")


def test_write_dataset_layout_and_manifest(tmp_path):
    root = datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates(),
                                                         ("profiles", "test"): profiles()})
    files = manifest(root)
    assert list(files) == sorted(files)
    entry = files["data/core/amazon_x/candidates/test.parquet"]
    path = root / "data/core/amazon_x/candidates/test.parquet"
    assert entry == {"bytes": path.stat().st_size, "sha256": fileio.sha256_file(path), "rows": 4,
                     "columns": {"user_id": "string", "item_id": "string", "label": "int8"},
                     "dataset": "amazon_x", "table": "candidates", "split": "test"}
    assert files["data/core/amazon_x/profiles/test.parquet"]["columns"]["tags"] == "list<element: string>"
    parquet = pq.ParquetFile(path)
    assert parquet.schema_arrow.metadata is None  # no pandas metadata
    assert parquet.metadata.row_group(0).column(0).compression == "ZSTD"
    order = np.load(root / "linking/keys/amazon_x/user_order_test.npy")
    assert order.dtype == np.uint16 and order.tolist() == [0, 1, 2]
    assert files["linking/keys/amazon_x/user_order_test.npy"]["sha256"] == fileio.sha256_file(
        root / "linking/keys/amazon_x/user_order_test.npy")
    assert not list(tmp_path.rglob("*.partial"))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_dataset_directories_are_private(tmp_path):
    """Dataset directories hold source ids and review text: refused in a clone of the repository unless git ignores
    them; a new one is 0700 whatever the umask."""
    clone = fakes.make_clone(tmp_path / "clone", ["/data/"])
    with pytest.raises(InputError, match="the dataset directory .* not ignored by git: write it elsewhere or list it"):
        datasets.write_dataset(clone / "scratch", "amazon_x", {("candidates", "test"): candidates()})
    assert not (clone / "scratch").exists()
    previous = os.umask(0o022)
    try:
        datasets.write_dataset(clone / "data" / "x", "amazon_x", {("candidates", "test"): candidates()})
    finally:
        os.umask(previous)
    assert stat.S_IMODE((clone / "data" / "x").stat().st_mode) == 0o700
    written = clone / "data" / "x" / datasets.table_path("amazon_x", "candidates", "test")
    assert stat.S_IMODE(written.stat().st_mode) == 0o600 and stat.S_IMODE(written.parent.stat().st_mode) == 0o700
    (clone / "visible").mkdir()
    (clone / "data" / "y" / "data").mkdir(parents=True)
    (clone / "data" / "y" / "data" / "core").symlink_to(clone / "visible", target_is_directory=True)
    with pytest.raises(InputError, match="leads out of .* through a symbolic link"):
        datasets.write_dataset(clone / "data" / "y", "amazon_x", {("candidates", "test"): candidates()})
    assert os.listdir(clone / "visible") == []


def test_check_destination_covers_every_file_of_the_write(tmp_path):
    """The checks of a write without its data (for scripts that send requests first): the user_order of a profiles
    table is one of its files."""
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "out" / "linking").mkdir(parents=True)
    (tmp_path / "out" / "linking" / "keys").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    datasets.check_destination(tmp_path / "out", "amazon_x", [("candidates", "test")])
    with pytest.raises(InputError, match="user_order_test.npy leads out of .* through a symbolic link"):
        datasets.check_destination(tmp_path / "out", "amazon_x", [("profiles", "test")])
    with pytest.raises(InputError, match="unknown dataset"):
        datasets.check_destination(tmp_path / "out", "amazn_x", [])
    assert os.listdir(tmp_path / "elsewhere") == []


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="needs POSIX permissions that bind the user")
def test_check_destination_refuses_a_file_it_cannot_write(tmp_path):
    """A folder where a file of the write goes, or a folder that cannot be written on the way to it (also the
    directory itself, which gets the lock file and MANIFEST.json), is refused by the checks before the work, not by
    the write after it."""
    root = tmp_path / "out"
    table = root / datasets.table_path("amazon_x", "profiles", "test")
    table.mkdir(parents=True)
    with pytest.raises(InputError, match="profiles/test.parquet is a folder"):
        datasets.check_destination(root, "amazon_x", [("profiles", "test")])
    table.rmdir()
    for folder in (table.parent, root):
        folder.chmod(0o500)
        try:
            with pytest.raises(InputError, match=f"cannot write .*: {folder} is not a folder this user can write"):
                datasets.check_destination(root, "amazon_x", [("profiles", "test")])
            if folder != root:
                datasets.check_destination(root, "amazon_x", [("candidates", "test")])  # its folder is still missing
                with pytest.raises(InputError, match="is not a folder this user can write"):
                    fileio.write_private(table, lambda path: path.write_text("x"))
        finally:
            folder.chmod(0o700)
    datasets.check_destination(root, "amazon_x", [("profiles", "test")])


def test_check_destination_refuses_an_existing_file_of_another_kind(tmp_path):
    """A file already where the write goes is compared with the data only at the write (a rerun may find its own
    file there), but one that cannot hold the data is refused before the work: not Parquet, a table without the
    table's columns, a user_order that is no permutation of its row numbers of the type a write saves for its
    length (a truncated archive too), or no regular file (a pipe, which reading would wait on for ever), also at
    the lock."""
    root = tmp_path / "out"
    datasets.write_dataset(root, "amazon_x", {("profiles", "test"): profiles(), ("candidates", "test"): candidates()})
    datasets.check_destination(root, "amazon_x", [("profiles", "test")])
    table = root / datasets.table_path("amazon_x", "profiles", "test")
    order = root / datasets.user_order_path("amazon_x", "test")
    arrays = [np.zeros((3, 2)), np.array([0, 1, 1], dtype=np.uint16), np.array([0, 1, 5], dtype=np.uint16),
              np.arange(3, dtype=np.uint32)]  # not 1-D, a repeated or a missing row, uint32 for 3 rows
    saved = []
    for array in arrays:
        np.save(tmp_path / "other.npy", array)
        saved.append((tmp_path / "other.npy").read_bytes())
    np.savez(tmp_path / "other.npz", np.arange(3, dtype=np.uint16))
    for path, what in ((table, "a Parquet file"), (order, "a user_order")):
        kept = path.read_bytes()
        junks = [b"old unfinished data", b""]
        if path == order:
            junks += [*saved, (tmp_path / "other.npz").read_bytes(), b"PK\x03\x04..."]
        for junk in junks:
            path.write_bytes(junk)
            with pytest.raises(InputError, match=f"{path.name} exists and is not {what}"):
                datasets.check_destination(root, "amazon_x", [("profiles", "test")])
        path.write_bytes(kept)
    if hasattr(os, "mkfifo"):
        table.rename(tmp_path / "kept.parquet")
        os.mkfifo(table)
        with pytest.raises(InputError, match="test.parquet exists and is not a regular file"):
            datasets.check_destination(root, "amazon_x", [("profiles", "test")])
        table.unlink()
        (tmp_path / "kept.parquet").rename(table)
        os.mkfifo(root / datasets.LOCK)
        with pytest.raises(InputError, match="MANIFEST.lock exists and is not a regular file"):
            datasets.check_destination(root, "amazon_x", [("profiles", "test")])
        (root / datasets.LOCK).unlink()
    datasets.check_destination(root, "amazon_x", [("profiles", "test")])
    shutil.copyfile(root / datasets.table_path("amazon_x", "candidates", "test"), table)
    with pytest.raises(InputError, match="test.parquet exists and is not a profiles table .column profile_text"):
        datasets.check_destination(root, "amazon_x", [("profiles", "test")])


def test_a_manifest_that_cannot_be_read_now_is_a_system_error(tmp_path, monkeypatch):
    """A failed read of MANIFEST.json (EIO) says nothing of its content: it is passed on, as a failed open is, and
    the file is not called foreign."""
    datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates()})
    open_file = fileio.open_file

    class Failing:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def read(self):
            raise OSError(errno.EIO, os.strerror(errno.EIO), "MANIFEST.json")

    monkeypatch.setattr(fileio, "open_file", lambda path, *args: Failing(open_file(path, *args)))
    with pytest.raises(OSError) as raised:
        datasets.check_destination(tmp_path, "amazon_x", [("candidates", "test")])
    assert raised.value.errno == errno.EIO and not isinstance(raised.value, InputError)


def test_conversion_errors_name_no_value():
    """Values may be source ids or private text: a column of mixed types is named with its types and the first row
    of another type, never with a value."""
    marker = "SYNTHETIC_MARKER"
    for column in ("user_id", "item_id"):
        frame = candidates().astype({column: object})
        frame.loc[0, column], frame.loc[1, column] = 123, marker
        with pytest.raises(InputError) as raised:
            datasets.to_arrow(frame, "candidates", where="t")
        assert marker not in str(raised.value) and f"column {column} mixes value types (int, str; row 1" in str(
            raised.value)
    with pytest.raises(InputError) as raised:
        datasets.to_arrow(candidates().assign(label=[1, 0, 0, 1234567]), "candidates", where="t")
    assert "1234567" not in str(raised.value) and "column label (int64) does not fit int8" in str(raised.value)


@pytest.mark.parametrize("code, error", [(errno.ENOSPC, RunStopped), (errno.EDQUOT, RunStopped),
                                         (errno.EACCES, InputError), (errno.EIO, OSError)])
@pytest.mark.parametrize("stage", ["write", "mode"])
def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch, code, error, stage):
    """Each temporary file is removed whatever stops the write, also one written in part or one whose mode could
    not be set right after it was created; the error is `errors.unwritable` (a full disk or quota: a rerun resumes
    once there is room)."""
    write, chmod = datasets.write_parquet, os.chmod

    def failing(arrow, path):
        if "profiles" in str(path):
            path.write_bytes(b"part")
            raise OSError(code, os.strerror(code), str(path))
        write(arrow, path)

    def failing_mode(path, *args, **kwargs):
        if str(path).endswith(".partial"):
            raise OSError(code, os.strerror(code), str(path))
        return chmod(path, *args, **kwargs)

    if stage == "write":
        monkeypatch.setattr(datasets, "write_parquet", failing)
    else:  # the mode of a new temporary file is set by descriptor or by name
        monkeypatch.setattr(os, "fchmod", lambda *args: failing_mode(".partial"))
        monkeypatch.setattr(os, "chmod", failing_mode)
    for _ in range(3):
        with pytest.raises(error):
            datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates(),
                                                          ("profiles", "test"): profiles()})
    assert not list(tmp_path.rglob("*.partial")) and not (tmp_path / "MANIFEST.json").exists()


@pytest.mark.parametrize("dtype", [object, "string", "str"])
def test_bytes_do_not_depend_on_string_dtype(tmp_path, dtype):
    frame = candidates().astype({"user_id": dtype, "item_id": dtype})
    reference = datasets.write_dataset(tmp_path / "ref", "amazon_x", {("candidates", "test"): candidates()})
    other = datasets.write_dataset(tmp_path / "other", "amazon_x", {("candidates", "test"): frame})
    assert manifest(reference) == manifest(other)


def test_declared_types_are_cast_or_refused(tmp_path):
    wide = candidates().astype({"label": "int64"})
    datasets.write_dataset(tmp_path / "a", "amazon_x", {("candidates", "test"): wide})
    assert manifest(tmp_path / "a")["data/core/amazon_x/candidates/test.parquet"]["columns"]["label"] == "int8"
    with pytest.raises(InputError, match=r"column label \(int64\) does not fit int8"):
        datasets.write_dataset(tmp_path / "b", "amazon_x",
                               {("candidates", "test"): candidates().assign(label=[1, 0, 300, 1])})
    with pytest.raises(InputError, match="column label must be int8, not double"):
        datasets.write_dataset(tmp_path / "c", "amazon_x",
                               {("candidates", "test"): candidates().astype({"label": float})})
    with pytest.raises(InputError, match="needs the columns label"):
        datasets.write_dataset(tmp_path / "d", "amazon_x", {("candidates", "test"): candidates().drop(columns="label")})
    empty = pd.DataFrame({"user_id": pd.Series([], dtype=object), "item_id": pd.Series([], dtype=object)})
    datasets.write_dataset(tmp_path / "e", "amazon_x", {("history", "test"): empty})
    assert manifest(tmp_path / "e")["data/core/amazon_x/history/test.parquet"]["columns"] == {
        "user_id": "string", "item_id": "string"}
    with pytest.raises(InputError, match="only missing values"):
        datasets.write_dataset(tmp_path / "f", "amazon_x", {("extra", "test"): pd.DataFrame({"x": [None, None]})})
    for path in ("b", "c", "d", "f"):
        assert not (tmp_path / path).exists() or not list((tmp_path / path).rglob("*"))


def test_columns_without_values_take_the_declared_type(tmp_path):
    no_tags = profiles().assign(tags=[[], [], []])
    datasets.write_dataset(tmp_path / "a", "amazon_x", {("profiles", "test"): no_tags})
    assert manifest(tmp_path / "a")["data/core/amazon_x/profiles/test.parquet"]["columns"]["tags"] == (
        "list<element: string>")
    assert pd.read_parquet(tmp_path / "a/data/core/amazon_x/profiles/test.parquet").tags.map(len).tolist() == [0] * 3
    missing = profiles().assign(tags=[None, [], None], profile_text=[None] * 3)
    arrow = datasets.to_arrow(missing, "profiles")
    assert str(arrow.schema.field("tags").type) == "list<element: string>" and arrow["tags"].null_count == 2
    assert str(arrow.schema.field("profile_text").type) == "string"
    with pytest.raises(InputError, match="only missing values"):  # an undeclared column still needs a dtype
        datasets.to_arrow(profiles().assign(extra=[[], [], []]), "profiles")


@pytest.mark.parametrize("column, values", [("item_id", ["a1", 2, "a1", "a3"]),
                                            ("label", [[1], 0, 0, 1]),
                                            ("extra", [["a", 1], ["b"], [], ["c"]])])
def test_conversion_errors_name_the_table(tmp_path, column, values):
    with pytest.raises(InputError, match=rf"data/core/amazon_x/candidates/test.parquet: .*{column}"):
        datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates().assign(**{column: values})})
    assert not list(tmp_path.rglob("*.parquet"))


def test_extra_tables_and_columns_keep_their_types(tmp_path):
    items = pd.DataFrame({"item_id": ["a1", "a2"], "rating_count": np.array([3, 0], dtype=np.int64),
                          "rating_mean": [4.5, np.nan]})
    pool = pd.DataFrame({"user_id": ["p1"], "item_id": ["a1"], "rating": np.array([4.0], dtype=np.float32)})
    datasets.write_dataset(tmp_path, "goodreads_x", {("items", "items"): items, ("interactions", "pool"): pool})
    files = manifest(tmp_path)
    assert files["data/core/goodreads_x/items/items.parquet"]["columns"] == {
        "item_id": "string", "rating_count": "int32", "rating_mean": "double"}
    assert files["data/core/goodreads_x/interactions/pool.parquet"]["columns"]["rating"] == "float"


def test_user_order(tmp_path):
    datasets.write_dataset(tmp_path, "amazon_x", {("profiles", "train"): profiles()},
                           user_order={"train": np.array([2, 0, 1], dtype=np.int64)})
    assert np.load(tmp_path / "linking/keys/amazon_x/user_order_train.npy").tolist() == [2, 0, 1]
    for order in ([0, 0, 1], [0, 1], [[0, 1, 2]], [0.0, 1.0, 2.0]):
        with pytest.raises(InputError, match="permutation of range"):
            datasets.write_dataset(tmp_path / "x", "amazon_x", {("profiles", "train"): profiles()},
                                   user_order={"train": np.array(order)})
    with pytest.raises(InputError, match="needs the profiles table"):
        datasets.write_dataset(tmp_path / "y", "amazon_x", {("candidates", "test"): candidates()},
                               user_order={"test": [0, 1]})


def test_rewrite_same_content_and_refuse_other_content(tmp_path):
    tables = {("candidates", "test"): candidates(), ("profiles", "test"): profiles()}
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    before = manifest(tmp_path)
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    assert manifest(tmp_path) == before
    changed = {("candidates", "test"): candidates().assign(label=[0, 1, 0, 1]), ("profiles", "test"): profiles()}
    with pytest.raises(InputError, match="exists with other content"):
        datasets.write_dataset(tmp_path, "amazon_x", changed)
    assert manifest(tmp_path) == before
    path = tmp_path / "data/core/amazon_x/candidates/test.parquet"
    assert fileio.sha256_file(path) == before["data/core/amazon_x/candidates/test.parquet"]["sha256"]
    assert not list(tmp_path.rglob("*.partial"))


def test_datasets_share_one_manifest(tmp_path):
    datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates()})
    datasets.write_dataset(tmp_path, "goodreads_x", {("candidates", "test"): candidates()})
    assert {entry["dataset"] for entry in manifest(tmp_path).values()} == {"amazon_x", "goodreads_x"}


@pytest.mark.parametrize("text", ["[]", "not json", '{"files": {"../x": {}}}', '{"files": {"/x": {}}}'])
def test_refuses_foreign_manifest(tmp_path, text):
    (tmp_path / "MANIFEST.json").write_text(text)
    with pytest.raises(InputError, match="not a benchmark MANIFEST.json"):
        datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates()})
    with pytest.raises(InputError, match="not a benchmark MANIFEST.json"):
        datasets.register_files(tmp_path, [])


def test_refuses_bad_names(tmp_path):
    with pytest.raises(InputError, match="unknown dataset"):
        datasets.write_dataset(tmp_path / "z", "movies", {("candidates", "test"): candidates()})
    with pytest.raises(InputError, match="unique strings"):
        datasets.write_dataset(tmp_path / "z", "amazon_x", {("x", "y"): pd.DataFrame([[1, 2]], columns=["a", "a"])})


def test_register_files(tmp_path):
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "w.npz").write_bytes(b"abc")
    datasets.register_files(tmp_path, ["weights/w.npz"])
    assert manifest(tmp_path) == {"weights/w.npz": {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}
    for rel in ("weights/none.npz", "../outside", "weights"):
        with pytest.raises(InputError, match="is not a file inside"):
            datasets.register_files(tmp_path, [rel])


def rewrite_bytes(root, rel, **options):
    """Rewrite a table file with other writer settings (as another pyarrow or zstd build would) and record it in
    MANIFEST.json as that writer would have; returns the new entry."""
    path = root / rel
    pq.write_table(pq.read_table(path), path, **options)
    files = manifest(root)
    files[rel] |= {"bytes": path.stat().st_size, "sha256": fileio.sha256_file(path)}
    fileio.write_json_atomic(root / "MANIFEST.json", {"files": files})
    return files[rel]


def test_rewrite_keeps_a_file_with_the_same_content_and_other_bytes(tmp_path):
    items = pd.DataFrame({"item_id": ["a1", "a2"], "rating_count": [3, 0], "rating_mean": [4.5, np.nan],
                          "scores": [[1.0, np.nan], []]})
    tables = {("candidates", "test"): candidates(), ("profiles", "test"): profiles(), ("items", "items"): items}
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    rels = ["data/core/amazon_x/candidates/test.parquet", "data/core/amazon_x/items/items.parquet"]
    before = {rel: fileio.sha256_file(tmp_path / rel) for rel in rels}
    for rel in rels:
        rewrite_bytes(tmp_path, rel, compression="snappy", row_group_size=1)
    after = manifest(tmp_path)
    assert all(after[rel]["sha256"] != before[rel] for rel in rels)
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    assert manifest(tmp_path) == after  # file digests, and so run identities, do not change
    assert all(fileio.sha256_file(tmp_path / rel) == after[rel]["sha256"] for rel in rels)
    assert not list(tmp_path.rglob("*.partial")) and not (tmp_path / datasets.LOCK).exists()


def test_rewrite_records_the_file_on_disk(tmp_path):
    tables = {("candidates", "test"): candidates()}
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    rel = "data/core/amazon_x/candidates/test.parquet"
    pq.write_table(pq.read_table(tmp_path / rel), tmp_path / rel, compression="snappy")
    (tmp_path / "MANIFEST.json").unlink()  # e.g. a directory whose MANIFEST.json was lost
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    entry = manifest(tmp_path)[rel]
    assert entry["sha256"] == fileio.sha256_file(tmp_path / rel)
    assert entry["rows"] == 4 and entry["table"] == "candidates"


@pytest.mark.parametrize("table, frame, match", [
    ("candidates", candidates().assign(label=[0, 1, 0, 1]), r"candidates table \(test\) of amazon_x"),
    ("candidates", candidates().astype({"label": "int8"}).assign(extra=1), r"candidates table \(test\) of amazon_x"),
    ("profiles", profiles().assign(tags=[["x"]] * 3), r"profiles table \(test\) of amazon_x"),
])
def test_rewrite_refuses_other_content_and_names_the_table(tmp_path, table, frame, match):
    tables = {("candidates", "test"): candidates(), ("profiles", "test"): profiles()}
    datasets.write_dataset(tmp_path, "amazon_x", tables)
    rewrite_bytes(tmp_path, datasets.table_path("amazon_x", table, "test"), compression="snappy")
    before = manifest(tmp_path)
    with pytest.raises(InputError, match=rf"\(the {match}\) exists with other content"):
        datasets.write_dataset(tmp_path, "amazon_x", tables | {(table, "test"): frame})
    assert manifest(tmp_path) == before and not list(tmp_path.rglob("*.partial"))


def test_rewrite_compares_the_user_order(tmp_path):
    datasets.write_dataset(tmp_path, "amazon_x", {("profiles", "test"): profiles()}, user_order={"test": [2, 0, 1]})
    before = manifest(tmp_path)
    datasets.write_dataset(tmp_path, "amazon_x", {("profiles", "test"): profiles()}, user_order={"test": [2, 0, 1]})
    assert manifest(tmp_path) == before
    with pytest.raises(InputError, match=r"\(the user_order \(test\) of amazon_x\) exists with other content"):
        datasets.write_dataset(tmp_path, "amazon_x", {("profiles", "test"): profiles()}, user_order={"test": [1, 0, 2]})
    assert np.load(tmp_path / "linking/keys/amazon_x/user_order_test.npy").tolist() == [2, 0, 1]


WRITER = """
import sys
from pathlib import Path
import pandas as pd
from textprefbench import datasets
root, names = Path(sys.argv[1]), sys.argv[2:]
for name in names:
    frame = pd.DataFrame({"user_id": [f"u{k}" for k in range(50)], "item_id": [name] * 50, "label": [0, 1] * 25})
    datasets.write_dataset(root, name, {("candidates", "test"): frame, ("history", "test"): frame[["user_id"]]
                                        .assign(item_id=name)})
"""


def writer(root, *names):
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.Popen([sys.executable, "-c", WRITER, str(root), *names], env=env)


def test_concurrent_writers_keep_every_manifest_entry(tmp_path):
    names = [[f"amazon_p{process}_{k}" for k in range(8)] for process in range(4)]
    processes = [writer(tmp_path, *group) for group in names]
    assert [process.wait(timeout=120) for process in processes] == [0] * 4
    files = manifest(tmp_path)
    on_disk = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.parquet"))
    assert sorted(files) == on_disk and len(on_disk) == 2 * 32
    assert not (tmp_path / datasets.LOCK).exists()


def test_a_writer_waits_for_the_lock(tmp_path):
    datasets.write_dataset(tmp_path, "goodreads_x", {("candidates", "test"): candidates()})
    with datasets.manifest_lock(tmp_path):
        process = writer(tmp_path, "amazon_w")
        time.sleep(3)  # long enough for the writer to reach the lock
        assert process.poll() is None and "data/core/amazon_w/candidates/test.parquet" not in manifest(tmp_path)
    assert process.wait(timeout=120) == 0
    assert {entry.get("dataset") for entry in manifest(tmp_path).values()} == {"goodreads_x", "amazon_w"}


def claim_dead_lock(root):
    """A MANIFEST lock of a process of this host and PID namespace that has exited."""
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    fileio.claim_json(root / datasets.LOCK, {"host": socket.gethostname(), "pid": dead.pid, "token": "x",
                                             "pid_namespace": fileio.pid_namespace()})


def test_lock_of_a_dead_process_is_taken_over(tmp_path):
    claim_dead_lock(tmp_path)
    datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates()})
    assert "data/core/amazon_x/candidates/test.parquet" in manifest(tmp_path)
    assert not (tmp_path / datasets.LOCK).exists()


def test_one_writer_takes_over_a_dead_lock(tmp_path):
    """Writers that find the same dead lock at once: only one enters, the others wait for it (no manifest entry is
    lost to two read-modify-writes at a time)."""
    claim_dead_lock(tmp_path)
    start, inside, most = threading.Barrier(12), [0], [0]
    guard = threading.Lock()

    def enter():
        start.wait()
        with datasets.manifest_lock(tmp_path):
            with guard:
                inside[0] += 1
                most[0] = max(most[0], inside[0])
            time.sleep(0.05)
            with guard:
                inside[0] -= 1

    threads = [threading.Thread(target=enter) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert most == [1] and not (tmp_path / datasets.LOCK).exists()
    assert [p.name for p in tmp_path.iterdir()] == []


def test_lock_held_elsewhere_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "LOCK_TIMEOUT", 0.2)
    fileio.claim_json(tmp_path / datasets.LOCK, {"host": "elsewhere", "pid": 1, "token": "x"})
    with pytest.raises(InputError, match="is held by process 1 on elsewhere: wait for that writer"):
        datasets.write_dataset(tmp_path, "amazon_x", {("candidates", "test"): candidates()})
    assert not (tmp_path / "data/core/amazon_x/candidates/test.parquet").exists()
    assert not list(tmp_path.rglob("*.partial"))
    (tmp_path / datasets.LOCK).write_text("not json")
    with pytest.raises(InputError, match="is held by process None"):
        datasets.register_files(tmp_path, [])


@pytest.mark.benchmark
def test_real_core_tables_round_trip(benchmark_root, tmp_path):
    """write_dataset on one dataset's real core tables and user_order gives the benchmark's tables, schemas,
    MANIFEST columns and rows, and user_order bytes."""
    dataset = "goodreads_history_biography"
    reference = manifest(benchmark_root)
    rels = sorted(rel for rel, entry in reference.items()
                  if entry.get("dataset") == dataset and rel.startswith("data/core/"))
    assert len(rels) == 10
    tables = {(reference[rel]["table"], reference[rel]["split"]): pd.read_parquet(benchmark_root / rel) for rel in rels}
    orders = {split: np.load(benchmark_root / datasets.user_order_path(dataset, split)) for split in datasets.SPLITS}
    datasets.write_dataset(tmp_path, dataset, tables, user_order=orders)
    written = manifest(tmp_path)
    for rel in rels:
        mine, theirs = pq.read_table(tmp_path / rel), pq.read_table(benchmark_root / rel)
        assert mine.schema.remove_metadata().equals(theirs.schema.remove_metadata()), rel
        assert mine.equals(theirs), rel
        assert {key: written[rel][key] for key in ("rows", "columns", "dataset", "table", "split")} == {
            key: reference[rel][key] for key in ("rows", "columns", "dataset", "table", "split")}, rel
    for split in datasets.SPLITS:
        rel = datasets.user_order_path(dataset, split)
        assert (tmp_path / rel).read_bytes() == (benchmark_root / rel).read_bytes()
