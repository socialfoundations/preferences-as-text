"""The tag matcher with a fake embedder (order, ties, prompts), own item tags (derive, checkpoints) and TagSet."""
import errno
import inspect
import json
import os
import shutil
from pathlib import Path

import fakes
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeEmbedder

from textprefbench import data, datasets, fileio, identity, tags
from textprefbench.errors import InputError, MissingExtra
from textprefbench.llm.profiles import ProfileSet
from textprefbench.text import prompts, render


def test_match_most_similar_first_and_ties_in_vocabulary_order():
    vocabulary = ["a", "b", "c", "d"]
    tag_vectors = np.array([[1, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    items = np.array([[1, 0.1], [0, 2], [3, 3]], dtype=float)
    matched = tags.match_tags(items, vocabulary, tag_vectors, k=3)
    assert matched[0] == ["a", "c", "d"]  # a and c tie (same vector): vocabulary order
    assert matched[1][:2] == ["b", "d"]
    assert matched[2][0] == "d"
    assert tags.match_tags(items, vocabulary, tag_vectors, k=10)[0] == ["a", "c", "d", "b"]  # all four
    similarity = (items / np.linalg.norm(items, axis=1, keepdims=True)) @ (
        tag_vectors / np.linalg.norm(tag_vectors, axis=1, keepdims=True)).T
    for row, best in zip(similarity, tags.match_tags(items, vocabulary, tag_vectors, k=4)):
        expected = [vocabulary[k] for k in np.argsort(-row, kind="stable")]
        assert best == expected
    assert tags.K == 5 and tags.BATCH_SIZE == 50 and tags.ENCODE_BATCH == 32  # the paper's
    for function in (tags.match_tags, tags.item_tag_table, tags.derive):
        assert inspect.signature(function).parameters["k"].default == tags.K


def test_match_blocks_give_the_same_result(monkeypatch):
    rng = np.random.RandomState(0)
    vocabulary = [f"t{k:03d}" for k in range(40)]
    items, tag_vectors = rng.standard_normal((50, 8)), rng.standard_normal((40, 8))
    whole = tags.match_tags(items, vocabulary, tag_vectors, k=5)
    monkeypatch.setattr(tags, "_BLOCK", 7)
    assert tags.match_tags(items, vocabulary, tag_vectors, k=5) == whole


@pytest.mark.parametrize("items, vocabulary, k, match", [
    (np.eye(2), ["b", "a"], 5, "sorted"), (np.eye(2), ["a", "a"], 5, "sorted"),
    (np.eye(2), ["a", "b", "c"], 5, "one row per tag"), (np.zeros((1, 2)), ["a", "b"], 5, "zero row"),
    (np.full((1, 2), np.nan), ["a", "b"], 5, "finite"), (np.array([["x", "y"]]), ["a", "b"], 5, "finite"),
    (np.eye(2), ["a", "b"], 0, "k must be")])
def test_match_refusals(items, vocabulary, k, match):
    with pytest.raises(InputError, match=match):
        tags.match_tags(items, vocabulary, np.eye(2), k=k)


def test_match_keeps_float32_items_and_matches_float64():
    rng = np.random.RandomState(1)
    vocabulary = [f"t{k:02d}" for k in range(30)]
    items, tag_vectors = rng.standard_normal((20, 6)).astype(np.float32), rng.standard_normal((30, 6))
    assert tags._checked_rows(items, "items") is items  # no float64 copy of the whole matrix
    assert tags.match_tags(items, vocabulary, tag_vectors, k=4) == tags.match_tags(
        items.astype(np.float64), vocabulary, tag_vectors, k=4)


def test_embed_checks_texts():
    model = FakeEmbedder({"x": [3, 4]})
    np.testing.assert_allclose(tags.embed(model, ["x"]), [[0.6, 0.8]], rtol=1e-6)
    with pytest.raises(InputError, match="non-empty"):
        tags.embed(model, [])
    with pytest.raises(InputError, match="non-empty"):
        tags.embed(model, [""])


def test_load_embedder_names_the_extra(monkeypatch):
    def require(module, extra):
        raise MissingExtra(f"{module} is not installed: pip install './textprefbench[{extra}]'")

    monkeypatch.setattr(tags, "require", require)
    with pytest.raises(MissingExtra, match=r"textprefbench\[tags\]"):
        tags.load_embedder()


# --- own item tags ---------------------------------------------------------------------------------------------


def embedder(**options) -> tags.Embedder:
    return tags.Embedder(FakeEmbedder(**options), "fake/embedder", "r1", "c" * 40)


def described(commit: str | None = "c" * 40) -> tags.Embedder:
    """The model-less Embedder of `embedder()` (what describe_embedder gives; commit None: not cached yet)."""
    return tags.Embedder(None, "fake/embedder", "r1", commit)


def test_vocabulary_is_sorted_and_checked():
    frame = pd.DataFrame({"tags": [["b", "a"], ["a", "c"], []]})
    assert tags.vocabulary(frame) == ["a", "b", "c"]
    for bad, match in (([["a", "MARKER"], ["a", " "]], r"in row 1 is empty or not text \(str\)"),
                       ([["a", ["MARKER"]]], r"in row 0 is empty or not text \(list\)"), ([[]], "no tags"),
                       ([["a"], "MARKER"], r"must be lists of text, not str \(row 1\)")):
        with pytest.raises(InputError, match=match) as error:  # the row, never a tag: tags may hold private text
            tags.vocabulary(pd.DataFrame({"tags": bad}))
        assert "MARKER" not in str(error.value)
    with pytest.raises(InputError, match=r"the profiles of goodreads_x \(train\) have no tags"):
        tags.vocabulary(pd.DataFrame({"tags": [[]]}), where="goodreads_x (train)")


def test_tag_texts_follow_the_paper_per_source(linked_bench):
    for dataset in linked_bench.datasets:
        texts = tags.tag_texts(linked_bench, dataset)
        items = linked_bench.items(dataset).item_id.tolist()
        assert texts.index.tolist() == items
        full = linked_bench.item_text(dataset)
        if dataset.startswith("goodreads"):
            assert texts.tolist() == [full[item] for item in items]
        else:
            concise = linked_bench.item_metadata(dataset, ["text_concise"]).set_index("item_id").text_concise
            for item in items:
                reviews = render.split_item_text(full[item])[1][:3]
                assert texts[item] == render.concise_item_text(concise[item], reviews)
    assert any("Community User Reviews:" in text for text in tags.tag_texts(linked_bench, "amazon_x"))
    with pytest.raises(InputError, match="comes from a link output"):
        tags.tag_texts(data.Benchmark(linked_bench.root), "amazon_x")


def test_item_tag_table_embeds_blocks_in_item_order(linked_bench):
    model = embedder()
    tables = tags.item_tag_table(linked_bench, "amazon_x", model, batch_size=7, k=3)
    items = sorted(linked_bench.items("amazon_x").item_id)
    texts = tags.tag_texts(linked_bench, "amazon_x")
    calls = model.model.calls
    item_calls = [call for call in calls if call[1] is not None]
    assert [len(call[0]) for call in item_calls] == [7] * 11 + [3]  # blocks of batch_size items
    assert [text for call in item_calls for text in call[0]] == [texts[item] for item in items]
    assert {call[1] for call in item_calls} == {prompts.TAG_QUERY["amazon"]} and {call[2] for call in item_calls} == {
        tags.ENCODE_BATCH}
    tag_calls = [call for call in calls if call[1] is None]
    assert [call[2] for call in tag_calls] == [7, 7]  # one call per vocabulary, with batch_size
    for split, table in tables.items():
        words = tags.vocabulary(linked_bench.profiles("amazon_x", split))
        assert tag_calls[list(datasets.SPLITS).index(split)][0] == words
        assert table.item_id.tolist() == items and set(table.vocabulary) == {split}
        vectors = tags.embed(FakeEmbedder(), [texts[item] for item in items], prompt=prompts.TAG_QUERY["amazon"])
        assert table.tags.tolist() == tags.match_tags(vectors, words, tags.embed(FakeEmbedder(), words), k=3)


def test_derive_files_skip_and_refusals(linked_bench, tmp_path, capsys):
    own = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "profiles"))
    out = tmp_path / "tags"
    paths = tags.derive(linked_bench, "goodreads_x", out, embedder(), profiles=own, batch_size=9)
    assert paths == [out / "goodreads_x" / f"item_tags-{split}.parquet" for split in datasets.SPLITS]
    found = tags.TagSet(out)
    for split in datasets.SPLITS:
        provenance = found.provenance("goodreads_x", split)
        words = tags.vocabulary(own.table("goodreads_x", split))
        assert provenance["profiles"] == "own:" + own.digest("goodreads_x", split)
        assert provenance["writer_model"] == "fake/own-writer" and provenance["missing_profiles"] == 0
        assert provenance["vocabulary"]["size"] == len(words) and provenance["k"] == tags.K
        assert provenance["embedder_commit"] == "c" * 40 and provenance["item_text"]["item_metadata"] is None
        assert {tag for row in found.item_tags("goodreads_x", split) for tag in row} <= set(words)
        assert all(len(row) == tags.K for row in found.item_tags("goodreads_x", split))
    table = found.table("goodreads_x")
    assert list(table.columns) == ["item_id", "vocabulary", "tags"] and len(table) == 2 * 80
    assert table[["item_id", "vocabulary"]].equals(table[["item_id", "vocabulary"]].sort_values(
        ["item_id", "vocabulary"], ignore_index=True))
    assert not (out / "goodreads_x" / ".work").exists()  # removed once both vocabularies are written
    again = embedder()
    assert tags.derive(linked_bench, "goodreads_x", out, again, profiles=own, batch_size=9) == paths
    assert again.model.calls == [] and "already in" in capsys.readouterr().err
    with pytest.raises(InputError, match=r"\(k differ\): use another --out"):
        tags.derive(linked_bench, "goodreads_x", out, embedder(), profiles=own, batch_size=9, k=2)
    with pytest.raises(InputError, match="profiles, vocabulary, writer_model differ"):
        tags.derive(linked_bench, "goodreads_x", out, embedder(), batch_size=9)  # the published profiles


def test_k_is_checked_before_embedding(linked_bench, tmp_path):
    for k in (0, True):
        for run in (lambda model: tags.item_tag_table(linked_bench, "goodreads_x", model, k=k),
                    lambda model: tags.derive(linked_bench, "goodreads_x", tmp_path / "out", model, k=k)):
            model = embedder()
            with pytest.raises(InputError, match="k must be"):
                run(model)
            assert model.model.calls == []


def test_derive_never_writes_into_a_protected_folder_inside_out(linked_bench, tmp_path):
    """A dataset folder of `out` linked into the download or the link output: refused before embedding."""
    out = tmp_path / "out"
    shutil.copytree(linked_bench.linked, out / "goodreads_x")
    (out / "amazon_x").symlink_to(linked_bench.root, target_is_directory=True)
    bench = data.Benchmark(linked_bench.root, linked=out / "goodreads_x")
    for dataset, what in (("goodreads_x", "the link output"), ("amazon_x", "the benchmark download")):
        model = embedder()
        with pytest.raises(InputError, match=f"item_tags-[a-z]+.parquet is inside {what}"):
            tags.derive(bench, dataset, out, model, batch_size=9)
        assert model.model.calls == [] and not list(out.glob(f"{dataset}/item_tags-*"))


def test_derive_resumes_from_its_chunks(linked_bench, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tags, "CHUNK", 20)  # chunks of two blocks of 10 items
    out = tmp_path / "tags"
    with pytest.raises(RuntimeError, match="fail_after"):
        tags.derive(linked_bench, "amazon_x", out, embedder(fail_after=5), batch_size=10)
    work = out / "amazon_x" / ".work"
    assert len(list(work.glob("emb-*-*.npy"))) == 2  # chunks 0 and 1 (four blocks) were saved
    (work / "emb-0123456789abcdef-0.npy").write_bytes(b"stale")  # another key: removed
    resumed = embedder()
    capsys.readouterr()
    tags.derive(linked_bench, "amazon_x", out, resumed, batch_size=10, splits=["train"])
    item_calls = [call for call in resumed.model.calls if call[1] is not None]
    assert len(item_calls) == 4  # the 40 items after the saved chunks
    total = len(tags.tag_texts(linked_bench, "amazon_x"))
    progress = [line.split(", ")[0] for line in capsys.readouterr().err.splitlines() if "item texts embedded" in line]
    assert progress == [f"amazon_x: {n} of {total} item texts embedded" for n in (60, total)]  # one per new chunk
    assert not (work / "emb-0123456789abcdef-0.npy").exists() and work.is_dir()  # kept for the test split
    whole = tags.item_tag_table(linked_bench, "amazon_x", embedder(), batch_size=10, splits=["train"])["train"]
    assert tags.TagSet(out).item_tags("amazon_x", "train").tolist() == whole.tags.tolist()
    other = embedder()
    tags.derive(linked_bench, "amazon_x", out, other, batch_size=10, splits=["test"])
    assert [call for call in other.model.calls if call[1] is not None] == [] and not work.exists()


def test_derive_removes_only_its_checkpoints(linked_bench, tmp_path, monkeypatch):
    """Only its own chunk files are removed, once both vocabularies are done; a .work link is refused."""
    monkeypatch.setattr(tags, "CHUNK", 20)
    out = tmp_path / "tags"
    work = out / "amazon_x" / ".work"
    stale = [work / "emb-0123456789abcdef-0.npy", work / f".emb-0123456789abcdef-0.npy.{'ab' * 16}.tmp"]
    others = [work / name for name in ("notes.txt", "emb-project.npy", ".emb-debug.npy.manual.tmp",
                                       ".emb-0-0.npy.ab12.tmp")]
    work.mkdir(parents=True)
    for path in (*stale, *others):
        path.write_bytes(b"x")
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=10, splits=["train"])
    assert not any(path.exists() for path in stale) and len(tags._checkpoints(work)) == 4  # this derive's chunks
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=10, splits=["test"])
    assert tags._checkpoints(work) == set() and all(path.read_bytes() == b"x" for path in others)
    for path in stale:
        path.write_bytes(b"x")
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=10)  # nothing to derive: nothing removed
    assert all(path.read_bytes() == b"x" for path in (*stale, *others))
    elsewhere = tmp_path / "elsewhere"
    work.rename(elsewhere)
    work.symlink_to(elsewhere, target_is_directory=True)
    path = tags.tags_path(out, "amazon_x", "test")
    path.unlink()
    with pytest.raises(InputError, match=r"\.work is a link: the checkpoints of a derive go in a folder of its own"):
        tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=10)
    assert all((elsewhere / path.name).read_bytes() == b"x" for path in (*stale, *others))


def test_provenance_is_bound_to_its_table(linked_bench, tmp_path, monkeypatch):
    own = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "profiles"))
    out, other = tmp_path / "tags", tmp_path / "other"
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    tags.derive(linked_bench, "amazon_x", other, embedder(), profiles=own, batch_size=9)
    path = tags.tags_path(out, "amazon_x", "test")
    path.write_bytes(tags.tags_path(other, "amazon_x", "test").read_bytes())  # the table of other profiles
    assert tags.pending(linked_bench, "amazon_x", out, described(), batch_size=9) == ["test"]
    swapped = tags.TagSet(out)
    for read in (lambda: swapped.provenance("amazon_x", "test"), lambda: swapped.item_tags("amazon_x", "test"),
                 lambda: swapped.table("amazon_x"), lambda: swapped.digest("amazon_x", "test"),
                 lambda: linked_bench.item_tags("amazon_x", "test", own=swapped)):  # every reader checks it
        with pytest.raises(InputError, match="describes another table than item_tags-test.parquet"):
            read()
    # A replacement stopped after the new table, before its .json: the old .json no longer vouches for it.
    path.unlink()

    def stop(*args):
        raise OSError("stopped")

    monkeypatch.setattr(fileio, "write_json_atomic", stop)
    with pytest.raises(OSError, match="stopped"):
        tags.derive(linked_bench, "amazon_x", out, embedder(), profiles=own, batch_size=9, splits=["test"])
    assert path.is_file() and not path.with_suffix(".json").exists()


def _kept(files):
    return {file: (file.stat().st_ino, file.read_bytes()) for file in files}


def _tag_table(bench, out, monkeypatch):
    """(the files to keep, those whose reads fail, the read to fail, the embedder, the calls that read them)."""
    tags.derive(bench, "amazon_x", out, embedder(), batch_size=9)
    path, again = tags.tags_path(out, "amazon_x", "test"), embedder()
    return [path, path.with_suffix(".json")], [path], (datasets, "read_parquet"), again, [
        lambda: tags.derive(bench, "amazon_x", out, again, batch_size=9),
        lambda: tags.pending(bench, "amazon_x", out, described(), batch_size=9),
        lambda: tags.TagSet(out).item_tags("amazon_x", "test")]


def _chunks(bench, out, monkeypatch):
    monkeypatch.setattr(tags, "CHUNK", 20)
    with pytest.raises(RuntimeError, match="fail_after"):
        tags.derive(bench, "amazon_x", out, embedder(fail_after=5), batch_size=10)
    chunks, again = sorted((out / "amazon_x" / ".work").glob("emb-*-*.npy")), embedder()
    assert len(chunks) == 2
    return chunks, chunks, (np, "load"), again, [lambda: tags.derive(bench, "amazon_x", out, again, batch_size=10)]


@pytest.mark.parametrize("number", [errno.EIO, errno.EACCES])
@pytest.mark.parametrize("target", [_tag_table, _chunks], ids=["tag table", "chunk"])
def test_a_file_that_cannot_be_read_is_kept(linked_bench, tmp_path, monkeypatch, target, number):
    """A failed read is no evidence a file must be made again: the OSError passes, nothing embedded or replaced."""
    files, unreadable, (module, name), again, calls = target(linked_bench, tmp_path / "tags", monkeypatch)
    kept, read = _kept(files), getattr(module, name)

    def failing(path, *args, **kwargs):
        if Path(path) in unreadable:
            raise OSError(number, os.strerror(number), str(path))
        return read(path, *args, **kwargs)

    monkeypatch.setattr(module, name, failing)
    for call in calls:
        with pytest.raises(OSError) as raised:
            call()
        assert raised.value.errno == number and not isinstance(raised.value, InputError)
    assert again.model.calls == [] and _kept(files) == kept


def _added_column(table, path):
    pq.write_table(table.append_column("created", pa.array([pd.Timestamp("2026-01-01")] * table.num_rows)), path)


def _string_view(table, path):
    """Text columns as string_view, as pandas 3 or Polars may write them."""
    try:
        pq.write_table(table.cast(pa.schema([field.with_type(
            pa.list_(pa.string_view()) if field.name == "tags" else pa.string_view()
            if datasets.is_string_type(field.type) else field.type) for field in table.schema])), path)
    except (AttributeError, pa.ArrowNotImplementedError) as error:
        pytest.skip(f"pyarrow {pa.__version__} cannot write string_view to Parquet ({error})")


@pytest.mark.parametrize("folder, rewrite", [("k=5", _added_column), ("model=small", _added_column),
                                             ("tags", _string_view)])
def test_a_rewritten_table_reads_the_same_tags_with_the_same_digest(linked_bench, tmp_path, folder, rewrite):
    """Hive-like folder names, extra columns or string_view columns change neither the tags nor the digest."""
    out = tmp_path / folder
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    found = tags.TagSet(out)
    expected, digest = found.item_tags("amazon_x", "test"), found.digest("amazon_x", "test")
    assert list(found.table("amazon_x").columns) == list(tags.COLUMNS)
    path = tags.tags_path(out, "amazon_x", "test")
    rewrite(pq.read_table(path, partitioning=None), path)
    again = tags.TagSet(out)
    assert again.digest("amazon_x", "test") == digest and again.item_tags("amazon_x", "test").equals(expected)
    assert tags.pending(linked_bench, "amazon_x", out, described(), batch_size=9) == []


def test_pending_checks_before_the_load_and_redoes_a_stopped_write(linked_bench, tmp_path, capsys):
    out = tmp_path / "tags"
    known = described()
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == list(datasets.SPLITS)
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == []
    with pytest.raises(InputError, match=r"\(k differ\): use another --out"):
        tags.pending(linked_bench, "amazon_x", out, known, batch_size=9, k=2)
    uncached = described(None)  # commit not known before the load
    assert tags.pending(linked_bench, "amazon_x", out, uncached, batch_size=9) == list(datasets.SPLITS)
    with pytest.raises(InputError, match="batch_size, embedder_commit differ"):
        tags.pending(linked_bench, "amazon_x", out, uncached, batch_size=8)
    # The Parquet written, the .json not (a job stopped between the two writes): made again in the same folder.
    path = tags.tags_path(out, "amazon_x", "test")
    path.with_suffix(".json").unlink()
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == ["test"]
    capsys.readouterr()
    again = embedder()
    tags.derive(linked_bench, "amazon_x", out, again, batch_size=9)
    assert "incomplete" in capsys.readouterr().err and again.model.calls
    assert tags.TagSet(out).provenance("amazon_x", "test")["batch_size"] == 9
    path.with_suffix(".json").write_text("{")  # a .json cut short
    assert tags.pending(linked_bench, "amazon_x", out, known, batch_size=9) == ["test"]


def test_both_vocabularies_of_a_folder_share_their_settings(linked_bench, tmp_path):
    """A model is selected on train and tested on test: both splits of a folder need one setting."""
    from textprefbench.models.tag_features import check_item_tags

    out = tmp_path / "tags"
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9, splits=["test"])
    for call in (tags.derive, tags.pending):
        model = embedder() if call is tags.derive else described()
        with pytest.raises(InputError, match=r"holds the test item tags of other settings \(k differ\)"):
            call(linked_bench, "amazon_x", out, model, batch_size=9, splits=["train"], k=2)
        with pytest.raises(InputError, match=r"embedder, embedder_commit, embedder_revision differ"):
            call(linked_bench, "amazon_x", out, tags.Embedder(model.model, "other/embedder", "r2", "d" * 40),
                 batch_size=9, splits=["train"])
    assert tags.pending(linked_bench, "amazon_x", out, described(None), batch_size=9,
                        splits=["train"]) == ["train"]  # the commit is checked once known
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9, splits=["train"])
    found = tags.TagSet(out)
    assert found.mixed_settings("amazon_x") == []
    check_item_tags(linked_bench, "amazon_x", "train", tags=found)
    meta = tags.tags_path(out, "amazon_x", "train").with_suffix(".json")
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"k": 2}))  # e.g. a folder made by hand
    assert found.mixed_settings("amazon_x") == ["k"]
    with pytest.raises(InputError, match=r"two vocabularies of amazon_x .* \(k differ\)"):
        check_item_tags(linked_bench, "amazon_x", "test", tags=found)


def test_split_vocabulary_names_the_dataset_and_split(linked_bench, tmp_path):
    root = fakes.write_own_profiles(linked_bench, tmp_path / "profiles")
    path = root / "amazon_x" / "profiles-train.parquet"
    table = pq.read_table(path)
    pq.write_table(table.set_column(table.column_names.index("tags"), "tags",
                                    pa.array([[]] * table.num_rows, table.schema.field("tags").type)), path)
    with pytest.raises(InputError, match=r"the profiles of amazon_x \(train\) have no tags"):
        tags.split_vocabulary(linked_bench, "amazon_x", "train", ProfileSet(root))


def test_derive_needs_complete_own_profiles(linked_bench, tmp_path):
    own = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "profiles", drop=2))
    with pytest.raises(InputError, match=r"own profiles cover 10 of 12 users of amazon_x \(test\): profile "
                                         "them again with `textprefbench profile --split test` and more "
                                         "--attempts .* into a new --out"):
        tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), profiles=own)
    assert not (tmp_path / "tags").exists()  # a refused derive leaves no folder
    tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), profiles=own, allow_missing=True)
    assert tags.TagSet(tmp_path / "tags").provenance("amazon_x", "test")["missing_profiles"] == 2


def test_tag_set_checks_its_files(linked_bench, tmp_path):
    tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), splits=["test"])
    found = tags.TagSet(tmp_path / "tags")
    with pytest.raises(InputError, match="--linked DIR --profiles DIR --dataset amazon_x --split train .*with the "
                                         "--profiles of the other item tags"):
        found.item_tags("amazon_x", "train")
    path = tags.tags_path(tmp_path / "tags", "amazon_x", "test")
    table = pq.read_table(path)
    for change, match in ((lambda t: t.slice(0, 3).append_column("x", pa.array([1, 2, 3])).drop_columns("tags"),
                           "lacks the column tags"),
                          (lambda t: pa.concat_tables([t, t.slice(0, 1)]), "its own item_id"),
                          (lambda t: t.set_column(1, "vocabulary", pa.array(["train"] * t.num_rows)),
                           "vocabulary test"),
                          (lambda t: t.set_column(2, "tags", pa.array(["x"] * t.num_rows)), "lists of text")):
        pq.write_table(change(table), path)
        with pytest.raises(InputError, match=match):
            tags.TagSet(tmp_path / "tags").item_tags("amazon_x", "test")
    pq.write_table(table.slice(1), path)  # an item missing: the catalogue check of Benchmark.item_tags
    meta = path.with_suffix(".json")
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"table": identity.table_digest(table.slice(1))}))
    with pytest.raises(InputError, match="do not tag every item of the items table"):
        linked_bench.item_tags("amazon_x", "test", own=tags.TagSet(tmp_path / "tags"))
    with pytest.raises(InputError, match="not a folder"):
        tags.TagSet(tmp_path / "nowhere")


def test_the_default_revision_follows_the_model(tmp_path):
    """Without a revision: EMBEDDER's pinned one, the latest for another model, none for a local folder."""
    assert tags.describe_embedder().revision == tags.EMBEDDER_REVISION
    assert tags.describe_embedder("org/other").revision is None
    assert tags.describe_embedder(str(tmp_path)).revision is None
    with pytest.raises(InputError, match="is the one of .*revision= in Python"):
        tags.describe_embedder("org/other", revision=tags.EMBEDDER_REVISION)


def test_open_embedder_records_the_snapshot_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(tags, "load_embedder", lambda *args, **kwargs: FakeEmbedder())
    snapshot = tmp_path / "models--x--y" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda name, file, revision=None: str(snapshot / file))
    found = tags.open_embedder("x/y", revision="main")
    expected = ("x/y", "main", "a" * 40, "cpu", "float32")
    assert (found.name, found.revision, found.commit, found.device, found.dtype) == expected
    local = tags.open_embedder(str(snapshot), revision=None)
    assert local.commit is None and local.revision is None
    with pytest.raises(InputError, match="is a folder"):
        tags.open_embedder(str(snapshot), revision="main")
    assert json.loads(json.dumps({"device": found.device}))  # plain text


@pytest.mark.skipif(not os.environ.get("TEXTPREFBENCH_EMBEDDER"),
                    reason="set TEXTPREFBENCH_EMBEDDER to a small sentence-transformers model (downloaded once)")
def test_the_real_library_loads_embeds_and_tags():
    """The calls into sentence-transformers, on a small CPU model: CI runs this at the extra's lower bound."""
    pytest.importorskip("sentence_transformers")
    name = os.environ["TEXTPREFBENCH_EMBEDDER"]
    embedder = tags.open_embedder(name, revision="main", device="cpu")  # load_embedder, and the snapshot commit
    model = embedder.model
    assert embedder.device == "cpu" and embedder.dtype.endswith("float32") and len(embedder.commit or "") == 40
    vectors = tags.embed(model, ["a dark tale", "a big war"], prompt=prompts.TAG_QUERY["goodreads"], batch_size=1)
    assert vectors.dtype == np.float32 and vectors.shape[0] == 2
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
    assert not np.allclose(vectors, tags.embed(model, ["a dark tale", "a big war"]))  # the prompt is used
    vocabulary = ["cosy", "dark", "war"]
    found = tags.match_tags(tags.embed(model, ["A grim tale", "A big war"], prompt=prompts.TAG_QUERY["goodreads"]),
                            vocabulary, tags.embed(model, vocabulary), k=2)
    assert len(found) == 2 and all(len(row) == 2 and set(row) <= set(vocabulary) for row in found)
