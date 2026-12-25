"""The embedding tag matcher with a fake embedder: order (most similar first, ties in vocabulary order), prompts;
the derivation of own item tags (vocabularies, item texts, blocks, checkpoints, files) and TagSet."""
import errno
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


def test_match_blocks_give_the_same_result(monkeypatch):
    rng = np.random.RandomState(0)
    vocabulary = [f"t{k:03d}" for k in range(40)]
    items, tag_vectors = rng.standard_normal((50, 8)), rng.standard_normal((40, 8))
    whole = tags.match_tags(items, vocabulary, tag_vectors, k=5)
    monkeypatch.setattr(tags, "_BLOCK", 7)
    assert tags.match_tags(items, vocabulary, tag_vectors, k=5) == whole


def test_match_checks_inputs():
    vectors = np.eye(2)
    with pytest.raises(InputError, match="sorted"):
        tags.match_tags(vectors, ["b", "a"], vectors)
    with pytest.raises(InputError, match="sorted"):
        tags.match_tags(vectors, ["a", "a"], vectors)
    with pytest.raises(InputError, match="one row per tag"):
        tags.match_tags(vectors, ["a", "b", "c"], vectors)
    with pytest.raises(InputError, match="zero row"):
        tags.match_tags(np.zeros((1, 2)), ["a", "b"], vectors)
    with pytest.raises(InputError, match="finite"):
        tags.match_tags(np.full((1, 2), np.nan), ["a", "b"], vectors)
    with pytest.raises(InputError, match="k must be"):
        tags.match_tags(vectors, ["a", "b"], vectors, k=0)


def test_item_tags_prompt_on_items_only():
    vocabulary = ["cosy", "dark", "epic"]
    goodreads = prompts.TAG_QUERY["goodreads"]
    model = FakeEmbedder({"cosy": [1, 0, 0], "dark": [0, 1, 0], "epic": [0, 0, 1],
                          "A grim tale": [0.1, 1, 0.3], "A big war": [0, 0.2, 1]})
    texts = pd.Series(["A grim tale", "A big war"], index=["b2", "b1"])
    result = tags.item_tags(model, texts, vocabulary, source="goodreads_fantasy_paranormal", k=2)
    assert result.to_dict() == {"b2": ["dark", "epic"], "b1": ["epic", "dark"]}
    assert result.index.name == "item_id" and result.name == "tags"
    assert model.calls[0][:2] == (vocabulary, None)
    assert model.calls[1][:2] == (["A grim tale", "A big war"], goodreads)
    with pytest.raises(InputError, match="unique item ids"):
        tags.item_tags(model, pd.Series(["A big war"] * 2, index=["b1", "b1"]), vocabulary, source="goodreads")
    with pytest.raises(InputError, match="unknown dataset"):
        tags.item_tags(model, texts, vocabulary, source="steam")


def test_item_tags_checks_vocabulary_and_k_before_embedding():
    model = FakeEmbedder({"a": [1, 0], "b": [0, 1], "x": [1, 1]})
    texts = pd.Series(["x"], index=["i1"])
    for vocabulary, k, match in ((["b", "a"], 1, "sorted"), (["a", "a"], 1, "sorted"), ([], 1, "sorted"),
                                 (["a", 1], 1, "strings"), (["a", "b"], 0, "k must be"),
                                 (["a", "b"], True, "k must be")):
        with pytest.raises(InputError, match=match):
            tags.item_tags(model, texts, vocabulary, source="amazon", k=k)
    assert model.calls == []  # nothing was embedded


def test_match_keeps_float32_items_and_matches_float64():
    rng = np.random.RandomState(1)
    vocabulary = [f"t{k:02d}" for k in range(30)]
    items, tag_vectors = rng.standard_normal((20, 6)).astype(np.float32), rng.standard_normal((30, 6))
    assert tags._checked_rows(items, "items") is items  # no float64 copy of the whole matrix
    assert tags.match_tags(items, vocabulary, tag_vectors, k=4) == tags.match_tags(
        items.astype(np.float64), vocabulary, tag_vectors, k=4)
    with pytest.raises(InputError, match="finite"):
        tags.match_tags(np.array([["x", "y"]]), ["a", "b"], np.eye(2))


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


@pytest.fixture
def linked_bench(fake_benchmark_copy):
    """The fake download with its link output referenced (readable)."""
    return data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))


def embedder(**options) -> tags.Embedder:
    return tags.Embedder(FakeEmbedder(**options), "fake/embedder", "r1", "c" * 40)


def described(commit: str | None = "c" * 40) -> tags.Embedder:
    """The model-less Embedder of `embedder()` (what describe_embedder gives; commit None: not cached yet)."""
    return tags.Embedder(None, "fake/embedder", "r1", commit)


def test_defaults_are_the_papers():
    assert tags.K == 5 and tags.BATCH_SIZE == 50 and tags.ENCODE_BATCH == 32
    import inspect

    for function in (tags.match_tags, tags.item_tags, tags.item_tag_table, tags.derive):
        assert inspect.signature(function).parameters["k"].default == tags.K


def test_vocabulary_is_sorted_and_checked():
    frame = pd.DataFrame({"tags": [["b", "a"], ["a", "c"], []]})
    assert tags.vocabulary(frame) == ["a", "b", "c"]
    for bad, match in (([["a", ""]], "empty"), ([["a", 3]], "not text"), ([[]], "no tags"), (["ab"], "lists")):
        with pytest.raises(InputError, match=match):
            tags.vocabulary(pd.DataFrame({"tags": bad}))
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


def test_derive_never_writes_into_a_protected_folder_inside_out(linked_bench, tmp_path):
    """A dataset folder of `out` that is the link output, or a link into the download, is refused before the
    embedder runs, although `out` itself is outside both."""
    out = tmp_path / "out"
    shutil.copytree(linked_bench.linked, out / "goodreads_x")
    (out / "amazon_x").symlink_to(linked_bench.root, target_is_directory=True)
    bench = data.Benchmark(linked_bench.root, linked=out / "goodreads_x")
    for dataset, what in (("goodreads_x", "the link output"), ("amazon_x", "the benchmark download")):
        model = embedder()
        with pytest.raises(InputError, match=f"item_tags-[a-z]+.parquet is inside {what}"):
            tags.derive(bench, dataset, out, model, batch_size=9)
        assert model.model.calls == [] and not list(out.glob(f"{dataset}/item_tags-*"))


def test_derive_resumes_from_its_chunks(linked_bench, tmp_path, monkeypatch):
    monkeypatch.setattr(tags, "CHUNK", 20)  # chunks of two blocks of 10 items
    out = tmp_path / "tags"
    with pytest.raises(RuntimeError, match="fail_after"):
        tags.derive(linked_bench, "amazon_x", out, embedder(fail_after=5), batch_size=10)
    work = out / "amazon_x" / ".work"
    assert len(list(work.glob("emb-*-*.npy"))) == 2  # chunks 0 and 1 (four blocks) were saved
    (work / "emb-0123456789abcdef-0.npy").write_bytes(b"stale")  # another key: removed
    resumed = embedder()
    tags.derive(linked_bench, "amazon_x", out, resumed, batch_size=10, splits=["train"])
    item_calls = [call for call in resumed.model.calls if call[1] is not None]
    assert len(item_calls) == 4  # the 40 items after the saved chunks
    assert not (work / "emb-0123456789abcdef-0.npy").exists() and work.is_dir()  # kept for the test split
    whole = tags.item_tag_table(linked_bench, "amazon_x", embedder(), batch_size=10, splits=["train"])["train"]
    assert tags.TagSet(out).item_tags("amazon_x", "train").tolist() == whole.tags.tolist()
    other = embedder()
    tags.derive(linked_bench, "amazon_x", out, other, batch_size=10, splits=["test"])
    assert [call for call in other.model.calls if call[1] is not None] == [] and not work.exists()


def test_derive_removes_only_its_checkpoints(linked_bench, tmp_path, monkeypatch):
    """Only files named as the chunks of `embed_items` and their temporaries are removed, by the derive that completes
    both vocabularies; a derive with nothing to do removes nothing, and a link as .work is refused."""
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


@pytest.mark.parametrize("number", [errno.EIO, errno.EACCES])
def test_a_tag_table_that_cannot_be_read_is_kept(linked_bench, tmp_path, monkeypatch, number):
    """A failed read of a tag table is no evidence that it must be derived again: its OSError passes (exit 74, or 2
    in a destination), with nothing embedded and both files kept."""
    out = tmp_path / "tags"
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    path = tags.tags_path(out, "amazon_x", "test")
    kept = {file: (file.stat().st_ino, file.read_bytes()) for file in (path, path.with_suffix(".json"))}
    read = datasets.read_parquet

    def failing(target, *args, **kwargs):
        if Path(target) == path:
            raise OSError(number, os.strerror(number), str(target))
        return read(target, *args, **kwargs)

    monkeypatch.setattr(datasets, "read_parquet", failing)
    again = embedder()
    for call in (lambda: tags.derive(linked_bench, "amazon_x", out, again, batch_size=9),
                 lambda: tags.pending(linked_bench, "amazon_x", out, described(), batch_size=9),
                 lambda: tags.TagSet(out).item_tags("amazon_x", "test")):
        with pytest.raises(OSError) as raised:
            call()
        assert raised.value.errno == number and not isinstance(raised.value, InputError)
    assert again.model.calls == []
    assert {file: (file.stat().st_ino, file.read_bytes()) for file in kept} == kept


@pytest.mark.parametrize("number", [errno.EIO, errno.EACCES])
def test_a_chunk_that_cannot_be_read_is_kept(linked_bench, tmp_path, monkeypatch, number):
    """A saved chunk of embeddings that cannot be read now passes its OSError: it is not embedded again or
    replaced."""
    monkeypatch.setattr(tags, "CHUNK", 20)
    out = tmp_path / "tags"
    with pytest.raises(RuntimeError, match="fail_after"):
        tags.derive(linked_bench, "amazon_x", out, embedder(fail_after=5), batch_size=10)
    chunks = sorted((out / "amazon_x" / ".work").glob("emb-*-*.npy"))
    kept = {file: (file.stat().st_ino, file.read_bytes()) for file in chunks}
    load = np.load

    def failing(target, *args, **kwargs):
        if Path(target) in kept:
            raise OSError(number, os.strerror(number), str(target))
        return load(target, *args, **kwargs)

    monkeypatch.setattr(np, "load", failing)
    again = embedder()
    with pytest.raises(OSError) as raised:
        tags.derive(linked_bench, "amazon_x", out, again, batch_size=10)
    assert raised.value.errno == number and again.model.calls == [] and len(kept) == 2
    assert {file: (file.stat().st_ino, file.read_bytes()) for file in kept} == kept


@pytest.mark.parametrize("folder", ["k=5", "model=small"])
def test_tag_set_reads_the_columns_it_wrote(linked_bench, tmp_path, folder):
    """A folder named key=value adds no column (pyarrow before 27 reads it as a Hive partition), and a column added
    to the file is left out: the table and its digest are of the item tags columns."""
    out = tmp_path / folder
    tags.derive(linked_bench, "amazon_x", out, embedder(), batch_size=9)
    found = tags.TagSet(out)
    expected, digest = found.item_tags("amazon_x", "test"), found.digest("amazon_x", "test")
    assert list(found.table("amazon_x").columns) == list(tags.COLUMNS)
    path = tags.tags_path(out, "amazon_x", "test")
    table = pq.read_table(path, partitioning=None)
    pq.write_table(table.append_column("created", pa.array([pd.Timestamp("2026-01-01")] * table.num_rows)), path)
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
    """The other split of a folder, derived earlier, must have the same settings (k, embedder, ...): a model is
    selected on train and tested on test. A folder whose splits differ anyway is refused where the tags are used."""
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
    with pytest.raises(InputError, match="tag other items than the items table"):
        linked_bench.item_tags("amazon_x", "test", own=tags.TagSet(tmp_path / "tags"))
    with pytest.raises(InputError, match="not a folder"):
        tags.TagSet(tmp_path / "nowhere")


def test_tag_set_reads_string_view_columns(linked_bench, tmp_path):
    """Item tags written with text columns as string_view (as pandas 3 or Polars may write them) read as the same
    tags, with the same digest."""
    tags.derive(linked_bench, "amazon_x", tmp_path / "tags", embedder(), splits=["test"])
    path = tags.tags_path(tmp_path / "tags", "amazon_x", "test")
    plain = tags.TagSet(tmp_path / "tags")
    expected, digest = plain.item_tags("amazon_x", "test"), plain.digest("amazon_x", "test")
    table = pq.read_table(path)
    try:
        view = table.cast(pa.schema([field.with_type(pa.list_(pa.string_view()) if field.name == "tags"
                                                     else pa.string_view() if datasets.is_string_type(field.type)
                                                     else field.type) for field in table.schema]))
        pq.write_table(view, path)
    except (AttributeError, pa.ArrowNotImplementedError) as error:
        pytest.skip(f"pyarrow {pa.__version__} cannot write string_view to Parquet ({error})")
    found = tags.TagSet(tmp_path / "tags")
    assert found.item_tags("amazon_x", "test").equals(expected) and found.digest("amazon_x", "test") == digest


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
    """The calls the [tags] extra makes into sentence-transformers (load with revision and device, encode with a
    prompt), on a small model on the CPU: CI runs this at the extra's lower bound."""
    pytest.importorskip("sentence_transformers")
    name = os.environ["TEXTPREFBENCH_EMBEDDER"]
    embedder = tags.open_embedder(name, revision="main", device="cpu")  # load_embedder, and the snapshot commit
    model = embedder.model
    assert embedder.device == "cpu" and embedder.dtype.endswith("float32") and len(embedder.commit or "") == 40
    vectors = tags.embed(model, ["a dark tale", "a big war"], prompt=prompts.TAG_QUERY["goodreads"], batch_size=1)
    assert vectors.dtype == np.float32 and vectors.shape[0] == 2
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
    assert not np.allclose(vectors, tags.embed(model, ["a dark tale", "a big war"]))  # the prompt is used
    found = tags.item_tags(model, pd.Series(["A grim tale", "A big war"], index=["b1", "b2"]),
                           ["cosy", "dark", "war"], source="goodreads", k=2)
    assert found.index.tolist() == ["b1", "b2"] and all(len(row) == 2 for row in found)
