"""Item tags by embedding similarity to a profile-tag vocabulary ([tags] extra: sentence-transformers).

The paper's item tagging: item texts (queries, with an instruction prompt) and the split's profile tags
(documents, no prompt) are embedded with Qwen3-Embedding-8B; each item gets the k tags most similar by cosine.

`derive` makes the categorical representation from own profiles (or the published ones): per split, the vocabulary
of the split's profile tags and the K tags of each catalogue item, written as `<out>/<ds>/item_tags-<split>.parquet`
(the benchmark's item_tags columns) with its provenance `item_tags-<split>.json`. `TagSet` reads such a folder.
Reading needs pyarrow only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from textprefbench import datasets, fileio, identity
from textprefbench._version import __version__
from textprefbench.errors import InputError, check_int, require
from textprefbench.text import prompts

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark
    from textprefbench.llm.profiles import ProfileSet

EMBEDDER = "Qwen/Qwen3-Embedding-8B"
EMBEDDER_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"  # the revision the release's item tags used
K = 5  # tags per item, as the paper (its tag scripts' default) and the benchmark's item_tags
BATCH_SIZE = 50  # items per embedding block and tags per batch, as the paper (10 for its mystery-thriller-crime run)
ENCODE_BATCH = 32  # texts per forward pass inside a block: sentence-transformers' default, as the paper's item passes
CHUNK = 8192  # items per checkpoint file of a derive (rounded down to whole blocks)
FORMAT = 1  # of item_tags-<split>.json
_BLOCK = 1024  # item rows per similarity block (1024 x 10,000 tags: 80 MB)
_PROVENANCE_ONLY = ("version", "versions", "device", "dtype", "seconds")  # not part of a derive's identity
# The identity keys both vocabularies of one tag set share: a model is selected on train and tested on test, so the
# items must be described the same way in both.
SHARED_SETTINGS = ("format", "k", "n_items", "embedder", "embedder_revision", "embedder_commit", "batch_size",
                   "encode_batch", "query_prompt", "item_text")
_WORK = ".work"
# The exact names of embed_items' chunk files and of their temporaries (fileio.write_atomic): only these are removed.
_CHECKPOINT = re.compile(r"emb-[0-9a-f]{16}-\d+\.npy|\.emb-[0-9a-f]{16}-\d+\.npy\.[0-9a-f]{32}\.tmp")
COLUMNS = ("item_id", "vocabulary", "tags")  # of an item tags table and of its digest
_VERSIONS = ("torch", "transformers", "sentence-transformers", "numpy")  # recorded in a derive's provenance


@dataclass(frozen=True)
class Embedder:
    """A sentence-transformers model (or anything with its `encode`) and what names it in provenance: `name` (a
    Hugging Face id or a folder), the requested `revision` and the snapshot `commit` (None for a local folder)."""

    model: Any
    name: str
    revision: str | None = None
    commit: str | None = None

    @property
    def device(self) -> str:
        return str(getattr(self.model, "device", "unknown"))

    @property
    def dtype(self) -> str:
        dtype = getattr(self.model, "dtype", None)
        if dtype is None and hasattr(self.model, "parameters"):
            dtype = next(iter(self.model.parameters()), None)
            dtype = getattr(dtype, "dtype", None)
        return str(dtype)


def load_embedder(name: str = EMBEDDER, *, revision: str | None = None, device: str | None = None):
    """A SentenceTransformer (`device` None: the library's choice, a GPU when there is one).

    Turns off torch's cuDNN attention backend first: with cuDNN 9 on B200 GPUs it fails on long embedding batches
    of Qwen3-Embedding-8B ("No valid execution plans built"); the flash and memory-efficient kernels give the same
    results.
    """
    sentence_transformers = require("sentence_transformers", "tags")
    torch = require("torch", "tags")
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
    except AttributeError:  # torch builds without the switch
        pass
    return sentence_transformers.SentenceTransformer(name, revision=revision, device=device)


def default_revision(name: str) -> str | None:
    """The revision of the release's item tags for EMBEDDER; None (the latest) for any other model."""
    return EMBEDDER_REVISION if name == EMBEDDER else None


class _Default:
    def __repr__(self) -> str:
        return "DEFAULT"


DEFAULT = _Default()  # revision default: see describe_embedder


def describe_embedder(name: str = EMBEDDER, *, revision: str | None | _Default = DEFAULT) -> Embedder:
    """The Embedder `open_embedder` would give, without loading the model (`model` None; `commit` from the Hugging
    Face cache, None for a local folder or an uncached model). `revision`: DEFAULT picks `default_revision` (none
    for a local folder), None means the latest. A local folder takes no revision, and EMBEDDER's pinned revision is
    refused for another model."""
    folder = Path(name).is_dir()
    if isinstance(revision, _Default):
        revision = None if folder else default_revision(name)
    if revision == EMBEDDER_REVISION and name != EMBEDDER and not folder:
        raise InputError(f"revision {EMBEDDER_REVISION[:7]} is the one of {EMBEDDER}, not of {name}: give the revision "
                         f"of {name} (--embedder-revision; revision= in Python), or none for the latest")
    if folder:
        if revision is not None:
            raise InputError(f"--embedder {name} is a folder, which has no revision: leave out --embedder-revision "
                             "(revision= in Python)")
        return Embedder(None, str(Path(name).resolve()), None, None)
    return Embedder(None, name, revision, _snapshot_commit(name, revision))


def open_embedder(name: str = EMBEDDER, *, revision: str | None | _Default = DEFAULT,
                  device: str | None = None) -> Embedder:
    """`load_embedder` with the snapshot commit it loaded (from the Hugging Face cache; None for a local folder).
    `revision` as in `describe_embedder`."""
    found = describe_embedder(name, revision=revision)
    model = load_embedder(name, revision=found.revision, device=device)
    commit = None if Path(name).is_dir() else _snapshot_commit(name, found.revision)  # the load may have fetched it
    return Embedder(model, found.name, found.revision, commit)


def _snapshot_commit(name: str, revision: str | None) -> str | None:
    """The commit of the cached snapshot of `name` at `revision` (the folder name under snapshots/)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    found = try_to_load_from_cache(name, "config.json", revision=revision)
    if isinstance(found, str) and Path(found).parent.parent.name == "snapshots":
        return Path(found).parent.name
    return None


def embed(model, texts: Sequence[str], *, prompt: str | None = None, batch_size: int = 32) -> np.ndarray:
    """Unit-norm embeddings, one float32 row per text; `prompt` is prepended to every text (item queries only)."""
    texts = list(texts)
    if not texts or not all(isinstance(text, str) and text for text in texts):
        raise InputError("embed needs a non-empty list of non-empty strings")
    vectors = model.encode(texts, prompt=prompt, batch_size=batch_size, show_progress_bar=False,
                           normalize_embeddings=True, convert_to_numpy=True)
    return np.asarray(vectors, dtype=np.float32)


def match_tags(item_embeddings: np.ndarray, vocabulary: Sequence[str], tag_embeddings: np.ndarray,
               k: int = K) -> list[list[str]]:
    """Per item row, the `k` tags of the sorted unique `vocabulary` most similar by cosine, most similar first, ties
    in vocabulary order (all tags when the vocabulary has fewer than k)."""
    vocabulary, k = _check_vocabulary(vocabulary, k)
    items, tags = _checked_rows(item_embeddings, "item_embeddings"), _checked_rows(tag_embeddings, "tag_embeddings")
    if len(tags) != len(vocabulary) or items.shape[1] != tags.shape[1]:
        raise InputError(f"tag_embeddings must have one row per tag ({len(vocabulary)}) and as many columns as "
                         f"item_embeddings ({items.shape[1]})")
    k = min(k, len(vocabulary))
    tags = _unit(tags)
    names = np.asarray(vocabulary, dtype=object)
    out: list[list[str]] = []
    for start in range(0, len(items), _BLOCK):  # float64 one block at a time: the item matrix can be GBs
        similarity = _unit(items[start:start + _BLOCK]) @ tags.T
        # the k-th largest similarity of each row; every tag at least as similar is a candidate (ties included)
        threshold = -np.partition(-similarity, k - 1, axis=1)[:, k - 1]
        for row, limit in zip(similarity, threshold):
            candidates = np.flatnonzero(row >= limit)
            best = candidates[np.argsort(-row[candidates], kind="stable")[:k]]
            out.append(names[best].tolist())
    return out


def item_tags(model, item_texts: pd.Series, vocabulary: Sequence[str], *, source: str, k: int = K) -> pd.Series:
    """item_id -> the k best tags (`match_tags`) for the texts of `item_texts` (item_id -> text), in its order.
    `source` (or a dataset name) picks the query prompt (`text.prompts.TAG_QUERY`)."""
    if not isinstance(item_texts, pd.Series) or not item_texts.index.is_unique:
        raise InputError("item_texts must be a Series item_id -> text with unique item ids")
    prompt = prompts.TAG_QUERY[source if source in datasets.SOURCES else datasets.source_of(source)]
    vocabulary, k = _check_vocabulary(vocabulary, k)  # before the (long) embedding passes
    tag_embeddings = embed(model, vocabulary)
    item_embeddings = embed(model, item_texts.tolist(), prompt=prompt)
    matched = match_tags(item_embeddings, vocabulary, tag_embeddings, k=k)
    return pd.Series(matched, index=pd.Index(item_texts.index, name="item_id"), name="tags", dtype=object)


# --- the categorical representation of own profiles -----------------------------------------------------------


def vocabulary(profiles: pd.DataFrame, *, where: str | None = None) -> list[str]:
    """The sorted distinct tags of a profiles table (its `tags` lists): a split's tag vocabulary. InputError for an
    empty or non-text tag, or no tags at all; `where` (such as "amazon_movies_tv (train)") names the table in it."""
    of = f" of {where}" if where else ""
    if not isinstance(profiles, pd.DataFrame) or "tags" not in profiles.columns:
        raise InputError(f"vocabulary needs a profiles table with a tags column{of}")
    found: set[str] = set()
    for tags in profiles.tags.tolist():
        if isinstance(tags, str) or not isinstance(tags, (list, tuple, np.ndarray)):
            raise InputError(f"profile tags{of} must be lists of text, not {type(tags).__name__}")
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip():
                raise InputError(f"a profile tag{of} is empty or not text ({tag!r}): export the profiles again")
            found.add(tag)
    if not found:
        raise InputError(f"the profiles{of} have no tags: write profiles with tag lists first")
    return sorted(found)


def tag_texts(bench: Benchmark, dataset: str, items: Sequence[str] | None = None) -> pd.Series:
    """item_id -> the text the paper embedded to tag the item (`render.tag_text`), for every item of the items
    table (or of `items`), in its order: from `item_text` and, for Amazon, `item_metadata.text_concise` (a link
    output or a dataset directory that holds them)."""
    from textprefbench.text import render

    source = datasets.source_of(dataset)
    items = bench.items(dataset).item_id.tolist() if items is None else list(items)
    text = bench.item_text(dataset)
    concise = (bench.item_metadata(dataset, ["text_concise"]).set_index("item_id").text_concise
               if source == "amazon" else None)
    for name, values in (("item_text", text), ("item_metadata", concise)):
        if values is not None and (missing := [item for item in items if item not in values.index][:1]):
            raise InputError(f"{dataset}: item {missing[0]} has no {name}: rebuild the link output with "
                             f"{datasets.link_command('items', dataset, bench.linked)}")
    texts = [render.tag_text(source, text[item], None if concise is None else concise[item]) for item in items]
    if empty := sum(not value.strip() for value in texts):
        raise InputError(f"{dataset}: {empty} items have an empty tag text")
    return pd.Series(texts, index=pd.Index(items, name="item_id", dtype=object), name="tag_text", dtype=object)


def embed_items(embedder: Embedder, texts: Sequence[str], *, prompt: str, batch_size: int = BATCH_SIZE,
                work: Path | None = None) -> np.ndarray:
    """Item embeddings (float32 rows, unit norm), in consecutive blocks of `batch_size` texts, one `encode` call
    per block with ENCODE_BATCH texts per pass, as in the paper (which embedded its items in database order, so its
    blocks and vectors differ from these).

    With `work`, blocks are saved in chunk files of whole blocks (`emb-<key>-<n>.npy`), so a job stopped half-way
    resumes from the last chunk. A chunk's key covers the embedder, its commit, device and dtype, the prompt, the
    block sizes and the chunk's texts; chunk files of other keys are removed, and no other file (`_CHECKPOINT`)."""
    texts = list(texts)
    batch_size = check_int(batch_size, "batch_size", minimum=1)
    per_chunk = max(1, CHUNK // batch_size) * batch_size
    starts = range(0, len(texts), per_chunk)
    base = {"format": FORMAT, "embedder": embedder.name, "commit": embedder.commit, "revision": embedder.revision,
            "device": embedder.device, "dtype": embedder.dtype, "prompt": _sha256(prompt), "batch_size": batch_size,
            "encode_batch": ENCODE_BATCH}
    files = [None if work is None else Path(work) / f"emb-{_key(base, texts[start:start + per_chunk])}-{n}.npy"
             for n, start in enumerate(starts)]
    if work is not None:
        _check_work(Path(work))
        Path(work).mkdir(parents=True, exist_ok=True)
        for stale in _checkpoints(Path(work)) - set(files):
            stale.unlink(missing_ok=True)
    out = []
    for start, path in zip(starts, files):
        chunk = texts[start:start + per_chunk]
        if path is not None and (saved := _load_chunk(path, len(chunk))) is not None:
            out.append(saved)
            continue
        vectors = np.concatenate([embed(embedder.model, chunk[at:at + batch_size], prompt=prompt,
                                        batch_size=ENCODE_BATCH) for at in range(0, len(chunk), batch_size)])
        if path is not None:
            _save_chunk(path, vectors)
        out.append(vectors)
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def item_tag_table(bench: Benchmark, dataset: str, embedder: Embedder, *, profiles: ProfileSet | None = None,
                   splits: Sequence[str] = datasets.SPLITS, k: int = K, batch_size: int = BATCH_SIZE,
                   work: Path | None = None, allow_missing: bool = False,
                   items: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    """split -> item_id, vocabulary, tags: every item of the items table (or of `items`), sorted by item_id, with its
    k tags of the split's vocabulary (`vocabulary` of the split's profiles: own `profiles`, else the published ones),
    most similar first. Items are embedded once (`embed_items`), each vocabulary in one call of `batch_size` texts
    per batch. Own profiles must cover every user of a split (`check_users`) unless `allow_missing`."""
    texts = tag_texts(bench, dataset, items).sort_index()
    words = {split: split_vocabulary(bench, dataset, split, profiles, allow_missing)[0] for split in _splits(splits)}
    k = check_int(k, "k", minimum=1)  # before the (long) embedding pass
    prompt = prompts.TAG_QUERY[datasets.source_of(dataset)]
    items = embed_items(embedder, texts.tolist(), prompt=prompt, batch_size=batch_size, work=work)
    out = {}
    for split, vocab in words.items():
        matched = match_tags(items, vocab, embed(embedder.model, vocab, batch_size=batch_size), k=k)
        out[split] = _tag_frame(split, texts.index, matched)
    return out


def derive(bench: Benchmark, dataset: str, out: Path, embedder: Embedder, *, profiles: ProfileSet | None = None,
           splits: Sequence[str] = datasets.SPLITS, k: int = K, batch_size: int = BATCH_SIZE,
           allow_missing: bool = False, steal: bool = False) -> list[Path]:
    """Write the item tags of `splits` under `out`: `<out>/<ds>/item_tags-<split>.parquet` (item_id, vocabulary,
    tags) and `item_tags-<split>.json` (provenance, with the Parquet's `table` digest); returns the Parquet paths.

    A split whose files exist with the same identity (inputs, embedder, k, batch size) is kept; with another identity
    it is an InputError ("use another --out"), as is a split of the folder not written now whose settings
    (SHARED_SETTINGS) differ. Item embeddings are checkpointed in `<out>/<ds>/.work` (a folder, not a link); these
    files (and the folder, if nothing else is in it) are removed by the derive that completes both vocabularies, so
    a stopped job, or the other split's derive later, reuses them. One writer per dataset folder (a lock; `steal`
    takes over the lock of a job that is gone). Tags matched to own profiles may quote private text: `out` must be
    outside the benchmark and a clone of the repository or ignored by git (`link.tables.check_locations`, with no
    link out of it), its new folders are created 0700 and its tag tables 0600."""
    from textprefbench.llm.store import ShardLock

    folder = _check_destination(bench, dataset, out, splits)
    texts, wanted = _wanted(bench, dataset, embedder, profiles, splits, k, batch_size, allow_missing)
    fileio.make_private_dirs(folder)  # after the inputs are checked: a refused derive leaves no folder
    with ShardLock(folder, steal=steal):
        _check_other_splits(folder, dataset, wanted)
        if todo := [split for split in wanted if not _kept(folder, dataset, split, wanted[split])]:
            started = time.monotonic()
            _say(f"{dataset}: embedding {len(texts):,} item texts, matching the tags of {', '.join(todo)}")
            tables = item_tag_table(bench, dataset, embedder, profiles=profiles, splits=todo, k=k,
                                    batch_size=batch_size, work=folder / _WORK, allow_missing=allow_missing)
            for split, frame in tables.items():
                path = tags_path(out, dataset, split)
                arrow = datasets.to_arrow(frame, "item_tags", where=str(path))
                path.with_suffix(".json").unlink(missing_ok=True)  # never left describing another table
                fileio.write_table_private(arrow, path, within=out)
                fileio.write_json_atomic(path.with_suffix(".json"), {
                    **wanted[split], "table": identity.table_digest(arrow), "version": __version__,
                    "versions": fileio.package_versions(_VERSIONS), "device": embedder.device,
                    "dtype": embedder.dtype, "seconds": round(time.monotonic() - started, 1)})
            if all(tags_path(out, dataset, split).is_file() for split in datasets.SPLITS):
                _remove_checkpoints(folder / _WORK)
    return [tags_path(out, dataset, split) for split in wanted]


def pending(bench: Benchmark, dataset: str, out: Path, embedder: Embedder, *, profiles: ProfileSet | None = None,
            splits: Sequence[str] = datasets.SPLITS, k: int = K, batch_size: int = BATCH_SIZE,
            allow_missing: bool = False) -> list[str]:
    """The splits `derive` would still write under `out`, after checking its inputs, the identity of files already
    there and where it writes them (with its lock and checkpoint folder): the checks of `derive` before the embedder
    loads (`embedder` may be `describe_embedder`'s, without a model). Its commit is checked only when known: `derive`
    checks it again with the loaded model. With none left, it says on stderr that the tags are already there."""
    folder = _check_destination(bench, dataset, out, ())
    _, wanted = _wanted(bench, dataset, embedder, profiles, splits, k, batch_size, allow_missing)
    unknown = ("embedder_commit",) if embedder.commit is None else ()
    _check_other_splits(folder, dataset, wanted, unknown=unknown)
    todo = [split for split in wanted if not _kept(folder, dataset, split, wanted[split], unknown=unknown,
                                                   quiet=True)]
    if todo:
        _check_destination(bench, dataset, out, todo)
    for split in () if todo else wanted:  # `derive` is not called: say why
        _say_kept(dataset, split, tags_path(out, dataset, split))
    return todo


def _check_destination(bench: Benchmark, dataset: str, out: Path, splits: Sequence[str]) -> Path:
    """`link.tables.check_locations` of `out` and of the files `derive` writes for `splits` (with any: also its lock,
    which must be readable and no link to nothing, `fileio.read_holder`, and its checkpoint folder, `_check_work`),
    and `check_private` of the dataset folder in `out`; returns that folder."""
    from textprefbench.link.tables import check_locations
    from textprefbench.llm.store import LOCK

    folder = Path(out) / dataset
    tables = [tags_path(out, dataset, split) for split in splits]
    check_locations(bench, out, files=[*tables, *(path.with_suffix(".json") for path in tables),
                                       *([folder / LOCK] if tables else [])])
    fileio.check_private(folder, within=out)
    if tables:
        fileio.read_holder(folder / LOCK, "use another --out")
        _check_work(folder / _WORK)
    return folder


def _check_work(work: Path) -> None:
    """InputError unless the checkpoint folder `work` of `embed_items` is missing or a folder this user can write,
    and not a link: the checkpoints of a derive go in a folder of its own."""
    if work.is_symlink():
        raise InputError(f"{work} is a link: the checkpoints of a derive go in a folder of its own; remove the link")
    if fileio.exists(work) and not (fileio.is_dir(work) and os.access(work, os.W_OK | os.X_OK)):
        raise InputError(f"{work} is not a folder this user can write: the checkpoints of a derive go there; make it "
                         "writable or remove it")


def _wanted(bench: Benchmark, dataset: str, embedder: Embedder, profiles: ProfileSet | None,
            splits: Sequence[str], k: int, batch_size: int, allow_missing: bool) -> tuple[pd.Series, dict]:
    """(the tag texts sorted by item_id, split -> the identity of its derive), with the inputs checked."""
    batch_size = check_int(batch_size, "batch_size", minimum=1)
    k = check_int(k, "k", minimum=1)
    texts = tag_texts(bench, dataset).sort_index()
    wanted = {}
    for split in _splits(splits):
        words, inputs = split_vocabulary(bench, dataset, split, profiles, allow_missing)
        wanted[split] = _identity(bench, dataset, split, embedder, texts, words, inputs, k, batch_size)
    return texts, wanted


def _tag_frame(split: str, item_ids: Sequence[str], tag_lists: Sequence) -> pd.DataFrame:
    """The item_tags table layout: item_id, vocabulary (= `split`), tags, all of object dtype."""
    return pd.DataFrame({"item_id": np.asarray(item_ids, dtype=object),
                         "vocabulary": pd.Series([split] * len(tag_lists), dtype=object),
                         "tags": pd.Series(list(tag_lists), dtype=object)})


def tags_path(root: Path, dataset: str, split: str) -> Path:
    """Where a tag set keeps the item tags of one vocabulary: <root>/<dataset>/item_tags-<split>.parquet."""
    return Path(root) / dataset / f"item_tags-{split}.parquet"


class TagSet:
    """Item tags to use instead of the published ones: a `textprefbench tags --out` folder, holding per dataset
    `item_tags-<split>.parquet` (item_id unique, vocabulary = the split, tags: lists of text) and its provenance
    `item_tags-<split>.json`, which every reader checks against the table; other columns are left out, of the table
    and of its digest. Files are read once while they stay the same (`fileio.content_key`)."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise InputError(f"--tags {self.root} is not a folder: pass the --out of `textprefbench tags`")
        self._read: dict[tuple[str, str], tuple[tuple | None, pa.Table, str]] = {}  # content key, table, digest

    def __repr__(self) -> str:
        return f"TagSet({str(self.root)!r})"

    def item_tags(self, dataset: str, vocabulary: str) -> pd.Series:
        """item_id -> list of tags of one vocabulary, in file order (sorted by item_id)."""
        arrow = self._load(dataset, vocabulary)[0]
        return pd.Series(arrow.column("tags").to_pylist(), name="tags", dtype=object,
                         index=pd.Index(arrow.column("item_id").to_pylist(), name="item_id", dtype=object))

    def table(self, dataset: str) -> pd.DataFrame:
        """item_id, vocabulary, tags of both vocabularies, sorted by (item_id, vocabulary): the benchmark's item_tags
        table."""
        frames = [_tag_frame(split, tags.index, tags.tolist())
                  for split in datasets.SPLITS for tags in [self.item_tags(dataset, split)]]
        return pd.concat(frames, ignore_index=True).sort_values(["item_id", "vocabulary"], ignore_index=True)

    def digest(self, dataset: str, vocabulary: str) -> str:
        """The table digest of one vocabulary's file: what a result records as its item tags."""
        return self._load(dataset, vocabulary)[1]

    def provenance(self, dataset: str, vocabulary: str) -> dict:
        """item_tags-<split>.json: the inputs, the embedder and the settings of the derive."""
        return self._load(dataset, vocabulary)[2]

    def mixed_settings(self, dataset: str) -> list[str]:
        """The SHARED_SETTINGS that differ between the two vocabularies of `dataset` (empty if one is missing)."""
        if not all(tags_path(self.root, dataset, split).is_file() for split in datasets.SPLITS):
            return []
        return identity.differing(*(self.provenance(dataset, split) for split in datasets.SPLITS), SHARED_SETTINGS)

    def _load(self, dataset: str, vocabulary: str) -> tuple[pa.Table, str, dict]:
        """(the table, its digest, its provenance) of one vocabulary, for every reader: InputError unless the
        provenance describes the table (its `table` digest)."""
        datasets.check_split(vocabulary, "vocabulary")
        path = tags_path(self.root, dataset, vocabulary)
        try:
            stat = path.stat()
        except FileNotFoundError:
            raise InputError(f"{self.root} has no {path.relative_to(self.root)}: derive it with `textprefbench tags "
                             f"--linked DIR --profiles DIR --dataset {dataset} --split {vocabulary} --out {self.root}`"
                             ", with the --profiles of the other item tags in this folder (none for the published "
                             "profiles)") from None
        version = fileio.content_key(path, stat)
        if version is None or (found := self._read.get((dataset, vocabulary))) is None or found[0] != version:
            arrow = _read_tags(path, vocabulary)
            found = self._read[dataset, vocabulary] = version, arrow, identity.table_digest(arrow)
        meta = path.with_suffix(".json")
        provenance = fileio.read_json(meta)
        if not isinstance(provenance, dict) or provenance.get("dataset") != dataset or (
                provenance.get("split") != vocabulary):
            raise InputError(f"{meta} is missing or is not the provenance of these tags: derive them again with "
                             "`textprefbench tags`")
        if provenance.get("table") != found[2]:
            raise InputError(f"{meta} describes another table than {path.name}: derive them again with "
                             "`textprefbench tags`")
        return found[1], found[2], provenance


def _read_tags(path: Path, vocabulary: str) -> pa.Table:
    """The COLUMNS of the item tags file `path`, checked (other columns are left out, of the table and of its
    digest); InputError for a file that is not such a table. A failed system call (an OSError with an errno: the file
    cannot be read, not a bad table) passes unchanged."""
    try:
        arrow = datasets.read_parquet(path).replace_schema_metadata(None)
    except (OSError, ValueError) as error:
        if fileio.failed_call(error):
            raise
        raise InputError(f"{path} is not a Parquet table ({error}): derive it again") from None
    arrow = datasets.without_string_view(arrow)
    _check_tag_table(arrow, path, vocabulary)
    return arrow.select(list(COLUMNS))


def _check_tag_table(arrow: pa.Table, path: Path, vocabulary: str) -> None:
    import pyarrow.compute as pc

    if missing := [name for name in COLUMNS if name not in arrow.column_names]:
        raise InputError(f"{path} lacks the column {', '.join(missing)}: an item tags table has {', '.join(COLUMNS)}")
    if not arrow.num_rows:
        raise InputError(f"{path} has no rows")
    for name in ("item_id", "vocabulary"):
        kind = arrow.schema.field(name).type
        if not datasets.is_string_type(kind):
            raise InputError(f"{path}: {name} must be text, not {kind}")
    kind = arrow.schema.field("tags").type
    if not (datasets.is_list_type(kind) and datasets.is_string_type(kind.value_type)):
        raise InputError(f"{path}: tags must be lists of text, not {kind}")
    items = arrow.column("item_id")
    if items.null_count or pc.count_distinct(items).as_py() != arrow.num_rows:
        raise InputError(f"{path}: every row needs its own item_id")
    if pc.unique(arrow.column("vocabulary")).to_pylist() != [vocabulary]:
        raise InputError(f"{path}: every row must be of vocabulary {vocabulary}")
    if arrow.column("tags").null_count or pc.list_flatten(arrow.column("tags")).null_count:
        raise InputError(f"{path}: tags must be lists of text, without missing values")


def _splits(splits: Sequence[str]) -> list[str]:
    if isinstance(splits, str):
        raise InputError(f"splits must be a list of split names, not the string {splits!r}: pass [{splits!r}]")
    chosen = list(dict.fromkeys(splits))
    if not chosen or any(split not in datasets.SPLITS for split in chosen):
        raise InputError(f"unknown splits {chosen or splits!r}: use {' and/or '.join(datasets.SPLITS)}")
    return chosen


def split_vocabulary(bench: Benchmark, dataset: str, split: str, profiles: ProfileSet | None = None,
                     allow_missing: bool = False) -> tuple[list[str], dict]:
    """(the split's vocabulary, what defines it: `profile_inputs`): of own `profiles` (`check_users` first) or the
    published ones."""
    inputs = profile_inputs(bench, dataset, split, profiles, allow_missing)
    table = bench.profiles(dataset, split, own=profiles)
    return vocabulary(table, where=f"{dataset} ({split})"), inputs


def profiles_digest(bench: Benchmark, dataset: str, split: str, profiles: ProfileSet | None = None) -> str:
    """What names a split's profiles in provenance: "own:" + the digest of own `profiles`, else the digest of the
    published table."""
    if profiles is None:
        return bench.input_digest(dataset, "profiles", split)
    return "own:" + profiles.digest(dataset, split)


def profile_inputs(bench: Benchmark, dataset: str, split: str, profiles: ProfileSet | None = None,
                   allow_missing: bool = False) -> dict:
    """{"profiles": `profiles_digest`, "writer_model", "missing_profiles": the number of users without an own
    profile} of a split's profiles: own `profiles` (`check_users` first) or the published ones."""
    if profiles is None:
        table = bench.profiles(dataset, split)
        return {"profiles": profiles_digest(bench, dataset, split),
                "writer_model": table.writer_model.iloc[0] if len(table) else None, "missing_profiles": 0}
    from textprefbench.llm.profiles import check_users

    missing = check_users(profiles, bench, dataset, split, allow_missing=allow_missing)
    return {"profiles": profiles_digest(bench, dataset, split, profiles),
            "writer_model": profiles.writer_model(dataset, split), "missing_profiles": len(missing)}


def _identity(bench: Benchmark, dataset: str, split: str, embedder: Embedder, texts: pd.Series, words: list[str],
              inputs: dict, k: int, batch_size: int) -> dict:
    """The provenance of a derive that defines it (what a rerun compares), as JSON values (as read back)."""
    source = datasets.source_of(dataset)
    found = {"format": FORMAT, "dataset": dataset, "split": split, "k": int(k), "n_items": len(texts),
             "embedder": embedder.name, "embedder_revision": embedder.revision, "embedder_commit": embedder.commit,
             "batch_size": int(batch_size), "encode_batch": ENCODE_BATCH,
             "query_prompt": "sha256:" + _sha256(prompts.TAG_QUERY[source]),
             "item_text": {"rule": ("text_full" if source == "goodreads"
                                    else "text_concise and the first 3 community reviews of text_full"),
                           "item_text": bench.input_digest(dataset, "item_text", "items"),
                           "item_metadata": (bench.input_digest(dataset, "item_metadata", "items")
                                             if source == "amazon" else None),
                           "texts_sha256": hashlib.sha256(identity.canonical_json(texts.tolist())).hexdigest()},
             **inputs, "vocabulary": {"size": len(words),
                                      "sha256": hashlib.sha256(identity.canonical_json(words)).hexdigest()}}
    return json.loads(json.dumps(found))


def _check_other_splits(folder: Path, dataset: str, wanted: dict, *, unknown: Sequence[str] = ()) -> None:
    """InputError if a split of the folder that is not in `wanted` was derived with other SHARED_SETTINGS (keys in
    `unknown` are not compared)."""
    current = next(iter(wanted.values()))
    keys = [key for key in SHARED_SETTINGS if key not in unknown]
    for split in datasets.SPLITS:
        if split in wanted:
            continue
        path = tags_path(folder.parent, dataset, split)
        saved = fileio.read_json(path.with_suffix(".json"))
        if isinstance(saved, dict) and (differ := identity.differing(saved, current, keys)):
            raise InputError(f"{path} holds the {split} item tags of other settings ({', '.join(differ)} differ), and "
                             "both vocabularies of a tag set need the same: use another --out")


def _kept(folder: Path, dataset: str, split: str, wanted: dict, *, unknown: Sequence[str] = (),
          quiet: bool = False) -> bool:
    """True if the split's files exist with the identity `wanted`; InputError if they exist with another (keys in
    `unknown` differing alone give False: not known yet). False if they are missing or incomplete: both files are
    written atomically, the Parquet first, so a Parquet without a readable .json is a derive stopped between the two
    writes, and it is made again; so is a Parquet that is not the `table` of its .json."""
    path = tags_path(folder.parent, dataset, split)
    meta = path.with_suffix(".json")
    saved = fileio.read_json(meta)
    if not path.is_file() or not isinstance(saved, dict):
        if (path.is_file() or meta.is_file()) and not quiet:
            _say(f"{dataset} ({split}): {path} or its .json is incomplete (a job stopped while writing): deriving "
                 "it again")
        return False
    found = {key: value for key, value in saved.items() if key not in (*_PROVENANCE_ONLY, "table")}
    if found == wanted:
        if saved.get("table") != _file_digest(path, split):
            if not quiet:
                _say(f"{dataset} ({split}): {path} is not the table its .json describes: deriving it again")
            return False
        if not quiet:
            _say_kept(dataset, split, path)
        return True
    differ = identity.differing(found, wanted)
    if set(differ) <= set(unknown):
        return False
    raise InputError(f"{path} holds item tags of other inputs or settings ({', '.join(differ)} differ): use another "
                     "--out")


def _say_kept(dataset: str, split: str, path: Path) -> None:
    _say(f"{dataset} ({split}): item tags already in {path}")


def _file_digest(path: Path, split: str) -> str | None:
    """The table digest of an item tags file, as `TagSet` reads it; None if it is not such a table (an OSError of
    reading it passes: a file that cannot be read now is no evidence that it must be derived again)."""
    try:
        return identity.table_digest(_read_tags(path, split))
    except InputError:
        return None


def _checkpoints(work: Path) -> set[Path]:
    """The chunk files of `embed_items` in `work`, and their temporaries."""
    return {path for path in work.iterdir() if _CHECKPOINT.fullmatch(path.name)}


def _remove_checkpoints(work: Path) -> None:
    """Remove the chunk files of `embed_items` (and their temporaries) from `work`, then `work` if it is empty."""
    for path in _checkpoints(work):
        path.unlink(missing_ok=True)
    try:
        work.rmdir()
    except OSError:  # missing, or holds other files
        pass


def _load_chunk(path: Path, rows: int) -> np.ndarray | None:
    """The saved chunk `path` of `rows` vectors; None if it is missing or bad (it is embedded again). A chunk that
    cannot be read now passes its OSError: embedding it again could take hours."""
    try:
        vectors = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        return None
    except (ValueError, OSError, EOFError) as error:
        if fileio.failed_call(error):
            raise
        return None
    if vectors.ndim != 2 or len(vectors) != rows or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        path.unlink(missing_ok=True)
        return None
    return vectors


def _save_chunk(path: Path, vectors: np.ndarray) -> None:
    def write(temporary: Path) -> None:
        with open(temporary, "wb") as file:  # a file, not a path: np.save would append .npy
            np.save(file, np.ascontiguousarray(vectors, dtype=np.float32), allow_pickle=False)

    fileio.write_atomic(path, write)


def _key(base: dict, texts: Sequence[str]) -> str:
    chunk = hashlib.sha256(identity.canonical_json(list(texts))).hexdigest()
    return hashlib.sha256(identity.canonical_json({**base, "texts": chunk})).hexdigest()[:16]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _check_vocabulary(vocabulary: Sequence[str], k: object) -> tuple[list[str], int]:
    """The vocabulary as a list and k as an int; InputError unless a non-empty sorted list of unique strings and a
    positive integer."""
    vocabulary = list(vocabulary)
    if not vocabulary or not all(isinstance(tag, str) for tag in vocabulary) or vocabulary != sorted(set(vocabulary)):
        raise InputError("vocabulary must be a non-empty list of unique tags (strings) in sorted order: pass "
                         "sorted(set(tags))")
    return vocabulary, check_int(k, "k", minimum=1)


def _checked_rows(array: np.ndarray, name: str) -> np.ndarray:
    """`array` as is (no float64 copy); InputError unless a finite 2-d float array without zero rows."""
    try:
        values = np.asarray(array)
        if values.dtype.kind not in "fiu":
            values = values.astype(np.float64)
    except (TypeError, ValueError):
        values = np.zeros(0)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise InputError(f"{name} must be a non-empty 2-d array of finite numbers")
    if not np.any(values, axis=1).all():
        raise InputError(f"{name} has a zero row: its cosine similarity is undefined")
    return values


def _unit(values: np.ndarray) -> np.ndarray:
    """Rows of a checked array scaled to unit norm, as float64."""
    values = np.asarray(values, dtype=np.float64)
    return values / np.linalg.norm(values, axis=1, keepdims=True)
