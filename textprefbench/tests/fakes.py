"""Synthetic benchmark directories, fake upstream files, link outputs, and stand-ins for vLLM, its tokenizer and
the embedder, for the package's tests (`textprefbench.testing` holds the API fakes the paper's tests share).

Nothing here holds real data: ids, texts and scores are drawn from seeded `RandomState` streams or derived from
hashes, so the same arguments give the same files on every platform.
"""
from __future__ import annotations

import contextlib
import errno
import functools
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
import signal
import subprocess
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd

from textprefbench import datasets as layout  # `datasets` is an argument name below
from textprefbench import fileio
from textprefbench._version import __version__
from textprefbench.data import PREDICTIONS
from textprefbench.models.item_als import MIN_SUPPORT

Chat = list[dict[str, str]]
WRITER_MODEL = "fake/writer"
FACTORS = 100  # columns of the ALS weights, as in the benchmark
FAKE_URL = "https://example.org/textprefbench-fake/"  # the url prefix of the fake upstream files
LINK_PINS = ("duckdb==1.4.2", "numpy==2.3.5", "pandas==2.3.3", "pyarrow==23.0.1")  # linking/requirements.txt
_SPEC = ".textprefbench/fake.json"  # the arguments of each fake dataset of a directory (read by make_raw_sources)
_LUNA_USERS = 100  # the GPT-6 rows score the first 100 sampled test users
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)  # fixed, so that .npz bytes do not depend on the clock
_SHARED_CATEGORY = "Fake_Shared"  # an Amazon category whose files every fake Amazon dataset uses
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def make_dataset_dir(root: Path, *, datasets: Sequence[str] = ("amazon_x", "goodreads_x"), n_users: int = 12,
                     n_items: int = 80, n_candidates: int = 10, n_pool_users: int = 30, seed: int = 0,
                     linked: bool = False, baselines: bool = True, linking: bool = True) -> Path:
    """Write a fake download to `root` and return `root`: per dataset its core tables of both splits, MANIFEST.json
    and a `user_order_<split>.npy` that is not the identity. Every user has positive and negative candidates.

    `baselines` adds the ALS weights and the four prediction files; `linking` the linking part (sources.json,
    requirements.txt, MANIFEST.json.in and the keys), which matches the upstream files of `make_raw_sources`;
    `linked` a link output at `linked_dir(root)` (outside the download) whose tables equal a rebuild from those
    files, but for placeholder profiler_inputs. Calls on the same `root` add datasets to it.
    """
    root = Path(root)
    out = linked_dir(root)
    spec = _read_spec(root)
    for number, dataset in enumerate(datasets):
        arguments = {"seed": seed, "number": number, "n_users": n_users, "n_items": n_items,
                     "n_candidates": n_candidates, "n_pool_users": n_pool_users}
        fake = _FakeDataset(dataset, **arguments)
        layout.write_dataset(root, fake.name, fake.tables(), user_order=fake.user_order)
        spec[dataset] = arguments
        fileio.write_json_atomic(root / _SPEC, spec)
        if baselines:
            _write_baselines(root, fake)
        if linked:
            _write_linked(out, fake)
    if linking:
        _, files = _upstream(_fakes(spec))
        for rel, data in files.items():
            _write_bytes(root / rel, data)
        register_files(root, files)
    if linked:
        _write_linked_marker(out, root)
    return root


def register_files(root: Path, rels: Sequence[str]) -> None:
    """Add files already under `root` (weights, predictions, ...) to its MANIFEST.json with bytes and SHA-256."""
    root = Path(root)
    entries = {rel: {"bytes": (root / rel).stat().st_size, "sha256": fileio.sha256_file(root / rel)} for rel in rels}
    with layout.manifest_lock(root):
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
        manifest["files"] = dict(sorted((manifest["files"] | entries).items()))
        fileio.write_json_atomic(root / "MANIFEST.json", manifest)


def load_file(path: Path, name: str) -> ModuleType:
    """The Python file `path` as a module under the unique `name` (no change to sys.path or sys.modules)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dead_pid() -> int:
    """The pid of a process that has exited."""
    process = subprocess.Popen([sys.executable, "-c", ""])
    process.wait()
    return process.pid


def full_disk(path, *args, **kwargs):
    """A write (`Path.write_text`, say) that fails on a full disk once the file was created."""
    Path(path).touch()
    raise OSError(errno.ENOSPC, "No space left on device", str(path))


@contextlib.contextmanager
def bounded(seconds: int = 10) -> Iterator[None]:
    """TimeoutError if the block takes longer than `seconds`, where it would block or loop forever (unbounded where
    there is no SIGALRM). The previous handler is restored."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def expired(*_):
        raise TimeoutError("blocked")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def make_clone(root: Path, ignored: Sequence[str] = ()) -> Path:
    """A git work tree at `root` that passes for a clone of the repository (it holds textprefbench/pyproject.toml),
    whose .gitignore lists `ignored` (e.g. "/runs/"); returns `root`."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "textprefbench").mkdir(parents=True, exist_ok=True)
    (root / "textprefbench" / "pyproject.toml").write_text("")
    (root / ".gitignore").write_text("".join(f"{line}\n" for line in ignored))
    return root


def linked_dir(root: Path) -> Path:
    """Where `make_dataset_dir(root, linked=True)` writes the link output by default: `<root>-linked`, next to the
    download, as `textprefbench link --out` refuses a folder inside the download."""
    root = Path(root)
    return root.with_name(f"{root.name}-linked")


def reference_link_output(root: Path, *, linked: Path | None = None, sha256: bool = False) -> Path:
    """Record the table digest (with `sha256`, the file SHA-256 only, as for a --strict build) of every table of the
    link output `linked` (default `linked_dir(root)`) in the fake download's `linking/local/MANIFEST.json.in`, as the
    package reference does for the real download, so that a `Benchmark(root, linked=...)` reads them; returns the
    link output."""
    from textprefbench import identity

    root = Path(root)
    linked = Path(linked) if linked is not None else linked_dir(root)
    path = root / "linking/local/MANIFEST.json.in"
    manifest_in = json.loads(path.read_text(encoding="utf-8"))
    for rel, entry in manifest_in["files"].items():
        if (linked / rel).is_file():
            entry.pop("digest" if sha256 else "sha256", None)
            entry |= {"sha256": fileio.sha256_file(linked / rel)} if sha256 else {
                "digest": identity.table_digest(linked / rel)}
    fileio.write_json_atomic(path, manifest_in)
    register_files(root, ["linking/local/MANIFEST.json.in"])
    return linked


def write_own_profiles(bench, root: Path, *, datasets: Sequence[str] | None = None, drop: int = 0,
                       writer: str = "fake/own-writer") -> Path:
    """Write own profiles (a ProfileSet folder) of every user of both splits of `datasets` (default: all of
    `bench`) to `root` and return it: the published profiles with each tag in upper case and one more tag ("own
    taste <n>", n = the user's position modulo 3), so their vocabularies differ from the published ones. `drop`
    leaves out the last `drop` users of each split (in user_order)."""
    root = Path(root)
    for dataset in bench.datasets if datasets is None else datasets:
        for split in layout.SPLITS:
            order = bench.user_order(dataset, split).tolist()
            users = order[:len(order) - drop] if drop else order
            published = bench.profiles(dataset, split).set_index("user_id")
            frame = pd.DataFrame({
                "user_id": pd.Series(users, dtype=object),
                "profile_text": pd.Series([f"Own profile of {user}." for user in users], dtype=object),
                "tags": pd.Series([[tag.upper() for tag in published.tags[user]] + [f"own taste {n % 3}"]
                                   for n, user in enumerate(users)], dtype=object),
                "writer_model": pd.Series([writer] * len(users), dtype=object)})
            path = root / dataset / f"profiles-{split}.parquet"
            fileio.write_table_private(layout.to_arrow(frame, "profiles", where=str(path)), path)
    return root


def own_inputs(bench, root: Path, datasets: Sequence[str]) -> tuple:
    """(own profiles of every user, a TagSet of the tags of `datasets` derived from them by FakeEmbedder), in `root`."""
    from textprefbench import tags
    from textprefbench.llm.profiles import ProfileSet

    profiles = ProfileSet(write_own_profiles(bench, root / "profiles"))
    for dataset in datasets:
        tags.derive(bench, dataset, root / "tags", tags.Embedder(FakeEmbedder(), "fake/embedder"), profiles=profiles)
    return profiles, tags.TagSet(root / "tags")


SOURCE_CAPS = (40, 120)  # the train caps of `make_source_dir`: train_caps/n_train_interactions-<cap>
EXTRA_ITEMS = 6  # catalogue items of `make_source_dir` outside the items table


def make_source_dir(root: Path, bench: Path, *, datasets: Sequence[str] = ("amazon_x",)) -> Path:
    """Write to `root` (and return it) a dataset directory as one built from source data: the core tables of the
    download `bench` (which needs its link output, `make_dataset_dir(linked=True)`), with the tables of a link
    output held in the folder itself (item_text, item_metadata, profiler_inputs with public ids, interactions/pool)
    and the tables only such a folder has: `catalogue` (item_id, popularity: the items and EXTRA_ITEMS more, with
    item text), `heldout/<split>` (each user's positive candidates and one more item of the items table that is
    neither in the history nor a candidate), and `train_caps/n_train_interactions-<cap>` (user_id: whole pool
    users in file order until their rows reach the cap) for each cap of SOURCE_CAPS."""
    from textprefbench.data import Benchmark

    source = Benchmark(bench, linked=reference_link_output(Path(bench)))
    for dataset in datasets:
        tables = {(table, split): source.table(dataset, table, split)
                  for table in ("candidates", "profiles", "history") for split in layout.SPLITS}
        items = source.items(dataset)
        tables["items", "items"] = items
        tables["item_tags", "items"] = source.table(dataset, "item_tags", "items")
        tables["item_descriptions", "items"] = source.table(dataset, "item_descriptions", "items")
        extra = [f"{dataset}-extra-{n}" for n in range(EXTRA_ITEMS)]
        text = source.item_text(dataset)
        tables["item_text", "items"] = pd.DataFrame({
            "item_id": pd.Series([*text.index, *extra], dtype=object),
            "text_full": pd.Series([*text.tolist(), *(f"Extra item {n}." for n in range(EXTRA_ITEMS))], dtype=object)})
        if layout.source_of(dataset) == "amazon":
            concise = source.item_metadata(dataset, ["text_concise"])
            tables["item_metadata", "items"] = pd.DataFrame({
                "item_id": pd.Series([*concise.item_id, *extra], dtype=object),
                "text_concise": pd.Series([*concise.text_concise, *(f"Extra {n}" for n in range(EXTRA_ITEMS))],
                                          dtype=object)})
        tables["catalogue", "items"] = pd.DataFrame({
            "item_id": pd.Series([*items.item_id, *extra], dtype=object),
            "popularity": np.concatenate([items.rating_count.to_numpy(dtype=np.int64) + 1,
                                          np.arange(1, EXTRA_ITEMS + 1, dtype=np.int64) * 50])})
        for split in layout.SPLITS:
            inputs = source.profiler_inputs(dataset, split)
            tables["profiler_inputs", split] = pd.DataFrame({"user_id": pd.Series(inputs.index, dtype=object),
                                                             "profiler_input": inputs.to_numpy(dtype=object)})
            tables["heldout", split] = _heldout(source, dataset, split, items.item_id.tolist())
        pool = source.pool(dataset)
        tables["interactions", "pool"] = pool
        sizes = pool.groupby("user_id", sort=False).size()
        for cap in SOURCE_CAPS:
            n_users = int(np.searchsorted(np.cumsum(sizes.to_numpy()), cap)) + 1
            tables["train_caps", f"n_train_interactions-{cap}"] = pd.DataFrame(
                {"user_id": pd.Series(sizes.index[:n_users], dtype=object)})
        orders = {split: np.load(source.file(layout.user_order_path(dataset, split)), allow_pickle=False)
                  for split in layout.SPLITS}
        layout.write_dataset(root, dataset, tables, user_order=orders)
    return Path(root)


def _heldout(bench, dataset: str, split: str, items: list[str]) -> pd.DataFrame:
    """user_id, item_id: each user's positive candidates, then the first item of `items` that is neither in the
    user's history nor among its candidates."""
    candidates = bench.candidates(dataset, split)
    seen = pd.concat([bench.history(dataset, split), candidates])[["user_id", "item_id"]].groupby("user_id").item_id
    known = {user: set(found) for user, found in seen}
    rows = candidates.loc[candidates.label == 1, ["user_id", "item_id"]].values.tolist()
    rows += [[user, next(item for item in items if item not in known[user])] for user in candidates.user_id.unique()]
    return pd.DataFrame(rows, columns=["user_id", "item_id"], dtype=object)


def make_raw_sources(root: Path, bench: Path, *, archives: bool = False) -> Path:
    """Write the fake upstream files of a download made by `make_dataset_dir` to `root/amazon/` and
    `root/goodreads/` (the layout of `link --raw`) and return `root`.

    They match the download's linking part (sizes and SHA-256 in `linking/sources.json`, line numbers in the keys)
    and its public tables: rebuilding from them gives the public ids, histories and pool counts of the download.
    Upstream files are shared between datasets as in the real sources (Goodreads authors, genres and community
    reviews; one Amazon category for every Amazon dataset), and selected lines sit among lines no key selects.
    `archives` also writes each file's gzip archive, named as the last part of its url.
    """
    bench, root = Path(bench), Path(root)
    spec = _read_spec(bench)
    assert spec, f"{bench} was not made by make_dataset_dir"
    raw, files = _upstream(_fakes(spec))
    sources = bench / "linking/sources.json"
    assert not sources.exists() or sources.read_bytes() == files["linking/sources.json"], f"{sources} was changed"
    entries = json.loads(files["linking/sources.json"])["files"]
    for rel, data in raw.items():
        _write_bytes(root / rel, data)
        if archives:
            _write_bytes(root / rel.split("/")[0] / entries[Path(rel).name]["url"].rsplit("/", 1)[1],
                         _gzip(data))
    return root


def _read_spec(root: Path) -> dict[str, dict]:
    path = Path(root) / _SPEC
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fakes(spec: Mapping[str, dict]) -> list[_FakeDataset]:
    return [_FakeDataset(name, **arguments) for name, arguments in sorted(spec.items())]


class _FakeDataset:
    """The tables of one fake dataset, drawn from one RandomState in a fixed order. The upstream side (`link`) has
    its own stream, so it does not depend on which other files are written."""

    def __init__(self, dataset: str, *, seed: int, number: int, n_users: int, n_items: int, n_candidates: int,
                 n_pool_users: int) -> None:
        self.name, self.source = dataset, layout.source_of(dataset)
        self.rng = rng = np.random.RandomState([seed, number])
        self._link_seed = [seed, number, 1]
        prefix = "a" if self.source == "amazon" else "g"
        self.space = min(10 ** 7, 50 * n_items)
        numbers = np.sort(rng.permutation(self.space)[:n_items])  # sparse ids, as in the benchmark
        self.item_ids = np.array([f"{prefix}{n:07d}" for n in numbers], dtype=object)
        weights = 1.0 / (1.0 + rng.permutation(n_items)) ** 0.8  # Zipf-like popularity
        self.popularity = weights / weights.sum()
        self.vocabulary = {"test": [f"theme {k:02d}" for k in range(4, 20)],
                           "train": [f"theme {k:02d}" for k in range(16)]}
        self.pool = self._pool(n_pool_users)
        self.profiles: dict[str, pd.DataFrame] = {}
        self.history: dict[str, pd.DataFrame] = {}
        self.candidates: dict[str, pd.DataFrame] = {}
        self.user_order: dict[str, np.ndarray] = {}
        for split in layout.SPLITS:
            self._split(split, n_users, n_candidates)
        self.item_tags = pd.DataFrame(
            [(item, vocabulary, [str(tag) for tag in self.rng.choice(self.vocabulary[vocabulary], 5, replace=False)])
             for item in self.item_ids for vocabulary in sorted(self.vocabulary)],
            columns=["item_id", "vocabulary", "tags"])

    def _items(self, n: int, exclude: np.ndarray | None = None) -> np.ndarray:
        """`n` distinct items drawn by popularity, without `exclude`."""
        p = self.popularity.copy()
        if exclude is not None:
            p[np.isin(self.item_ids, exclude)] = 0.0
        return self.rng.choice(self.item_ids, n, replace=False, p=p / p.sum())

    def _pool(self, n_users: int) -> pd.DataFrame:
        rows = []
        for number in range(n_users):
            items = self._items(self.rng.randint(4, min(12, len(self.item_ids)) + 1))
            ratings = self.rng.randint(1, 6, len(items)).astype(np.float32)
            user = _source_user_id(self.source, f"{self.name}:pool:{number}")
            rows += [(user, item, rating) for item, rating in zip(items, ratings)]
        return (pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
                .sort_values(["user_id", "item_id"], ignore_index=True))

    def _split(self, split: str, n_users: int, n_candidates: int) -> None:
        users = sorted("u" + self.rng.bytes(12).hex() for _ in range(n_users))
        profiles, history, candidates = [], [], []
        n_positive = min(max(1, round(0.2 * n_candidates)), n_candidates - 1)
        vocabulary = self.vocabulary[split]
        for user in users:
            tags = [str(tag) for tag in self.rng.choice(vocabulary, self.rng.randint(3, 6), replace=False)]
            profiles.append((user, f"Enjoys {', '.join(tags)}.", tags, WRITER_MODEL))
            seen = np.sort(self._items(self.rng.randint(2, 5)))
            history += [(user, item) for item in seen]
            drawn = self._items(n_candidates, exclude=seen)
            labels = np.zeros(n_candidates, dtype=np.int8)
            labels[self.rng.choice(n_candidates, n_positive, replace=False)] = 1
            candidates += sorted(zip(itertools.repeat(user), drawn, labels))
        self.profiles[split] = pd.DataFrame(profiles, columns=["user_id", "profile_text", "tags", "writer_model"])
        self.history[split] = pd.DataFrame(history, columns=["user_id", "item_id"])
        frame = pd.DataFrame(candidates, columns=["user_id", "item_id", "label"])
        self.candidates[split] = frame.astype({"label": np.int8})
        order = np.arange(n_users)
        while n_users > 1 and np.array_equal(order, np.arange(n_users)):
            order = self.rng.permutation(n_users)
        self.user_order[split] = order

    def tables(self) -> dict[tuple[str, str], pd.DataFrame]:
        """The core tables, keyed by (table, split)."""
        counts = self.pool.groupby("item_id").size()
        items = pd.DataFrame({"item_id": self.item_ids,
                              "rating_count": counts.reindex(self.item_ids, fill_value=0).to_numpy(np.int32)})
        noun = "product" if self.source == "amazon" else "book"
        descriptions = pd.DataFrame({
            "item_id": self.item_ids,
            "description": [f"A fake {noun} about {', '.join(tags[:2])}."
                            for tags in self.item_tags.tags[self.item_tags.vocabulary == "test"]]})
        tables = {("items", "items"): items, ("item_tags", "items"): self.item_tags,
                  ("item_descriptions", "items"): descriptions, ("cooccurrences", "pool"): self.cooccurrences()}
        for split in layout.SPLITS:
            tables |= {("profiles", split): self.profiles[split], ("history", split): self.history[split],
                       ("candidates", split): self.candidates[split]}
        return tables

    def cooccurrences(self) -> pd.DataFrame:
        """Item pairs (item_id < other_item_id) shared by at least `MIN_SUPPORT` pool users (as in the benchmark)."""
        pairs = self.pool.merge(self.pool, on="user_id", suffixes=("", "_other"))
        pairs = pairs[pairs.item_id < pairs.item_id_other]
        counts = pairs.groupby(["item_id", "item_id_other"]).size().rename("n_users").reset_index()
        counts = counts[counts.n_users >= MIN_SUPPORT].rename(columns={"item_id_other": "other_item_id"})
        return counts.astype({"n_users": np.int32}).sort_values(["item_id", "other_item_id"], ignore_index=True)

    def sampled_users(self, split: str, n: int | None) -> np.ndarray:
        """The benchmark's sample: profiles.user_id[user_order], then RandomState(0).permutation()[:n]."""
        users = np.asarray(self.profiles[split].user_id.to_numpy(), dtype=object)[self.user_order[split]]
        return users if n is None else np.random.RandomState(0).permutation(users)[:n]

    @functools.cached_property
    def link(self) -> _FakeLink:
        return _FakeLink(self, np.random.RandomState(self._link_seed))


class _FakeLink:
    """The upstream side of one fake dataset: source ids, the rows of the full benchmark, and the records of its
    upstream files.

    `records` holds (file name, use, record) with `use` one of ("items", rank) (a line of item-lines.npz),
    ("profile", split, k, position) (a line of profile_rows.parquet: row k of the split), ("pool",) (a line
    selected by a pool bitmap) or None (a line no key selects).
    """

    def __init__(self, fake: _FakeDataset, rng: np.random.RandomState) -> None:
        self.fake, self.rng = fake, rng
        self.amazon = fake.source == "amazon"
        self.salt = int.from_bytes(hashlib.sha256(fake.name.encode()).digest()[:8], "big")
        self.items = {item: self.source_item_id(int(item[1:])) for item in fake.item_ids}
        taken, extra = {int(item[1:]) for item in fake.item_ids}, set[int]()
        while len(extra) < max(2, len(fake.item_ids) // 10):  # the space holds 50 numbers per public item
            if (number := int(rng.randint(fake.space))) not in taken:
                extra.add(number)
        self.pool_only = {f"{fake.item_ids[0][0]}{n:07d}": self.source_item_id(n) for n in sorted(extra)}
        catalogue = list(self.items) + list(self.pool_only)
        self.category = {item: (self.main_category if rng.random_sample() < 0.8 else _SHARED_CATEGORY)
                         for item in catalogue}
        self.pool = self._pool()
        self.users = {split: self._users(split) for split in layout.SPLITS}
        self._noise = itertools.count(10 ** 7)  # item numbers beyond any public one
        self.records: list[tuple[str, tuple | None, dict]] = []
        self._item_records()
        self._profile_records()
        self.records += [(self.pool_file(item), ("pool",), self._interaction(user, self.all_items[item], float(rating)))
                         for user, item, rating in self.pool.itertuples(index=False)]
        self._noise_records()

    @property
    def main_category(self) -> str:
        return "Fake_" + self.fake.name.split("_", 1)[1].title()

    @property
    def all_items(self) -> dict[str, str]:
        return self.items | self.pool_only

    def source_item_id(self, number: int) -> str:
        """Amazon: a parent ASIN ("B" and 9 letters or digits); Goodreads: a decimal book id. Injective in number."""
        if self.amazon:
            value = (number * 2_654_435_761 + self.salt) % 36 ** 9  # the factor is prime to 36
            return "B" + "".join(_ALPHABET[value // 36 ** k % 36] for k in range(8, -1, -1))
        return str((number * 7_654_321 + self.salt) % 10 ** 9)  # the factor is prime to 10

    def review_file(self, item: str) -> str:
        """The file of a profile review of `item`."""
        return f"{self.category[item]}.jsonl" if self.amazon else f"goodreads_reviews_{self.genre}.jsonl"

    def pool_file(self, item: str) -> str:
        return f"{self.category[item]}.jsonl" if self.amazon else f"goodreads_interactions_{self.genre}.jsonl"

    @property
    def genre(self) -> str:
        return self.fake.name.split("_", 1)[1]

    def _pool(self) -> pd.DataFrame:
        """The benchmark pool plus pool-only items, rated by one to three pool users each."""
        users = np.unique(self.fake.pool.user_id.to_numpy())
        rows = [(user, item, np.float32(self.rng.randint(1, 6))) for item in self.pool_only
                for user in self.rng.choice(users, min(len(users), self.rng.randint(1, 4)), replace=False)]
        extra = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"]).astype({"rating": np.float32})
        return (pd.concat([self.fake.pool, extra], ignore_index=True)
                .sort_values(["user_id", "item_id"], ignore_index=True))

    def _users(self, split: str) -> list[tuple[str, str, list[str], list[float]]]:
        """Rows of the full benchmark of a split: (source user id, public user id, profile items, ratings); sorted by
        source id, row k is the public user `profiles.user_id[user_order[k]]`."""
        public = self.fake.profiles[split].user_id.to_numpy()[self.fake.user_order[split]]
        source_ids = sorted(_source_user_id(self.fake.source, f"{self.fake.name}:{split}:{k}")
                            for k in range(len(public)))
        history = self.fake.history[split].groupby("user_id").item_id.apply(list)
        return [(source_id, user, history[user], [float(r) for r in self.rng.randint(1, 6, len(history[user]))])
                for source_id, user in zip(source_ids, public)]

    def _item_records(self) -> None:
        name = self.fake.name
        authors = [str((k * 7919 + self.salt) % 10 ** 8) for k in range(max(3, len(self.items) // 4))]
        used: set[str] = set()
        for item, sid in self.items.items():
            number = int(item[1:])
            if self.amazon:
                self.records.append((f"meta_{self.category[item]}.jsonl", ("items", 0), self._meta(sid, number)))
                community = f"{self.category[item]}.jsonl"
            else:
                writers = [str(a) for a in self.rng.choice(authors, self.rng.randint(1, 3), replace=False)]
                used.update(writers)
                self.records += [
                    (f"goodreads_books_{self.genre}.jsonl", ("items", 0), self._book(sid, number, writers)),
                    ("goodreads_book_genres_initial.jsonl", ("items", 0), self._genres(sid))]
                community = "goodreads_reviews_dedup.jsonl"
            for rank in range(1, self.rng.randint(0, 4) + 1):
                user = _source_user_id(self.fake.source, f"{name}:community:{item}:{rank}")
                rating = float(self.rng.randint(1, 6))
                self.records.append((community, ("items", rank), self._review(user, sid, rating)))
        self.records += [("goodreads_book_authors.jsonl", ("items", 0), self._author(author))
                         for author in sorted(used)]

    def _profile_records(self) -> None:
        for split, rows in self.users.items():
            for k, (source_id, _, items, ratings) in enumerate(rows):
                self.records += [(self.review_file(item), ("profile", split, k, position),
                                  self._review(source_id, self.items[item], rating, position))
                                 for position, (item, rating) in enumerate(zip(items, ratings))]

    def _noise_records(self) -> None:
        """Lines no key selects, about half as many as the selected ones of each file."""
        counts = Counter(name for name, _, _ in self.records)
        for name, count in sorted(counts.items()):
            for _ in range(1 + count // 2):
                sid = self.source_item_id(next(self._noise))
                user = _source_user_id(self.fake.source, f"{self.fake.name}:noise:{sid}")
                if name.startswith("meta_"):
                    record = self._meta(sid, 0)
                elif name.startswith("goodreads_books_"):
                    record = self._book(sid, 0, [])
                elif name == "goodreads_book_genres_initial.jsonl":
                    record = self._genres(sid)
                elif name == "goodreads_book_authors.jsonl":
                    record = self._author(sid)
                elif name.startswith("goodreads_interactions_"):
                    record = self._interaction(user, sid, 0.0)
                else:
                    record = self._review(user, sid, float(self.rng.randint(1, 6)))
                self.records.append((name, None, record))

    # Records shaped like the upstream ones (fields and types of the 2023 Amazon and the UCSD Goodreads files).

    def _review(self, user: str, sid: str, rating: float, position: int = 0) -> dict:
        number = int(self.rng.randint(10 ** 6))
        text = f"Fake review {number}: the story kept me reading.\nIt has a second line."
        if self.amazon:
            return {"rating": rating, "title": f"Fake title {number}", "text": text, "images": [], "asin": sid,
                    "parent_asin": sid, "user_id": user, "timestamp": 1_500_000_000_000 + 86_400_000 * position,
                    "helpful_vote": int(self.rng.randint(0, 3)), "verified_purchase": bool(self.rng.randint(2))}
        date = f"Mon Jan {1 + position % 28:02d} 10:00:00 -0800 2016"
        return {"user_id": user, "book_id": sid, "review_id": _review_id(user, sid),
                "rating": int(rating), "review_text": text, "date_added": date, "date_updated": date,
                "read_at": date, "started_at": "", "n_votes": int(self.rng.randint(0, 5)),
                "n_comments": int(self.rng.randint(0, 2))}

    def _interaction(self, user: str, sid: str, rating: float) -> dict:
        if self.amazon:
            return self._review(user, sid, rating)
        return {"user_id": user, "book_id": sid, "review_id": _review_id(user, sid),
                "is_read": bool(rating), "rating": int(rating), "review_text_incomplete": "",
                "date_added": "Mon Jan 04 10:00:00 -0800 2016", "date_updated": "Mon Jan 04 10:00:00 -0800 2016",
                "read_at": "", "started_at": ""}

    def _meta(self, sid: str, number: int) -> dict:
        price = None if number % 3 == 0 else round(float(self.rng.randint(100, 5000)) / 100, 2)
        return {"main_category": "Fake Category", "title": f"Fake product {number}", "average_rating": 4.1,
                "rating_number": int(self.rng.randint(1, 500)), "features": [f"Feature {k}" for k in range(number % 3)],
                "description": [f"A fake product for tests, number {number}."], "price": price, "images": [],
                "videos": [], "store": f"Fake Brand {number % 7}", "categories": ["Fake", f"Shelf {number % 4}"],
                "details": {"Format": "Fake"}, "parent_asin": sid, "bought_together": None}

    def _book(self, sid: str, number: int, writers: list[str]) -> dict:
        year = "" if number % 5 == 0 else str(1950 + number % 70)
        return {"isbn": "", "text_reviews_count": "3", "series": [], "country_code": "US", "language_code": "eng",
                "popular_shelves": [], "asin": "", "is_ebook": "false", "average_rating": "3.90", "kindle_asin": "",
                "similar_books": [], "description": f"A fake book for tests, number {number}.\nSecond paragraph.",
                "format": "Paperback", "link": "", "authors": [{"author_id": a, "role": ""} for a in writers],
                "publisher": "", "num_pages": "" if number % 4 == 0 else str(100 + number % 400),
                "publication_day": "", "isbn13": "", "publication_month": str(1 + number % 12),
                "edition_information": "", "publication_year": year, "url": "", "image_url": "", "book_id": sid,
                "ratings_count": "12", "work_id": "", "title": f"Fake Book {number}",
                "title_without_series": f"Fake Book {number}"}

    def _genres(self, sid: str) -> dict:
        return {"book_id": sid, "genres": {"fantasy, paranormal": int(self.rng.randint(0, 20)),
                                           "fiction": int(self.rng.randint(1, 20)), "history": 1}}

    def _author(self, author: str) -> dict:
        return {"average_rating": "3.90", "author_id": author, "text_reviews_count": "5",
                "name": f"Fake Author {author}", "ratings_count": "20"}


def _upstream(fakes: Sequence[_FakeDataset]) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """The fake upstream files ("<source>/<name>": bytes) and the download's linking files (path: bytes).

    The records of every dataset of a file are mixed in an order fixed by the file name, so a file shared by several
    datasets holds the lines of all of them."""
    by_file: dict[str, list[tuple[str, tuple | None, dict]]] = defaultdict(list)
    sources: dict[str, str] = {}
    for fake in fakes:
        for name, use, record in fake.link.records:
            by_file[name].append((fake.name, use, record))
            sources[name] = fake.source
    raw, lines = {}, {}
    for name, entries in sorted(by_file.items()):
        shuffle = np.random.RandomState(int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big"))
        lines[name] = [entries[k] for k in shuffle.permutation(len(entries))]
        raw[f"{sources[name]}/{name}"] = "".join(json.dumps(record) + "\n" for _, _, record in lines[name]).encode()
    linking = {"linking/requirements.txt": "".join(pin + "\n" for pin in LINK_PINS).encode()}
    datasets_entry: dict[str, dict] = {}
    references: dict[str, dict] = {}
    for fake in fakes:
        keys, rebuild, reviews = _keys(fake, lines, raw)
        linking |= {f"linking/keys/{fake.name}/{key}": data for key, data in keys.items()}
        datasets_entry[fake.name] = {"rebuild": rebuild, "reviews": reviews}
        references |= _reference_rows(fake)
    described = {name: _source_entry(sources[name], name, raw[f"{sources[name]}/{name}"]) for name in sorted(lines)}
    linking["linking/sources.json"] = _json_bytes({"datasets": datasets_entry, "files": described})
    linking["linking/local/MANIFEST.json.in"] = _json_bytes({"files": dict(sorted(references.items()))}, indent=1)
    return raw, linking


def _keys(fake: _FakeDataset, lines: Mapping[str, list], raw: Mapping[str, bytes]
          ) -> tuple[dict[str, bytes], list[str], list[str]]:
    """The linking keys of one dataset, and its rebuild and profile-review file lists."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    item_lines: dict[str, list[tuple[int, int]]] = defaultdict(list)
    profile: list[tuple[tuple, str, int]] = []
    pool: dict[str, list[int]] = defaultdict(list)
    for name, entries in lines.items():
        for line, (dataset, use, _) in enumerate(entries, start=1):
            if dataset != fake.name or use is None:
                continue
            if use[0] == "items":
                item_lines[name].append((line, use[1]))
            elif use[0] == "profile":
                profile.append(((layout.SPLITS[::-1].index(use[1]), *use[2:]), name, line))  # train first
            else:
                pool[name].append(line)
    encoded = {}
    for name, selected in sorted(item_lines.items()):
        previous, values = 0, []
        for line, rank in selected:  # in line order: the gap from the previous selected line, times 8, plus the rank
            values.append((line - previous) * 8 + rank)
            previous = line
        encoded[name] = np.array(values, dtype=np.uint32)
    profile.sort()
    rows = pa.table({"split": [layout.SPLITS[::-1][key[0]] for key, _, _ in profile],
                     "file": [name for _, name, _ in profile],
                     "line": pa.array([line for _, _, line in profile], pa.int32())})
    buffer = io.BytesIO()
    pq.write_table(rows, buffer, compression="zstd")
    link = fake.link
    union = sorted(link.all_items.values())
    public = {sid: item for item, sid in link.all_items.items()}
    keys = {"item_keys.bin": b"".join(hashlib.sha256(link.items[item].encode()).digest()[:16]
                                      for item in fake.item_ids),
            "item-lines.npz": _npz_bytes(**encoded), "profile_rows.parquet": buffer.getvalue(),
            "item_order.npy": _npy_bytes(np.array([int(public[sid][1:]) for sid in union], dtype=np.uint32))}
    all_files = sorted({name for name, _, _ in link.records})
    parts = []
    for name, numbers in sorted(pool.items()):
        mask = np.zeros(len(lines[name]), dtype=bool)
        mask[np.array(numbers) - 1] = True
        mask_name = f"pool-{all_files.index(name)}.bin"
        keys[mask_name] = zlib.compress(np.packbits(mask).tobytes(), 0)  # stored: the same bytes with any zlib
        data = raw[f"{fake.source}/{name}"]
        parts.append({"bytes": len(data), "mask": mask_name, "name": name, "rows": len(mask),
                      "selected": len(numbers), "sha256": hashlib.sha256(data).hexdigest()})
    keys["pool.json"] = _json_bytes({"dataset": fake.name, "files": parts, "rows": sum(p["selected"] for p in parts)})
    return keys, all_files, sorted({name for _, name, _ in profile})


def _source_entry(source: str, name: str, data: bytes) -> dict:
    if source == "amazon":
        folder = "meta_categories" if name.startswith("meta_") else "review_categories"
        return {"bytes": len(data), "gzip_bytes": len(_gzip(data)), "hub_path": f"raw/{folder}/{name}",
                "sha256": hashlib.sha256(data).hexdigest(), "url": f"{FAKE_URL}amazon/{name}.gz"}
    return {"bytes": len(data), "gzip_bytes": len(_gzip(data)), "sha256": hashlib.sha256(data).hexdigest(),
            "url": f"{FAKE_URL}goodreads/{name.removesuffix('.jsonl')}.json.gz"}


def _reference_rows(fake: _FakeDataset) -> dict[str, dict]:
    """Row counts of the 16 full-benchmark tables of a dataset (MANIFEST.json.in entries without digests)."""
    n_items = len(fake.item_ids)
    rows = {("items", "items"): n_items, ("item_metadata", "items"): n_items, ("item_text", "items"): n_items,
            ("item_tags", "items"): len(fake.item_tags), ("interactions", "pool"): len(fake.link.pool),
            ("item_source_ids", "items"): len(fake.link.all_items)}
    for split in layout.SPLITS:
        n_users = len(fake.profiles[split])
        rows |= {("candidates", split): len(fake.candidates[split]), ("profiles", split): n_users,
                 ("users", split): n_users, ("profiler_inputs", split): n_users,
                 ("profile_interactions", split): len(fake.history[split])}
    return {layout.table_path(fake.name, table, split): {"rows": count, "dataset": fake.name, "table": table,
                                                         "split": split}
            for (table, split), count in rows.items()}


def _write_baselines(root: Path, fake: _FakeDataset) -> None:
    """ALS weights (rows: test then train profiles, items in items order) and the four prediction files."""
    n_users = sum(len(fake.profiles[split]) for split in ("test", "train"))
    rels = []
    for alpha in (1, 40):
        rel = f"weights/{fake.name}/als-{alpha}.npz"
        _write_bytes(root / rel, _npz_bytes(
            users=(0.1 * fake.rng.standard_normal((n_users, FACTORS))).astype(np.float32),
            items=(0.1 * fake.rng.standard_normal((len(fake.item_ids), FACTORS))).astype(np.float32)))
        rels.append(rel)
    test = fake.candidates["test"]
    luna_users = test[test.user_id.isin(fake.sampled_users("test", _LUNA_USERS))]
    for name in PREDICTIONS:
        pairs = test if name == "mlp" else luna_users
        # As in the benchmark: MLP scores are float32; LLM scores are k/10 (many ties) as float64.
        scores = (fake.rng.random(len(pairs)).astype(np.float32) if name == "mlp"
                  else fake.rng.randint(0, 11, len(pairs)) / 10.0)
        frame = pd.DataFrame({"user_id": pairs.user_id.to_numpy(), "item_id": pairs.item_id.to_numpy(),
                              "score": scores})
        rel = f"predictions/{fake.name}/{name}.parquet"
        _write_parquet(root / rel, frame)
        rels.append(rel)
    register_files(root, rels)


def _write_linked(out: Path, fake: _FakeDataset) -> None:
    """The tables of the full benchmark a Benchmark reads from a link output, with source-like user ids.

    Row k of the users, profile_interactions and profiler_inputs tables (sorted by source id) is the public user
    `profiles.user_id[user_order[k]]`. The pool holds pool-only items too, as the real one does. item_metadata and
    item_text (with zero to three community reviews per item) are the rendering of the fake upstream files.
    """
    import pyarrow as pa

    from textprefbench.link import items as item_tables

    noun = "Product" if fake.source == "amazon" else "Book"
    for split in layout.SPLITS:
        users, interactions, inputs = [], [], []
        for source_id, _, items, ratings in fake.link.users[split]:
            users.append((source_id, items))
            interactions += [(source_id, position, item, rating)
                             for position, (item, rating) in enumerate(zip(items, ratings))]
            lines = "\n".join(f"- {noun} {item} | User's rating: {rating:.0f}" for item, rating in zip(items, ratings))
            inputs.append((source_id, f"The user reviewed {len(items)} items.\n{lines}"))
        _write_parquet(out / layout.table_path(fake.name, "users", split),
                       pd.DataFrame(users, columns=["user_id", "profile_item_ids"]))
        _write_parquet(out / layout.table_path(fake.name, "profile_interactions", split),
                       pd.DataFrame(interactions, columns=["user_id", "position", "item_id", "rating"])
                       .astype({"position": np.int32, "rating": np.float32}))
        _write_parquet(out / layout.table_path(fake.name, "profiler_inputs", split),
                       pd.DataFrame(inputs, columns=["user_id", "profiler_input"]))
    metadata, texts = _item_tables(fake)
    _write_parquet(out / layout.table_path(fake.name, "item_text", "items"),
                   pd.DataFrame({"item_id": fake.item_ids, "text_full": texts}))
    path = out / layout.table_path(fake.name, "item_metadata", "items")
    path.parent.mkdir(parents=True, exist_ok=True)
    layout.write_parquet(pa.Table.from_pylist(metadata, schema=item_tables.metadata_schema()), path)
    _write_parquet(out / layout.table_path(fake.name, "interactions", "pool"), fake.link.pool)


def _item_tables(fake: _FakeDataset) -> tuple[list[dict], list[str]]:
    """(item_metadata rows, text_full) of the public items in item order, rendered by `text.render` from the records
    of the fake upstream files, as `link.items.restore` (and the benchmark's linking code) renders the files."""
    from textprefbench.link import items as item_tables
    from textprefbench.text import render

    link = fake.link
    selected = [(name, use, record) for name, use, record in link.records if use is not None and use[0] == "items"]
    authors = {r["author_id"]: r["name"] for name, _, r in selected if name == item_tables.AUTHORS}
    genres = {r["book_id"]: r["genres"] for name, _, r in selected if name == item_tables.GENRES}
    public = {sid: item for item, sid in link.items.items()}
    rendered, shown = {}, defaultdict(dict)
    for name, (_, rank), record in selected:
        if name in (item_tables.AUTHORS, item_tables.GENRES):
            continue
        sid = record["parent_asin" if link.amazon else "book_id"]
        if rank:
            shown[sid][rank] = render.render_review(fake.source, record)
        else:
            rendered[public[sid]] = (render.render_product(record) if link.amazon
                                     else render.render_book(record, authors, genres[sid]))
    metadata, texts = [], []
    for item in fake.item_ids:
        entry, reviews = rendered[item], shown[link.items[item]]
        metadata.append(entry.metadata | {"item_id": item, "text_concise": entry.concise})
        texts.append(render.item_text(entry, [reviews[n] for n in sorted(reviews)]))
    return metadata, texts


def _write_linked_marker(out: Path, root: Path) -> None:
    """LINKED.json listing every table under `out/data`, of this call's datasets and of earlier ones, with the
    SHA-256 of the download's linking/local/MANIFEST.json.in (None without the linking part)."""
    tables = sorted(path.relative_to(out).as_posix() for path in out.glob("data/*/*/*/*.parquet"))
    manifest_in = root / "linking/local/MANIFEST.json.in"
    fileio.write_json_atomic(out / "LINKED.json", {
        "version": __version__, "benchmark_revision": None,
        "manifest_in_sha256": fileio.sha256_file(manifest_in) if manifest_in.is_file() else None, "tables": tables})


def _review_id(user: str, sid: str) -> str:
    """The review_id of a fake Goodreads record."""
    return hashlib.sha256(f"{user}:{sid}".encode()).hexdigest()[:32]


def _source_user_id(source: str, key: str) -> str:
    """A source-like user id from `key`. Goodreads: 32 hex digits; Amazon: "A" and 27 upper-case letters or digits."""
    digest = hashlib.sha256(key.encode()).digest()
    if source == "goodreads":
        return digest[:16].hex()
    return "A" + "".join(_ALPHABET[byte % 36] for byte in digest[:27])


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    layout.write_parquet(layout.to_arrow(frame, where=str(path)), path)


def _write_bytes(path: Path, data: bytes) -> None:
    fileio.write_atomic(path, lambda temporary: temporary.write_bytes(data))


def _json_bytes(value, indent: int = 2) -> bytes:
    return (json.dumps(value, indent=indent, sort_keys=True) + "\n").encode()


def _gzip(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=0, mtime=0)  # stored blocks: the same bytes with any zlib


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    """An .npz archive (members stored, fixed dates), so that equal arrays give equal bytes everywhere."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE)
            with archive.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


# --- embedding ------------------------------------------------------------------------------------------------------


class FakeEmbedder:
    """The `encode` of a SentenceTransformer for tests: one vector per text from `vectors` (text -> vector, after
    the prompt is prepended) or else from the SHA-256 of prompt and text (`dim` values in [-1, 1)). Records each call
    as (texts, prompt, batch_size) in `calls`; with `fail_after`, the call after that many calls raises
    RuntimeError (a job stopped half-way)."""

    device = "cpu"
    dtype = "float32"

    def __init__(self, vectors: Mapping[str, Sequence[float]] | None = None, *, dim: int = 16,
                 fail_after: int | None = None) -> None:
        self.vectors, self.dim, self.fail_after = dict(vectors or {}), dim, fail_after
        self.calls: list[tuple[list[str], str | None, int]] = []

    def encode(self, texts, *, prompt=None, batch_size=32, show_progress_bar=True, normalize_embeddings=False,
               convert_to_numpy=True):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("FakeEmbedder: stopped (fail_after)")
        texts = list(texts)
        self.calls.append((texts, prompt, batch_size))
        out = np.array([self.vectors[text] if text in self.vectors else self._vector((prompt or "") + text)
                        for text in texts], dtype=np.float32).reshape(len(texts), -1)
        return out / np.linalg.norm(out, axis=1, keepdims=True) if normalize_embeddings else out

    def _vector(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode()).digest()
        while len(digest) < self.dim:
            digest += hashlib.sha256(digest).digest()
        return np.frombuffer(digest[:self.dim], dtype=np.uint8).astype(np.float32) / 128.0 - 1.0 + 1e-3


# --- vLLM ------------------------------------------------------------------------------------------------------------


class FakeTokenizer:
    """Whitespace tokens: never more tokens than UTF-8 bytes, like byte-level BPE."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [0] * (len(text.split()) + bool(add_special_tokens))

    def apply_chat_template(self, conversation: Chat, *, tokenize: bool = True, add_generation_prompt: bool = True,
                            **template) -> dict[str, list[int]]:
        """One token per message role, the content's tokens, one for the begin of text and, with
        `add_generation_prompt`, one for the generation prompt; `template` is ignored. As in transformers 5, a mapping
        with `input_ids` and `attention_mask` (a `BatchEncoding`), whose len() is the number of keys, not of tokens.
        """
        assert tokenize, "the vLLM backend only counts the tokens"
        count = sum(1 + len(message["content"].split()) for message in conversation)
        ids = [0] * (count + 1 + bool(add_generation_prompt))
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class FakeEngine:
    """A stand-in for `vllm.LLM` with the surface the vLLM backend uses.

    `replies(chat, n)` gives (text, finish_reason) of the n-th request (from 1) of that chat; an exception it raises
    leaves `llm_engine.step()`, as a crashed engine would. `enqueue_chat` returns ids with a suffix ("<id>-1a2b3c4d")
    while outputs carry "<id>", as vLLM does, and rejects the whole batch when one prompt exceeds `max_model_len`.
    As in vLLM, a request runs for two steps: the first returns an unfinished output for it (`finished=False`, no
    text), the second its finished reply. Each `step()` starts up to `max_num_seqs` waiting requests, the last queued
    first, so a step may return several outputs of both kinds and replies arrive out of order.
    Records: `submitted` (sampling and template kwargs of each enqueue_chat call) and `asked` (chats in finish order).
    """

    def __init__(self, replies: Callable[[Chat, int], tuple[str, str]], *, max_model_len: int = 32768,
                 max_num_seqs: int = 2) -> None:
        self.replies = replies
        self.max_num_seqs = max_num_seqs
        self.model_config = SimpleNamespace(max_model_len=max_model_len, sampling_defaults={},
                                            hf_config=SimpleNamespace(_commit_hash=None))
        self.model_config.get_diff_sampling_param = lambda: dict(self.model_config.sampling_defaults)
        self.llm_engine = self
        self.submitted: list[dict] = []
        self.asked: list[Chat] = []
        self._tokenizer = FakeTokenizer()
        self._queue: list[tuple[str, Chat]] = []  # waiting, the next one last
        self._running: list[tuple[str, Chat]] = []  # started in the previous step
        self._ids = itertools.count()
        self._times: Counter[str] = Counter()

    def get_tokenizer(self) -> FakeTokenizer:
        return self._tokenizer

    def enqueue_chat(self, messages: Sequence[Chat], sampling_params=None, use_tqdm: bool = True, *,
                     chat_template_kwargs: Mapping | None = None) -> list[str]:
        chats = [[dict(message) for message in chat] for chat in messages]  # as sent, whatever the caller does next
        lengths = [len(self._prompt_ids(chat)) for chat in chats]
        if lengths and max(lengths) > self.model_config.max_model_len:
            raise ValueError(f"The decoder prompt (length {max(lengths)}) is longer than the maximum model length of "
                             f"{self.model_config.max_model_len}.")
        self.submitted.append({"n": len(chats), "sampling": sampling_params,
                               "chat_template_kwargs": dict(chat_template_kwargs or {})})
        ids = [str(next(self._ids)) for _ in chats]
        self._queue += zip(ids, chats)
        return [f"{request_id}-1a2b3c4d" for request_id in ids]

    def has_unfinished_requests(self) -> bool:
        return bool(self._queue or self._running)

    def step(self) -> list[SimpleNamespace]:
        """Finish the requests started in the previous step, then start the next ones."""
        outputs = []
        finishing, self._running = self._running, []
        for request_id, chat in finishing:
            self.asked.append(chat)
            key = json.dumps(chat, sort_keys=True)
            self._times[key] += 1
            text, finish_reason = self.replies(chat, self._times[key])
            reply = SimpleNamespace(text=text, finish_reason=finish_reason,
                                    token_ids=self._tokenizer.encode(text, False))
            outputs.append(self._output(request_id, chat, reply, finished=True))
        while self._queue and len(self._running) < self.max_num_seqs:
            request_id, chat = self._queue.pop()
            self._running.append((request_id, chat))
            partial = SimpleNamespace(text="", finish_reason=None, token_ids=[])
            outputs.append(self._output(request_id, chat, partial, finished=False))
        return outputs

    def _output(self, request_id: str, chat: Chat, reply: SimpleNamespace, *, finished: bool) -> SimpleNamespace:
        return SimpleNamespace(request_id=request_id, finished=finished, outputs=[reply], num_cached_tokens=0,
                               prompt_token_ids=self._prompt_ids(chat))

    def _prompt_ids(self, chat: Chat) -> list[int]:
        return self._tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)["input_ids"]
