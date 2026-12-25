"""A benchmark download or dataset directory: verified table reads, user sampling, shards and run inputs.

Every file is checked against MANIFEST.json (size and SHA-256, once per process) before it is read; tables of a
link output (`linked`) are checked by content against the reference digests. Tables are returned as fresh
DataFrames in file order; list columns hold Python lists of str.

Sampling (`sample_users`) is the benchmark's: the split's profile users in the order of
`linking/keys/<ds>/user_order_<split>.npy`, then `RandomState(seed).permutation(...)[:n]`. With seed 0, the first 100
test users are those of the leaderboard's GPT-6 rows, and a sample of n is a prefix of the sample of m > n.
"""
from __future__ import annotations

import collections
import difflib
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench import datasets, fileio, hub, identity
from textprefbench.errors import InputError, IntegrityError, check_int, check_seed, counted

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.tags import TagSet

PREDICTIONS = ("luna", "luna_hub", "astra_hub", "mlp")  # predictions/<ds>/<name>.parquet of the baselines part
MANIFEST_IN = "linking/local/MANIFEST.json.in"  # full-benchmark tables a link output rebuilds: rows, sizes, SHA-256
CACHED_TABLES = 8  # verified tables kept in memory per Benchmark
# (fileio.content_key, reference digest, reference sha256) -> table digest of the link-output files checked so far
_linked_checked: dict[tuple, str] = {}
# The paper step that writes a table into a dataset directory, named when the table is missing.
_STEPS = {"profiles": "scripts/generate_profiles.py", "item_tags": "scripts/generate_item_tags.py"}
# What reading a damaged or foreign Parquet file raises: pyarrow's ArrowInvalid, ArrowTypeError and
# ArrowNotImplementedError subclass these, and table_digest raises TypeError for a column type it does not support.
_UNREADABLE = (OSError, ValueError, TypeError, NotImplementedError)
# The `textprefbench link` command that writes a table of a link output.
_LINK_COMMAND = {"item_text": "items", "item_metadata": "items", "users": "profiler-inputs",
                 "profile_interactions": "profiler-inputs", "profiler_inputs": "profiler-inputs",
                 "interactions": "rebuild"}


class Benchmark:
    """A benchmark download or dataset directory (`root`, holding MANIFEST.json); `linked` = an output of
    `textprefbench link` (original item text, reviews and profiler inputs)."""

    root: Path
    linked: Path | None
    revision: str | None
    manifest: dict
    datasets: tuple[str, ...]
    offline: bool

    def __init__(self, root: Path | str, *, linked: Path | str | None = None) -> None:
        self.root = Path(root).resolve()
        path = self.root / "MANIFEST.json"
        try:
            with fileio.open_file(path, "pass a benchmark download or a dataset directory") as file:
                self._manifest_bytes = file.read()
        except FileNotFoundError:
            raise InputError(f"{self.root} holds no MANIFEST.json: pass a benchmark download (`textprefbench "
                             "download --local-dir DIR`) or a dataset directory") from None
        self.manifest = manifest = hub.parse_manifest(self._manifest_bytes, path)
        if linked is not None and not Path(linked).is_dir():
            raise InputError(f"--linked {linked} is not a folder: pass the --out folder of `textprefbench link`")
        self.linked = Path(linked).resolve() if linked is not None else None
        self.revision = hub.resolved_revision(self.root)
        self.offline = hub.is_offline()
        present = {rel.split("/")[2] for rel in manifest["files"] if rel.startswith("data/") and rel.count("/") >= 4}
        self.datasets = tuple(name for name in datasets.DATASETS if name in present) + tuple(
            sorted(present - set(datasets.DATASETS)))
        self._tables: collections.OrderedDict[str, pa.Table] = collections.OrderedDict()
        self._manifest_in: dict | None = None

    @classmethod
    def open(cls, data: Path | str | None = None, *, revision: str | None = None,
             linked: Path | str | None = None, offline: bool | None = None) -> Benchmark:
        """The benchmark at `data`, $TEXTPREFBENCH_DATA, the Hugging Face cache or a fresh download (`hub.locate`)."""
        bench = cls(hub.locate(data, revision=revision, offline=offline), linked=linked)
        bench.offline = hub.is_offline(offline)
        return bench

    def __repr__(self) -> str:
        return f"Benchmark({str(self.root)!r}, revision={self.revision!r}, datasets={len(self.datasets)})"

    def manifest_sha256(self) -> str:
        """Hex SHA-256 of MANIFEST.json as read (the identity of prefs-bench 0.1-0.3 runs)."""
        return hashlib.sha256(self._manifest_bytes).hexdigest()

    def key(self) -> tuple[str, str, str | None]:
        """(root, manifest_sha256, link output or None): what a fit memoised in the process depends on."""
        return str(self.root), self.manifest_sha256(), None if self.linked is None else str(self.linked)

    # --- files and tables ------------------------------------------------------------------------------------

    def file(self, rel: str) -> Path:
        """A file of the download, checked against MANIFEST.json; a file of a part not on disk is fetched first
        (downloads made by `textprefbench download` only, unless offline)."""
        entry = self._entry(rel)
        if not (self.root / rel).is_file() and not self.offline and self.revision is not None:
            hub.fetch(self.root, rel, self.revision)
        return hub.check_file(self.root, rel, entry, revision=self.revision)

    def table(self, dataset: str, table: str, split: str, columns: list[str] | None = None) -> pd.DataFrame:
        """One table of the download, e.g. table("amazon_movies_tv", "candidates", "test"), in file order."""
        self._dataset(dataset)
        rel = datasets.table_path(dataset, table, split)
        if rel not in self.manifest["files"]:
            step = _STEPS.get(table, "scripts/build_dataset.py")
            raise InputError(f"{self.root} has no {table} table for {dataset} ({split}) in MANIFEST.json: download "
                             f"the benchmark again, or, in a paper dataset directory, write it with {step}")
        return _to_pandas(self._arrow(rel, table), columns, rel)

    def candidates(self, dataset: str, split: str, *, max_users: int | None = None, seed: int = 0,
                   check_profiles: bool = True) -> pd.DataFrame:
        """user_id, item_id, label (int8) of the split, in file order; `max_users`: only the sampled users'.

        Checked: no missing values, no duplicate pairs, labels 0 or 1, every user with a positive and a negative,
        and, unless not `check_profiles`, the same users as the profiles table (when present).
        """
        datasets.check_split(split)
        frame = self.table(dataset, "candidates", split, columns=["user_id", "item_id", "label"])
        where = datasets.table_path(dataset, "candidates", split)
        if frame.isna().to_numpy().any():
            raise IntegrityError(f"{where} has missing values: download it again")
        if frame.duplicated(["user_id", "item_id"]).any():
            raise IntegrityError(f"{where} lists a pair twice: download it again")
        if not frame.label.isin([0, 1]).all():
            raise IntegrityError(f"{where} has labels other than 0 and 1: download it again")
        labels = frame.groupby("user_id", sort=False).label.agg(["min", "max"])
        if len(bad := labels.index[(labels["min"] != 0) | (labels["max"] != 1)]):
            raise IntegrityError(f"{where}: {len(bad)} users lack a positive or a negative candidate; every "
                                 "evaluated user needs both")
        if check_profiles and datasets.table_path(dataset, "profiles", split) in self.manifest["files"]:
            users = self.table(dataset, "profiles", split, columns=["user_id"]).user_id
            if len(labels) != len(users) or not labels.index.isin(users).all():
                raise IntegrityError(f"{where} and the profiles of {dataset} ({split}) name different users: "
                                     "download the dataset again")
        if max_users is not None:
            frame = frame[frame.user_id.isin(self.sample_users(dataset, split, max_users, seed=seed))]
        return frame.reset_index(drop=True)

    def profiles(self, dataset: str, split: str, *, own: ProfileSet | None = None) -> pd.DataFrame:
        """user_id (unique), profile_text, tags, writer_model: the published profiles, or `own` ones."""
        datasets.check_split(split)
        if own is not None:
            return own.table(dataset, split)
        frame = self.table(dataset, "profiles", split)
        _unique(frame.user_id, datasets.table_path(dataset, "profiles", split))
        return frame

    def history(self, dataset: str, split: str) -> pd.DataFrame:
        """user_id, item_id: the items each user of the split rated before (their profile items)."""
        datasets.check_split(split)
        return self.table(dataset, "history", split)

    def items(self, dataset: str) -> pd.DataFrame:
        """item_id (unique), rating_count[, rating_mean]: the catalogue, in file order."""
        frame = self.table(dataset, "items", "items")
        _unique(frame.item_id, datasets.table_path(dataset, "items", "items"))
        return frame

    def item_tags(self, dataset: str, vocabulary: str, *, own: TagSet | None = None) -> pd.Series:
        """item_id -> list of tags, from the tag vocabulary of one split ("test" or "train"): the published item
        tags, or `own` ones (`textprefbench tags`), which must tag exactly the items of the items table."""
        datasets.check_split(vocabulary, "vocabulary")
        if own is not None:
            found = own.item_tags(dataset, vocabulary)
            items = self.items(dataset).item_id
            if len(found) != len(items) or not found.index.isin(items).all():
                raise InputError(f"the own item tags of {dataset} ({vocabulary}) in {own.root} tag other items than "
                                 "the items table: derive them again with `textprefbench tags` for this benchmark")
            return found
        frame = self.table(dataset, "item_tags", "items")
        frame = frame[frame.vocabulary == vocabulary]
        return _series(frame, "item_id", "tags", datasets.table_path(dataset, "item_tags", "items"))

    def item_descriptions(self, dataset: str) -> pd.Series:
        """item_id -> the public item description (the item text of the published runs)."""
        return _series(self.table(dataset, "item_descriptions", "items"), "item_id", "description",
                       datasets.table_path(dataset, "item_descriptions", "items"))

    def cooccurrences(self, dataset: str) -> pd.DataFrame:
        """item_id, other_item_id (item_id < other_item_id), n_users: item pairs shared by pool users."""
        return self.table(dataset, "cooccurrences", "pool")

    # --- linked tables ---------------------------------------------------------------------------------------

    def item_text(self, dataset: str) -> pd.Series:
        """item_id -> original item text with up to five community reviews (`text_full`): from the link output,
        content-checked, or from a dataset directory that holds it."""
        frame, _ = self._linked(dataset, "item_text", "items", columns=["item_id", "text_full"])
        return _series(frame, "item_id", "text_full", datasets.table_path(dataset, "item_text", "items"))

    def item_metadata(self, dataset: str, columns: list[str] | None = None) -> pd.DataFrame:
        """item_id (unique) and the item_metadata fields (`columns`, default all), e.g. text_concise: from the
        link output, content-checked, or from a dataset directory that holds it."""
        if columns is not None and "item_id" not in columns:
            columns = ["item_id", *columns]
        frame, _ = self._linked(dataset, "item_metadata", "items", columns=columns)
        _unique(frame.item_id, datasets.table_path(dataset, "item_metadata", "items"))
        return frame

    def profiler_inputs(self, dataset: str, split: str) -> pd.Series:
        """public user_id -> profiler input (the text a profile writer reads); in `user_order` order from a link
        output, in file order from a dataset directory."""
        datasets.check_split(split)
        frame, _ = self._linked(dataset, "profiler_inputs", split, columns=["user_id", "profiler_input"])
        if self.linked is None:  # a dataset directory: public ids already
            return _series(frame, "user_id", "profiler_input", datasets.table_path(dataset, "profiler_inputs", split))
        public = self._public_users(dataset, split, frame.user_id.to_numpy(dtype=object), "profiler_inputs")
        return pd.Series(frame.profiler_input.to_numpy(), index=pd.Index(public, name="user_id"),
                         name="profiler_input")

    def profile_interactions(self, dataset: str, split: str) -> pd.DataFrame:
        """public user_id, position, item_id, rating: each user's profile items, in file order."""
        datasets.check_split(split)
        frame, _ = self._linked(dataset, "profile_interactions", split)
        if self.linked is None:
            return frame
        users, _ = self._linked(dataset, "users", split, columns=["user_id"])
        source = users.user_id.to_numpy(dtype=object)
        public = self._public_users(dataset, split, source, "users")
        mapped = frame.user_id.map(pd.Series(public, index=source))
        if mapped.isna().any():
            raise IntegrityError(f"profile_interactions of {dataset} ({split}) under {self.linked} name users that "
                                 f"are not in its users table: rebuild with "
                                 f"{datasets.link_command('profiler-inputs', dataset, self.linked)}")
        return frame.assign(user_id=mapped.to_numpy(dtype=object))

    def pool(self, dataset: str) -> pd.DataFrame:
        """The pool users' interactions (interactions/pool: opaque pool user ids, item_id, rating), in file order."""
        return self._linked(dataset, "interactions", "pool")[0]

    def link_reference(self, dataset: str, table: str, split: str) -> dict:
        """{"rows", "digest", "sha256"} of a table a link output rebuilds, for this download: the package's
        reference digest, else the digest or file SHA-256 in the download's linking/local/MANIFEST.json.in."""
        rel = datasets.table_path(dataset, table, split)
        entry = self.manifest["files"].get(MANIFEST_IN)
        if entry is None:
            raise InputError(f"{self.root} has no {MANIFEST_IN}: linked inputs need a benchmark download")
        reference = identity.link_reference(entry.get("sha256"))
        if reference is not None and rel in reference["tables"]:
            known = reference["tables"][rel]
            return {"rows": known.get("rows"), "digest": known.get("digest"), "sha256": None}
        if self._manifest_in is None:
            self._manifest_in = json.loads(self.file(MANIFEST_IN).read_text(encoding="utf-8"))
        known = self._manifest_in.get("files", {}).get(rel)
        if not known or not (known.get("digest") or known.get("sha256")):
            raise InputError(f"textprefbench has no reference for {rel} at this benchmark revision: upgrade the "
                             "package")
        return {"rows": known.get("rows"), "digest": known.get("digest"), "sha256": known.get("sha256")}

    # --- sampling --------------------------------------------------------------------------------------------

    def user_order(self, dataset: str, split: str) -> np.ndarray:
        """The split's profile users (object array) in the benchmark's sampling order: profiles.user_id[order]."""
        datasets.check_split(split)
        users = self.table(dataset, "profiles", split, columns=["user_id"]).user_id
        _unique(users, datasets.table_path(dataset, "profiles", split))
        users = users.to_numpy(dtype=object)
        rel = datasets.user_order_path(dataset, split)
        order = np.load(self.file(rel), allow_pickle=False)
        if not datasets.is_permutation(order, len(users)):
            raise IntegrityError(f"{rel} is not a permutation of the {len(users)} profile rows: download it again")
        return users[order]

    def sample_users(self, dataset: str, split: str, max_users: int | None, *, seed: int = 0) -> np.ndarray:
        """The first `max_users` users of the benchmark's sample (all users in `user_order` order if None)."""
        users = self.user_order(dataset, split)
        if _check_max_users(max_users) is None:
            return users
        return np.random.RandomState(check_seed(seed)).permutation(users)[:int(max_users)]

    def pairs(self, dataset: str, split: str, *, max_users: int | None = None, shards: int = 1) -> pd.DataFrame:
        """user_id, item_id, shard of the sampled candidate pairs (file order, no labels): the n-th user of the
        pairs belongs to shard n modulo `shards`."""
        check_int(shards, "shards", minimum=1)
        pairs = self.candidates(dataset, split, max_users=max_users)[["user_id", "item_id"]]
        numbers, users = pd.factorize(pairs.user_id)
        if shards > len(users):
            raise InputError(f"{dataset}: {shards} shards for {len(users)} users; the shard count n can be at most "
                             f"the number of sampled users ({len(users)})")
        return pairs.assign(shard=numbers % shards)

    # --- results ---------------------------------------------------------------------------------------------

    def reference_results(self, *, matched: bool = False) -> dict:
        """reference_results.json, or matched_results.json (the users every compared method scored)."""
        name = "matched_results.json" if matched else "reference_results.json"
        return json.loads(self.file(name).read_text(encoding="utf-8"))

    def predictions(self, dataset: str, name: str) -> pd.DataFrame:
        """user_id, item_id, score of a published prediction file (baselines part): luna, luna_hub, astra_hub, mlp."""
        self._dataset(dataset)
        if name not in PREDICTIONS:
            raise InputError(f"unknown prediction file {name!r}: use one of {', '.join(PREDICTIONS)}")
        rel = f"predictions/{dataset}/{name}.parquet"
        return _to_pandas(self._arrow(rel, None), ["user_id", "item_id", "score"], rel)

    # --- run inputs ------------------------------------------------------------------------------------------

    def inputs(self, dataset: str, split: str, *, task: str = "score", max_users: int | None = None,
               linked_items: bool = False, own_profiles: ProfileSet | None = None, users: str = "sample") -> dict:
        """The digests that define a run's inputs for one dataset and split; the files are checked.

        score: candidates, user_order (None without max_users), public_users (the users in sampling order, which
        decide every sample of the run: the published profile rows under user_order, also with own profiles),
        profiles (published, or "own:" + digest with profiles_writer), items (descriptions, or "linked:" + item
        text digest), prompt. profile: user_order, profiles (they decide the users), profiler_inputs, prompt; with
        `users` "profiler_inputs" (the users of the profiler inputs in file order, as `llm.profiles.profile_task`
        takes them) profiles is None, and user_order too unless the profiler inputs come from a link output
        (`identity.uses_user_order`). The rows of a link output are the users profiles.user_id[user_order]: without
        profiles, public_users records those ids.
        """
        from textprefbench.text import prompts

        datasets.check_split(split)
        _check_max_users(max_users)
        source = datasets.source_of(dataset)
        if users not in ("sample", "profiler_inputs") or (users != "sample" and task != "profile"):
            raise InputError(f"users {users!r}: use sample, or profiler_inputs for the profile task")
        by_file = users == "profiler_inputs"
        user_order = (self._sha256(datasets.user_order_path(dataset, split))
                      if identity.uses_user_order(task, max_users, users, self.linked is not None) else None)
        profiles = None if by_file else self._sha256(datasets.table_path(dataset, "profiles", split))
        if task == "profile":
            if linked_items or own_profiles is not None:
                raise InputError("the profile task reads profiler inputs: it takes neither linked items nor own "
                                 "profiles")
            found = {"user_order": user_order, "profiles": profiles,
                     "profiler_inputs": self._linked_input(dataset, "profiler_inputs", split)[1],
                     "prompt": prompts.prompts_sha256(source, "profile")}
            if by_file and self.linked is not None:
                found["public_users"] = self.input_digest(dataset, "public_users", split)
            return found
        if task != "score":
            raise InputError(f"unknown task {task!r}: use score or profile")
        inputs = {"candidates": self._sha256(datasets.table_path(dataset, "candidates", split)),
                  "user_order": user_order, "public_users": self.input_digest(dataset, "public_users", split)}
        if own_profiles is None:
            inputs["profiles"] = profiles
        else:
            inputs["profiles"] = "own:" + own_profiles.digest(dataset, split)
            inputs["profiles_writer"] = own_profiles.writer_model(dataset, split)
        inputs["items"] = (self._linked_input(dataset, "item_text", "items")[1] if linked_items
                           else self._sha256(datasets.table_path(dataset, "item_descriptions", "items")))
        inputs["prompt"] = prompts.prompts_sha256(source, "score")
        return inputs

    def input_digest(self, dataset: str, table: str, split: str) -> str:
        """The digest that names one input table in a result: "linked:<table digest>" for a table of the link
        output (content-checked), else "sha256:<MANIFEST digest>" (file checked). `table` "user_order" names
        `linking/keys/<ds>/user_order_<split>.npy`, "public_users" the ids of `user_order` (`identity.ids_digest`)."""
        self._dataset(dataset)
        if table == "user_order":
            return self._sha256(datasets.user_order_path(dataset, split))
        if table == "public_users":
            return identity.ids_digest(self.user_order(dataset, split))
        if table in _LINK_COMMAND:
            return self._linked_input(dataset, table, split)[1]
        return self._sha256(datasets.table_path(dataset, table, split))

    # --- helpers ---------------------------------------------------------------------------------------------

    def _entry(self, rel: str) -> dict:
        if fileio.outside_paths([str(rel)]):
            raise InputError(f"{rel} is not a path inside the benchmark")
        entry = self.manifest["files"].get(rel)
        if not isinstance(entry, dict):
            raise InputError(f"{rel} is not listed in {self.root / 'MANIFEST.json'}: check the name, or download "
                             "another revision")
        return entry

    def _sha256(self, rel: str) -> str:
        """"sha256:" + the MANIFEST digest of `rel`, after checking the file."""
        self.file(rel)
        return "sha256:" + self.manifest["files"][rel]["sha256"]

    def _arrow(self, rel: str, table: str | None) -> pa.Table:
        """The checked Arrow table at `rel` (LRU of CACHED_TABLES); columns checked against MANIFEST.json."""
        if rel in self._tables:
            self._tables.move_to_end(rel)
            return self._tables[rel]
        expected = self.manifest["files"].get(rel, {}).get("columns")
        required = datasets.COLUMNS.get(table or "", {})
        if isinstance(expected, dict) and (wrong := [name for name, kind in required.items()
                                                     if expected.get(name) != kind]):
            needs = ", ".join(f"{name} {required[name]}" for name in wrong)
            raise InputError(f"{rel}: this textprefbench needs the columns {needs}, which MANIFEST.json does not "
                             "list: use the tested benchmark revision, or upgrade the package")
        arrow = datasets.read_parquet(self.file(rel))
        if isinstance(expected, dict) and sorted(arrow.column_names) != sorted(expected):
            raise IntegrityError(f"{rel} has columns {', '.join(arrow.column_names)}, MANIFEST.json lists "
                                 f"{', '.join(sorted(expected))}: download it again")
        self._tables[rel] = arrow
        if len(self._tables) > CACHED_TABLES:
            self._tables.popitem(last=False)
        return arrow

    def _linked(self, dataset: str, table: str, split: str, columns: list[str] | None = None
                ) -> tuple[pd.DataFrame, str]:
        """(table, its input digest): from the link output, content-checked ("linked:" + table digest), else from
        the dataset directory itself ("sha256:" + file digest)."""
        import pyarrow.parquet as pq

        path, digest = self._linked_input(dataset, table, split)
        rel = datasets.table_path(dataset, table, split)
        if path is None:
            return _to_pandas(self._arrow(rel, table), columns, rel), digest
        try:
            names = pq.read_schema(path).names
        except _UNREADABLE as error:
            raise self._unreadable(dataset, table, split, error) from error
        if columns is not None and (missing := [name for name in columns if name not in names]):
            raise InputError(f"{rel} under {self.linked} has no column {', '.join(missing)}")
        try:
            arrow = datasets.read_parquet(path, columns=columns)
        except _UNREADABLE as error:
            raise self._unreadable(dataset, table, split, error) from error
        return _to_pandas(arrow, None, rel), digest

    def _unreadable(self, dataset: str, table: str, split: str, error: Exception) -> IntegrityError:
        rel = datasets.table_path(dataset, table, split)
        text = str(error).strip().splitlines()[0] if str(error).strip() else ""  # Arrow errors add a schema dump
        return IntegrityError(f"{rel} under {self.linked} is not a readable table ({type(error).__name__}"
                              f"{': ' + text if text else ''}): rebuild it with "
                              f"{datasets.link_command(_LINK_COMMAND[table], dataset, self.linked)}")

    def missing_linked(self, dataset: str, table: str, split: str) -> str | None:
        """Why the table a link output rebuilds is not there to read (neither in a dataset directory nor in
        `linked`), or None; reads nothing."""
        self._dataset(dataset)
        rel = datasets.table_path(dataset, table, split)
        command = datasets.link_command(_LINK_COMMAND[table], dataset, self.linked)
        if self.linked is None and rel not in self.manifest["files"]:
            paper = (" (a paper dataset directory holds item_text and item_metadata once rebuilt with "
                     "scripts/build_dataset.py)" if table in ("item_text", "item_metadata") else "")
            return (f"{table} of {dataset} ({split}) comes from a link output: run {command} and pass --linked "
                    f"DIR{paper}")
        if self.linked is not None and not (self.linked / rel).is_file():
            return f"{self.linked} has no {rel}: run {command}"
        return None

    def _linked_input(self, dataset: str, table: str, split: str) -> tuple[Path | None, str]:
        """(the link-output file, or None in a dataset directory; the input digest), after the check, without
        reading the table. A link-output file is checked once per process while it stays the same file."""
        if (missing := self.missing_linked(dataset, table, split)) is not None:
            raise InputError(missing)
        rel = datasets.table_path(dataset, table, split)
        if self.linked is None:
            return None, self._sha256(rel)
        path = self.linked / rel
        stat = path.stat()
        reference = self.link_reference(dataset, table, split)
        file_key = fileio.content_key(path, stat)
        key = (file_key, reference["digest"], reference["sha256"])
        if file_key is None or (digest := _linked_checked.get(key)) is None:
            digest = self._linked_digest(path, dataset, table, split, reference)
            if file_key is not None:
                _linked_checked[key] = digest
        return path, "linked:" + digest

    def _linked_digest(self, path: Path, dataset: str, table: str, split: str, reference: dict) -> str:
        """The content digest of the link-output file `path`, after checking it against `reference`."""
        rel = datasets.table_path(dataset, table, split)
        command = datasets.link_command(_LINK_COMMAND[table], dataset, self.linked)
        if reference["digest"] is None and fileio.sha256_file(path) != reference["sha256"]:
            # Only the file SHA-256 is known, which holds for files written in the pinned environment.
            requirements = self.root / "linking" / "requirements.txt"
            raise IntegrityError(f"{rel} under {self.linked} differs from the reference file SHA-256, the only "
                                 "reference textprefbench has at this benchmark revision (files written in the "
                                 "pinned environment match it): upgrade textprefbench, or, after `pip install -r "
                                 f"{requirements}`, rebuild it with {command[:-1]} --strict`")
        try:
            digest = identity.table_digest(path)
        except _UNREADABLE as error:
            raise self._unreadable(dataset, table, split, error) from error
        if reference["digest"] is not None and digest != reference["digest"]:
            raise IntegrityError(f"{rel} under {self.linked} differs from the reference: rebuild it with {command}")
        return digest

    def _public_users(self, dataset: str, split: str, source_ids: np.ndarray, table: str) -> np.ndarray:
        """The public ids of the rows of a link-output table: row k is user_order[k]. Its rows must be the users
        table's, in order (source ids are compared here and never returned)."""
        public = self.user_order(dataset, split)
        users = (source_ids if table == "users"
                 else self._linked(dataset, "users", split, columns=["user_id"])[0].user_id.to_numpy(dtype=object))
        if len(source_ids) != len(public) or not np.array_equal(source_ids, users):
            raise IntegrityError(f"{table} of {dataset} ({split}) under {self.linked} does not match its users table "
                                 f"and the {len(public)} profiles: rebuild with "
                                 f"{datasets.link_command('profiler-inputs', dataset, self.linked)}")
        return public

    def _dataset(self, dataset: str) -> None:
        if dataset not in self.datasets:
            close = difflib.get_close_matches(dataset, self.datasets, n=3)
            hint = f"did you mean {', '.join(close)}?" if close else f"present: {', '.join(self.datasets) or 'none'}"
            raise InputError(f"{self.root} has no dataset {dataset!r}: {hint}")


def load(data: Path | str | None = None, **kw) -> Benchmark:
    """The benchmark (= Benchmark.open): `data`, $TEXTPREFBENCH_DATA, the Hugging Face cache or a download."""
    return Benchmark.open(data, **kw)


def _check_max_users(max_users: int | None) -> int | None:
    """`max_users` if it is None or a positive integer, else InputError."""
    if max_users is not None:
        check_int(max_users, "max_users", minimum=1)
    return max_users


def _to_pandas(arrow: pa.Table, columns: Sequence[str] | None, rel: str) -> pd.DataFrame:
    """A fresh DataFrame of `columns` (all if None); list columns as Python lists."""
    import pyarrow as pa

    if columns is not None:
        if missing := [name for name in columns if name not in arrow.column_names]:
            raise InputError(f"{rel} has no column {', '.join(missing)}")
        arrow = arrow.select(list(columns))
    lists = [field.name for field in arrow.schema if pa.types.is_list(field.type) or pa.types.is_large_list(field.type)]
    frame = arrow.drop_columns(lists).to_pandas()
    for name in lists:
        frame[name] = pd.Series(arrow.column(name).to_pylist(), index=frame.index, dtype=object)
    return frame[arrow.column_names]


def _unique(values: pd.Series, rel: str) -> None:
    """IntegrityError if `values` misses or repeats one; the message counts them and names none (user ids may be
    source ids)."""
    if missing := int(values.isna().sum()):
        raise IntegrityError(f"{rel} misses {counted(missing, f'{values.name} value')}: download it again")
    if repeated := values[values.duplicated()].nunique():
        raise IntegrityError(f"{rel} repeats {counted(repeated, f'{values.name} value')}: download it again")


def _series(frame: pd.DataFrame, key: str, value: str, rel: str) -> pd.Series:
    _unique(frame[key], rel)
    return pd.Series(frame[value].to_numpy(), index=pd.Index(frame[key].to_numpy(), name=key), name=value)
