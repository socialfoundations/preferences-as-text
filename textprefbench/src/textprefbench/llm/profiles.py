"""Own profiles: the profile task, profile sets on disk, and the export of a profile run.

Flow: `link profiler-inputs` writes the profiler inputs (the users' own reviews), the profile task asks a model for a
profile of each sampled user (stored as any run, `task: "profile"`), `export` writes
`<out>/<dataset>/profiles-<split>.parquet` once every user is settled, and a score run reads that folder as a
ProfileSet (`run --profiles`).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets as layout
from textprefbench import fileio, identity
from textprefbench._version import __version__
from textprefbench.errors import Incomplete, InputError, IntegrityError, check_int, counted
from textprefbench.fileio import iter_jsonl, write_json_atomic, write_table_private
from textprefbench.llm.store import ANSWERS, Attempts
from textprefbench.llm.tasks import Task, check_shard, split_answer, usage
from textprefbench.text import fit, parse, prompts

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

    from textprefbench.data import Benchmark
    from textprefbench.llm.backends import Backend, Chat, Reply
    from textprefbench.llm.settings import Settings

USER = ("user_id",)
COLUMNS = ("user_id", "profile_text", "tags", "writer_model")  # of a profiles table
SETTINGS = ("backend", "attempts", "answer_after", "template", "sampling", "request", "retry_request",
            "max_prompt_tokens", "token_estimate")  # of the export JSON
USER_INPUTS = ("user_order", "profiles")  # the inputs of a profile run that decide its users


@dataclass(frozen=True)
class ProfileTask(Task):
    """The profile task; `fitted(user)`: the user's shortened profiler input (None: sent whole), made once, for the
    prompt limit `max_prompt_tokens` (0: none), which must be that of the run's settings (`runner.run`)."""

    fitted: Callable[[str], fit.Fit | None]
    max_prompt_tokens: int

    def prepare(self, keys: Sequence[tuple[str, ...]]) -> None:
        """Fit the inputs of these users, so that a refusal comes before any request."""
        for (user,) in keys:
            self.fitted(user)


def profile_task(bench: Benchmark, dataset: str, split: str, *, max_users: int | None,
                 shard: tuple[int, int], users: str = "sample", max_prompt_tokens: int = 0,
                 count: Callable[..., int] | None = None) -> ProfileTask:
    """The sampled users of one shard (the n-th sampled user is in shard n modulo the shard count), in sampling
    order, each asked for a profile with `prompts.profiler_chat` of their profiler input (`bench.profiler_inputs`:
    from a link output, or a dataset directory that holds it).

    `users` "profiler_inputs": the users of the profiler inputs in file order, the first `max_users` of them,
    instead of the benchmark's sample (a dataset directory, which has no sampling order before its profiles).

    `max_prompt_tokens`: a prompt with more tokens has its input shortened (`text.fit`), counted by `count(chat,
    limit=None)` (`Backend.prompt_tokens` of the backend that runs it); its answer rows record that (`fitted`). Pass
    the settings' `max_prompt_tokens`: a run refuses a task with another limit."""
    check_shard(shard)
    index, shards = shard
    sampled = _profile_users(bench, dataset, split, max_users, users)
    if shards > len(sampled):
        raise InputError(f"{dataset}: {counted(shards, 'shard')} for {counted(len(sampled), 'user')}; the shard count "
                         f"n can be at most the number of sampled users ({len(sampled)})")
    shard_users = sampled[index::shards]
    inputs = bench.profiler_inputs(dataset, split)
    texts = dict(zip(inputs.index.tolist(), inputs.tolist()))
    if missing := sum(user not in texts for user in shard_users):  # counts only: ids may be a source's
        raise InputError(f"{dataset} ({split}): {counted(missing, 'sampled user')} without a profiler input: rebuild "
                         f"them with {layout.link_command('profiler-inputs', dataset, bench.linked)}")
    rows = {user: row for row, user in enumerate(inputs.index.tolist())}
    texts = {user: texts[user] for user in shard_users}
    fits: dict[str, fit.Fit | None] = {}

    def fitted(user: str) -> fit.Fit | None:
        if max_prompt_tokens and user not in fits:
            fits[user] = _fit(bench, dataset, split, rows[user], texts[user], max_prompt_tokens, count)
        return fits.get(user)

    def render(key: tuple[str, ...]) -> Chat:
        found = fitted(key[0])
        return prompts.profiler_chat(dataset, texts[key[0]] if found is None else found.text)

    def read(reply: Reply, settings: Settings, backend: Backend) -> tuple[dict, str | None]:
        row, reasoning = read_profile(reply, settings, backend)
        if (found := fitted(reply.key[0])) is not None:
            row["fitted"] = found.record()
        return row, reasoning

    return ProfileTask("profile", USER, "tags", [(user,) for user in shard_users], render, read, fitted,
                       max_prompt_tokens)


def _fit(bench: Benchmark, dataset: str, split: str, row: int, text: str, limit: int,
         count: Callable[..., int]) -> fit.Fit | None:
    """`fit.fit_input` of the profiler input in row `row` (from 0) of the split's table, counting the tokens of the
    whole chat; a refusal names the row (not the user: a dataset directory has the source's ids) and what to
    change."""
    if (tokens := count(prompts.profiler_chat(dataset, text), limit)) <= limit:  # maybe a cheap bound; else exact
        return None
    try:
        return fit.fit_input(layout.source_of(dataset), text, limit,
                             lambda found: count(prompts.profiler_chat(dataset, found)), tokens)
    except fit.TooLong as error:
        raise InputError(f"{dataset} ({split}), profiler input in row {row}: {error}: raise max_prompt_tokens (--set "
                         f"max_prompt_tokens={error.tokens}) if engine.max_model_len - sampling.max_tokens allows "
                         f"it, use a model with a longer context, or leave {dataset} out with --dataset") from None
    except IntegrityError:
        raise InputError(f"{dataset} ({split}): the prompt of the profiler input in row {row} exceeds "
                         f"max_prompt_tokens ({limit}), and the input does not split into its parts, so it cannot be "
                         "shortened: rebuild it with "
                         f"{layout.link_command('profiler-inputs', dataset, bench.linked)}") from None


def _profile_users(bench: Benchmark, dataset: str, split: str, max_users: int | None, users: str) -> list[str]:
    """The users a profile run asks for, in order (`profile_task`)."""
    if users == "sample":
        return bench.sample_users(dataset, split, max_users).tolist()
    if users != "profiler_inputs":
        raise InputError(f"users {users!r}: use sample or profiler_inputs")
    if max_users is not None:
        check_int(max_users, "max_users", minimum=1)
    found = bench.profiler_inputs(dataset, split).index.tolist()[:max_users]
    if not found:
        raise InputError(f"{dataset} ({split}) has no profiler inputs: write them first")
    return found


def read_profile(reply: Reply, settings: Settings, backend: Backend) -> tuple[dict, str | None]:
    """(answers.jsonl row without key and attempt, reasoning text) of a profile reply (`split_answer`).

    Its tags are the released rule (`parse.profile_tags`), only for a reply that stopped on its own; None when the
    answer has no list.
    """
    reasoning, answer = split_answer(reply, settings)
    tags = parse.profile_tags(answer) if reply.finish_reason == "stop" else None
    return {"tags": tags, "answer": answer, **usage(reply, answer, backend)}, reasoning


def profiles_path(root: Path, dataset: str, split: str) -> Path:
    """Where a profile set keeps the profiles of one dataset and split: <root>/<dataset>/profiles-<split>.parquet."""
    return Path(root) / dataset / f"profiles-{split}.parquet"


class ProfileSet:
    """Profiles to score with instead of the published ones: a profile run folder (`textprefbench profile --out`,
    once exported) or any folder of `<dataset>/profiles-<split>.parquet` with the columns user_id (unique),
    profile_text (non-empty), tags (lists of text) and writer_model (one value); other columns are left out, of the
    table and of its digest. Files are read once while they stay the same (`fileio.content_key`)."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise InputError(f"--profiles {self.root} is not a folder: pass the --out of `textprefbench profile`, or "
                             "a folder of <dataset>/profiles-<split>.parquet")
        self._read: dict[tuple[str, str], tuple[tuple | None, pa.Table, str]] = {}  # content key, table, digest

    def __repr__(self) -> str:
        return f"ProfileSet({str(self.root)!r})"

    def table(self, dataset: str, split: str) -> pd.DataFrame:
        """user_id, profile_text, tags, writer_model, in the file's row and column order."""
        arrow, _ = self._load(dataset, split)
        frame = arrow.drop_columns(["tags"]).to_pandas()
        frame.insert(arrow.column_names.index("tags"), "tags", arrow.column("tags").to_pylist())
        return frame

    def digest(self, dataset: str, split: str) -> str:
        """The table digest (`identity.table_digest`) of the profile columns: what a score run records as its
        profiles."""
        return self._load(dataset, split)[1]

    def writer_model(self, dataset: str, split: str) -> str:
        """The model that wrote the profiles."""
        return self._load(dataset, split)[0].column("writer_model")[0].as_py()

    def _load(self, dataset: str, split: str) -> tuple[pa.Table, str]:
        layout.check_split(split)
        path = profiles_path(self.root, dataset, split)
        try:
            stat = path.stat()
        except FileNotFoundError:
            raise InputError(self._missing(dataset, split)) from None
        version = fileio.content_key(path, stat)
        if version is None or (found := self._read.get((dataset, split))) is None or found[0] != version:
            try:
                arrow = layout.read_parquet(path).replace_schema_metadata(None)  # no index from pandas metadata
            except (OSError, ValueError) as error:
                raise InputError(f"{path} is not a Parquet table ({error}): export it again") from None
            arrow = layout.without_string_view(arrow)
            _check_profiles(arrow, path)
            arrow = arrow.select([name for name in arrow.column_names if name in COLUMNS])
            found = self._read[dataset, split] = version, arrow, identity.table_digest(arrow)
        return found[1], found[2]

    def _missing(self, dataset: str, split: str) -> str:
        path = profiles_path(self.root, dataset, split)
        if any((self.root / dataset / split).glob("part-*-of-*")):
            return (f"{self.root} has no {path.relative_to(self.root)} yet: finish the profile run (`textprefbench "
                    f"profile ... --out {self.root}` exports it once every user is settled)")
        return (f"{self.root} has no {path.relative_to(self.root)}: write profiles of {dataset} ({split}) with "
                f"`textprefbench profile --out {self.root}`, or pass the folder that holds them")


def check_users(own: ProfileSet, bench: Benchmark, dataset: str, split: str, *,
                allow_missing: bool = False) -> list[str]:
    """The users of the split (its published profiles table) without an own profile, in `user_order` order.

    InputError if `own` names a user outside the split, or, unless `allow_missing`, misses one. Tags and tuning need
    every user (`run --profiles` checks only the users it samples)."""
    frame = own.table(dataset, split)
    users = bench.user_order(dataset, split)
    known = set(users.tolist())
    if foreign := sum(user not in known for user in frame.user_id.tolist()):
        raise InputError(f"own profiles of {dataset} ({split}) in {own.root} name {counted(foreign, 'user')} "
                         "outside the split: write them against this benchmark")
    have = set(frame.user_id.tolist())
    missing = [user for user in users.tolist() if user not in have]
    if missing and not allow_missing:
        raise InputError(f"own profiles cover {len(users) - len(missing)} of {counted(len(users), 'user')} of "
                         f"{dataset} ({split}): profile them again with `textprefbench profile --split {split}` and "
                         "more --attempts (or a larger --set sampling.max_tokens) into a new --out, since a run keeps "
                         "its settings, or pass --allow-missing-profiles (those users get no tags)")
    return missing


def _check_profiles(arrow: pa.Table, path: Path) -> None:
    """InputError unless the table has the profile columns with valid values."""
    import pyarrow.compute as pc

    if missing := [name for name in COLUMNS if name not in arrow.column_names]:
        raise InputError(f"{path} lacks the column {', '.join(missing)}: a profiles table has "
                         f"{', '.join(COLUMNS)}")
    if not arrow.num_rows:
        raise InputError(f"{path} has no profiles")
    types = {name: arrow.schema.field(name).type for name in COLUMNS}
    for name in ("user_id", "profile_text", "writer_model"):
        if not layout.is_string_type(types[name]):
            raise InputError(f"{path}: {name} must be text, not {types[name]}")
    tags = types["tags"]
    if not (layout.is_list_type(tags) and layout.is_string_type(tags.value_type)):
        raise InputError(f"{path}: tags must be lists of text, not {tags}")
    users = arrow.column("user_id")
    if users.null_count or pc.count_distinct(users).as_py() != arrow.num_rows:
        raise InputError(f"{path}: every row needs its own user_id")
    text = arrow.column("profile_text")
    if text.null_count or pc.any(pc.equal(pc.utf8_trim_whitespace(text), "")).as_py():
        raise InputError(f"{path}: every profile_text must be non-empty")
    if arrow.column("tags").null_count or pc.list_flatten(arrow.column("tags")).null_count:
        raise InputError(f"{path}: tags must be lists of text, without missing values")
    _check_tag_rule(arrow.column("tags").to_pylist(), path)
    writers = pc.unique(arrow.column("writer_model")).to_pylist()
    if len(writers) != 1 or not writers[0] or not writers[0].strip():
        raise InputError(f"{path}: writer_model must name one model for every row")


def _check_tag_rule(lists: list[list[str]], path: Path) -> None:
    """InputError unless every tag list is as the released rule writes it (`parse.normalise_tag_list`: invisible and
    control characters removed, stripped, no empty tags or repeats); the published and exported profiles are."""
    bad = [row for row, tags in enumerate(lists) if parse.normalise_tag_list(tags) != tags]
    if bad:  # row positions only: tags may quote private text
        raise InputError(f"{path}: {len(bad)} of {len(lists)} tag lists do not follow the released tag rule (first: "
                         f"row {bad[0]}, from 0): write each list as `textprefbench.text.parse.normalise_tag_list` "
                         "gives it")


def export(out: Path, dataset: str, split: str, *, bench: Benchmark) -> Path:
    """Write the profiles of a complete profile run under `out`: `<out>/<dataset>/profiles-<split>.parquet` and
    `profiles-<split>.json` next to it; returns the Parquet path.

    One row per sampled user with a profile, in sampling order: profile_text = `parse.clean_profile_text` of the
    answer without leading and trailing white space (the released rule; a reasoning writer's answer starts with the
    blank lines after its marker), tags, writer_model = the run's model. Users without a profile after all attempts
    get no row (counted as n_failed in the JSON, with the settings, the writer's weights commit for vLLM writers,
    the prompt and profiler-input digests, n_users, the package version, and n_fitted and `fitted`: the token counts
    of the users whose profiler inputs were shortened, in sampling order). Incomplete while a shard has not started
    or a user has attempts left; InputError if the run sampled its users from other benchmark files than `bench`,
    or if no user got a profile, or if `out` or the two files would land in the benchmark or its link output (also
    through a link in `out`), or in a clone of the repository and not ignored by git (`link.tables.check_locations`).
    The table is checked as ProfileSet checks it before it is written.
    """
    from textprefbench.link.tables import check_locations
    from textprefbench.llm.results import checked_inputs, load_parts, recorded_commit, run_sessions

    out, folder = Path(out), Path(out) / dataset / split
    path = profiles_path(out, dataset, split)
    check_locations(bench, out, flag="the run folder", files=[path, path.with_suffix(".json")])
    runs = load_parts(folder, bench=bench)
    run = next(iter(runs.values()))
    if run.get("task", "score") != "profile":
        raise InputError(f"{folder} holds a {run.get('task', 'score')} run: export takes profile runs")
    inputs = checked_inputs(bench, out, dataset, split, run, USER_INPUTS)
    sampled = bench.sample_users(dataset, split, run.get("max_users")).tolist()
    frame = profile_frame(runs, sampled, folder)
    arrow = layout.to_arrow(frame, "profiles", where=str(path))
    _check_profiles(arrow, path)
    write_table_private(arrow, path, within=out)
    fitted = _fitted(runs, sampled)
    write_json_atomic(path.with_suffix(".json"), {
        "writer_model": frame.writer_model.iloc[0], "model_commit": recorded_commit(run_sessions(runs)),
        "dataset": dataset, "split": split, "max_users": run.get("max_users"),
        "settings": {key: run[key] for key in SETTINGS if key in run}, "prompt": inputs.get("prompt"),
        "profiler_inputs": inputs.get("profiler_inputs"), "n_users": len(sampled),
        "n_failed": len(sampled) - len(frame), "n_fitted": len(fitted), "fitted": fitted,
        "version": __version__})
    return path


def _fitted(runs: Mapping[Path, dict], users: Sequence[str]) -> dict[str, dict]:
    """{user: the `fitted` record of their answer rows} of the users whose profiler inputs were shortened."""
    found = {row["user_id"]: row["fitted"] for part in runs for row in iter_jsonl(Path(part) / ANSWERS)
             if "fitted" in row}
    return {user: found[user] for user in users if user in found}


def profile_frame(runs: Mapping[Path, dict], users: Sequence[str], where: Path, *,
                  command: str = "`textprefbench profile`") -> pd.DataFrame:
    """The profiles table of a complete profile run (`runs`: its shards' run.json by folder) for `users`, in that
    order: one row per user with a profile (`export` describes the columns). Incomplete while a user has attempts
    left (rerun `command`); InputError for answers of other users, or if no user got a profile (profile again into
    a new run folder)."""
    from textprefbench.llm.results import model_id, run_sessions

    run = next(iter(runs.values()))
    attempts = Attempts(run["attempts"], USER, "tags")
    profiles: dict[str, tuple[str, list[str]]] = {}
    answered = stopped = False  # whether some reply reached the answer part / stopped on its own
    for part in runs:
        for row in iter_jsonl(Path(part) / ANSWERS):
            attempts.add(row)
            answered |= row.get("answer") is not None
            stopped |= row.get("finish_reason") == "stop"
            if row["tags"] is not None:
                profiles[row["user_id"]] = row["answer"], row["tags"]
    if foreign := len(attempts.tries.keys() - {(user,) for user in users}):
        raise InputError(f"{where} has answers for {counted(foreign, 'user')} outside the run's sample")
    if waiting := sum(attempts.open((user,)) for user in users):
        raise Incomplete(f"incomplete: {waiting} of {counted(len(users), 'user')} still need a profile; rerun "
                         f"{command} to finish")
    found = [user for user in users if user in profiles]
    if not found and stopped and not answered and (marker := run.get("answer_after")):
        raise InputError(f"{where}: no reply contains answer_after {marker!r}: set answer_after for this model, "
                         "and profile again into a new run folder")
    if not found:
        raise InputError(f"{where}: no profile for any of {counted(len(users), 'user')} (every reply lacked a tag "
                         "list or was cut or refused): check the writer's settings, or profile again with more "
                         "--attempts into a new run folder")
    return _frame(found, [profiles[user] for user in found], model_id(run, run_sessions(runs)))


def _frame(users: list[str], found: list[tuple[str, list[str]]], writer: str) -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame({"user_id": pd.Series(users, dtype=object),
                         "profile_text": pd.Series([parse.clean_profile_text(answer.strip(), tags).strip()
                                                    for answer, tags in found], dtype=object),
                         "tags": pd.Series([list(tags) for _, tags in found], dtype=object),
                         "writer_model": pd.Series([writer] * len(users), dtype=object)})
