"""Collect the saved answers of a score run, compute the benchmark's metrics, export predictions and leaderboard rows.

Stored scores are final: evaluation never parses a reply again. A pair without a score after all its attempts
counts as UNSCORED (0.5); a pair with attempts left makes its dataset incomplete, never silently 0.5.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from textprefbench import identity
from textprefbench.errors import Incomplete, InputError, counted
from textprefbench.fileio import iter_jsonl, write_json_atomic, write_private
from textprefbench.llm.settings import HUB_ID
from textprefbench.llm.store import ANSWERS, REASONING, Attempts, load_runs
from textprefbench.metrics import DEFAULT_METRICS, TieMode, summarise

if TYPE_CHECKING:
    from textprefbench.data import Benchmark

UNSCORED = 0.5  # the benchmark's neutral score for a pair that never got one
PAIR = ["user_id", "item_id"]
COLUMNS = [*PAIR, "attempt", "shard", "score", "finish_reason", "prompt_tokens", "output_tokens", "reasoning_tokens"]
COUNTS = ("n_pairs", "unscored_pairs", "requests", "truncated_requests", "mean_output_tokens")
LABELS = {"auc": "AUC", "mrr": "MRR", "ndcg": "NDCG", "precision": "P", "recall": "R"}
ITEM_TEXT = {"public descriptions": "Hub descriptions derived from tags and TF-IDF terms, without community reviews.",
             "linked text and reviews": "Original item descriptions and up to five community reviews (--linked)."}
LEADERBOARD_METRICS = ("n_users", "auc", "ndcg@10", "mrr")
# The sampling parameters a leaderboard row keeps, read from the repr of the effective SamplingParams.
_SAMPLING = re.compile(r"\b(temperature|top_p|top_k|min_p|presence_penalty|max_tokens)=([^,)\s]*)")
_INTEGER = re.compile(r"-?\d+")
_NUMBER = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SNAPSHOT = re.compile(r"(?:^|/)models--[^/]+/snapshots/([0-9a-f]{7,64})/?")  # a folder of the Hugging Face cache
PROVIDER_DEFAULT = "the provider's default (none sent)"  # `reasoning` of an API run that sent no reasoning field


def load_parts(folder: Path, *, bench: Benchmark | None = None) -> dict[Path, dict]:
    """{shard folder: its run.json} of the folder <out>/<dataset>/<split>, once every shard has started.

    `bench` lets shards of prefs-bench and of this package be compared by their inputs (`store.load_runs`); without
    it, a dataset with a prefs-bench shard needs one benchmark manifest in all its shards.
    """
    folder = Path(folder)
    runs = {part: run for part, run in load_runs(folder.parents[1], folder.name, bench=bench).items()
            if part.parent == folder}
    if not runs:
        raise Incomplete("not started")
    count = int(next(iter(runs.values()))["shard"].partition("/")[2])
    shards = {run["shard"] for run in runs.values()}
    if missing := [shard for shard in (f"{n}/{count}" for n in range(count)) if shard not in shards]:
        raise Incomplete(f"incomplete: shard {', '.join(missing)} not started")
    return runs


def load_answers(folder: Path, *, bench: Benchmark | None = None) -> tuple[pd.DataFrame, int]:
    """(every saved request of the folder <out>/<dataset>/<split> with its shard, attempts allowed per pair).
    Columns COLUMNS; rows in shard, then file order. Refuses rows that one run cannot have written. `bench`: as
    for `load_parts`."""
    runs = load_parts(folder, bench=bench)
    allowed = next(iter(runs.values()))["attempts"]
    attempts, rows = Attempts(allowed), []
    for part, run in runs.items():
        shard = int(run["shard"].partition("/")[0])
        for row in iter_jsonl(part / ANSWERS):
            attempts.add(row)
            rows.append((row["user_id"], row["item_id"], row["attempt"], shard, row["score"], row.get("finish_reason"),
                         row.get("prompt_tokens"), row.get("output_tokens"), row.get("reasoning_tokens")))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["score"] = frame["score"].astype(float)
    return frame, allowed


def check_pairs(bench: Benchmark, folder: Path, answers: pd.DataFrame, run: dict) -> None:
    """Refuse answers for pairs that their shard was not asked for (with the run's max_users); `run`: the run.json
    of one of the folder's shards."""
    folder = Path(folder)
    count = int(run["shard"].partition("/")[2])
    asked = bench.pairs(folder.parent.name, folder.name, max_users=run.get("max_users"), shards=count)
    if foreign := len(answers) - len(answers[[*PAIR, "shard"]].merge(asked, on=[*PAIR, "shard"])):
        raise InputError(f"{folder}: {foreign} answers are for pairs outside their shard, the run's --max-users or "
                         "the benchmark")


def final_scores(candidates: pd.DataFrame, answers: pd.DataFrame, attempts: int) -> pd.Series:
    """One score per candidate row, in order; NaN where all `attempts` requests failed to give one. Incomplete
    while some pair has attempts left."""
    scored = answers.dropna(subset=["score"])
    tries = answers.groupby(PAIR, sort=False).size().rename("tries").reset_index()
    pairs = candidates[PAIR].merge(scored[[*PAIR, "score"]], on=PAIR, how="left").merge(tries, on=PAIR, how="left")
    unfinished = int((pairs.score.isna() & ~(pairs.tries >= attempts)).sum())
    if unfinished:
        raise Incomplete(f"incomplete: {unfinished} of {counted(len(candidates), 'pair')} still need an answer")
    return pairs.score.astype(float)


def checked_inputs(bench: Benchmark, out: Path, dataset: str, split: str, run: dict,
                   names: Sequence[str]) -> dict:
    """The run's resolved inputs; InputError unless `names` equal the current download's (user_order only where the
    run used it, `identity.uses_user_order`)."""
    inputs = identity.resolve_inputs(run, bench)
    ordered = identity.saved_uses_user_order(run, inputs)
    current = {name: None if name == "user_order" and not ordered
               else bench.input_digest(dataset, name, split) for name in names}
    if differ := identity.differing(inputs, current, names):
        raise InputError(f"{out} was run with another version of the benchmark than --data ({', '.join(differ)} of "
                         f"{dataset} differ); use the same copy")
    return inputs


def _dataset(bench: Benchmark, out: Path, split: str, dataset: str, run: dict, max_users: int | None, ties: TieMode,
             names: Sequence[str]) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.Series]:
    """(result row, requests of the evaluated pairs, candidates, final scores) of one complete dataset."""
    folder = out / dataset / split
    if run.get("task", "score") != "score":
        raise InputError(f"{folder} holds a {run['task']} run: evaluate takes score runs")
    answers, attempts = load_answers(folder, bench=bench)
    run_users = run.get("max_users")
    if max_users is None:
        max_users = run_users
    elif run_users is not None and max_users > run_users:
        raise InputError(f"{out} scored {counted(run_users, 'user')} of {dataset}: use --max-users {run_users} or "
                         "fewer")
    # the order of the users decides a sample only: that of the run, or of fewer users of a full run
    checked_inputs(bench, out, dataset, split, run,
                   [name for name in identity.PAIR_INPUTS if max_users is not None or name != "public_users"])
    check_pairs(bench, folder, answers, run)
    candidates = bench.candidates(dataset, split, max_users=max_users)
    scores = final_scores(candidates, answers, attempts)
    used = answers.merge(candidates[PAIR], on=PAIR)
    tokens = used.output_tokens.dropna()
    row = {**summarise(candidates, scores.fillna(UNSCORED).to_numpy(), metrics=names, ties=ties),
           "n_pairs": len(candidates), "unscored_pairs": int(scores.isna().sum()), "requests": len(used),
           "truncated_requests": int((used.finish_reason == "length").sum()),
           "mean_output_tokens": round(float(tokens.mean()), 1) if len(tokens) else None}
    return row, used, candidates, scores


def evaluate(bench: Benchmark, out: Path, split: str, datasets: Sequence[str], *, max_users: int | None = None,
             ties: TieMode = "average", metrics: Sequence[str] = DEFAULT_METRICS,
             export: Path | None = None) -> dict:
    """{dataset: metrics and counts} of the complete datasets under `out`, in the order of `datasets`.

    `max_users` defaults to the run's; a smaller number evaluates the first users of the run's sample. The run's
    candidates and sampling order (`identity.PAIR_INPUTS`; for a sample, also the users in that order) must equal
    the download's. Prints why a dataset is left out; raises InputError for answers that one run cannot have
    written. `export`: also writes the scores used, `<export>/<dataset>.parquet` (user_id, item_id, score; candidate
    order); they name users, so `export` is checked before anything is read (`link.tables.check_locations`), as each
    file is (`fileio.check_private`).
    """
    out = Path(out)
    if export is not None:
        from textprefbench.link.tables import check_locations

        check_locations(bench, export, flag="export")
    runs = _first_runs(load_runs(out, split, bench=bench))
    results = {}
    for dataset in datasets:
        if dataset not in runs:
            print(f"{dataset}: not started")
            continue
        try:
            row, _, candidates, scores = _dataset(bench, out, split, dataset, runs[dataset], max_users, ties, metrics)
        except Incomplete as reason:
            print(f"{dataset}: {reason}")
            continue
        results[dataset] = row
        if export is not None:  # through a temporary file: a failed write keeps the file that was there
            frame = candidates[PAIR].assign(score=scores.fillna(UNSCORED).to_numpy())
            write_private(Path(export) / f"{dataset}.parquet", lambda path: frame.to_parquet(path, index=False),
                          within=export)
    return results


def _first_runs(runs: Mapping[Path, dict]) -> dict[str, dict]:
    """{dataset: the run.json of its first shard} of `store.load_runs`' result."""
    first: dict[str, dict] = {}
    for run in runs.values():
        first.setdefault(run["dataset"], run)
    return first


def run_sessions(runs: Mapping[Path, dict]) -> list[dict]:
    """Every session of the shards `runs`, in order."""
    return [session for found in runs.values() for session in found["sessions"]]


def recorded_commit(sessions: Sequence[dict]) -> str | None:
    """The model_commit of the first session that recorded one."""
    return next((session["model_commit"] for session in sessions if session.get("model_commit")), None)


def _label(name: str) -> str:
    """The column title of a metric: AUC, MRR, NDCG@10, P@10, R@10."""
    kind, at, k = name.partition("@")
    return LABELS.get(kind, kind) + at + k


def show(results: dict, total: int, *, run_columns: bool = True) -> str:
    """A Markdown table, with the mean over datasets when there are several; `total` datasets were asked for.
    `run_columns`: also the unscored pairs and output tokens of a run."""
    first: dict = next(iter(results.values()), {})
    names = [name for name in first if isinstance(first[name], dict) and "mean" in first[name]]
    names.sort(key=lambda name: not name.startswith("ndcg@"))  # NDCG first, as on the leaderboard (stable sort)
    head, rule, blank = (" Unscored | Output tokens |", "---:|---:|", " | |") if run_columns else ("", "", "")
    lines = ["| Dataset | Users | " + " | ".join(map(_label, names)) + " |" + head,
             "|---|---:|" + "---:|" * len(names) + rule]
    for dataset, row in results.items():
        values = " | ".join(f"{row[name]['mean']:.4f}" for name in names)
        if run_columns:
            tokens = "" if row.get("mean_output_tokens") is None else f"{row['mean_output_tokens']:.0f}"
            values += f" | {row['unscored_pairs']} | {tokens}"
        lines.append(f"| {dataset} | {row['n_users']} | {values} |")
    if len(results) > 1:
        means = " | ".join(f"{sum(row[name]['mean'] for row in results.values()) / len(results):.4f}"
                           for name in names)
        label = f"Mean of {total}" if len(results) == total else f"Partial mean, {len(results)} of {total}"
        lines.append(f"| {label} | | {means} |" + blank)
    return "\n".join(lines)


def save(results: dict, path: Path) -> None:
    """Write `results` as JSON (indent 1), through a temporary file: a failed write keeps the file that was there."""
    write_json_atomic(path, results)


def model_id(run: dict, sessions: Sequence[dict]) -> str:
    """The model as the leaderboard names it: for an API run, the model it was run with (`model`, which a caller
    routing it, such as through a gateway, may have sent as another LiteLLM id); else the Hub id it was loaded by,
    else the folder name with its first "--" as "/" (folders of the Hugging Face cache and local copies are named
    org--name).

    A model_path of the form org/name is a Hub id when the engine recorded a Hub commit for it, or when no such
    folder exists here (a relative folder such as checkpoints/model is not an id).
    """
    if run.get("backend") == "api":
        return run["model"]
    path = sessions[0].get("model_path")
    if (isinstance(path, str) and HUB_ID.fullmatch(path) and not path.startswith(".")
            and (any(session.get("model_commit") for session in sessions) or not Path(path).exists())):
        return path
    return run["model"].removeprefix("models--").replace("--", "/", 1)


def _revision(out: Path, sessions: Sequence[dict], revision: str | None) -> str | None:
    """The commit of the weights: `revision`, else the one the engine recorded, else the snapshot folder's."""
    commit = recorded_commit(sessions)
    if commit is None:
        paths = [session.get("model_path") for session in sessions if isinstance(session.get("model_path"), str)]
        commit = next((found[1] for path in paths if (found := _SNAPSHOT.search(path))), None)
    if revision is not None and commit is not None and revision != commit:
        raise InputError(f"{out} was run on model revision {commit}, not {revision}")
    return revision or commit


def _int_sum(values: pd.Series) -> int:
    return int(values.dropna().astype(np.int64).sum())


def _sampling(run: dict, sessions: Sequence[dict], api: bool) -> tuple[dict, dict | str, int | None]:
    """(sampling, reasoning, seed) of a leaderboard row: of the request fields for an API run, else of the effective
    SamplingParams and the chat template's arguments."""
    if api:
        request = dict(run.get("request", {}))
        reasoning = {key: request.pop(key) for key in list(request) if "reasoning" in key}
        return request, reasoning or PROVIDER_DEFAULT, request.pop("seed", None)
    effective = next((session["sampling"] for session in sessions if session.get("sampling")), "")
    return _sampling_values(effective), run.get("template", {}), sessions[0].get("seed")


def _sampling_values(effective: str) -> dict:
    """The leaderboard's sampling fields of a SamplingParams repr: integers and decimals (1e-05 and -1 included);
    a field set to None is left out, any other value too, with a warning."""
    found: dict[str, int | float] = {}
    for name, value in _SAMPLING.findall(effective):
        if _INTEGER.fullmatch(value):
            found[name] = int(value)
        elif _NUMBER.fullmatch(value):
            found[name] = float(value)
        elif value != "None":
            print(f"textprefbench: warning: sampling {name}={value} is not a number: the row leaves it out",
                  file=sys.stderr, flush=True)
    return found


def _optional(bench: Benchmark, runs: dict[Path, dict], first: dict[str, dict], names: Sequence[str],
              api: bool) -> dict:
    """The settings a leaderboard row has only for some runs: retry_request, profiles (the writer of each dataset's
    own profiles, by dataset if they differ), model_returned. `first`: a run of each dataset, `names` in row order."""
    found, run = {}, first[names[0]]
    if run.get("retry_request"):
        found["retry_request"] = run["retry_request"]
    if run.get("profiles", "benchmark") == "own":
        writers = {name: str(identity.resolve_inputs(first[name], bench).get("profiles_writer")) for name in names}
        if len(set(writers.values())) == 1:
            found["profiles"] = "own, written by " + writers[names[0]]
        else:
            found["profiles"] = "own, written by " + ", ".join(f"{writer} ({name})" for name, writer in writers.items())
    if api:
        returned = {row["model"] for part in runs for row in iter_jsonl(part / REASONING) if row.get("model")}
        if returned:
            found["model_returned"] = sorted(returned)
    return found


def leaderboard_entry(bench: Benchmark, out: Path, split: str = "test", *, revision: str | None = None) -> dict:
    """A row of reference_results.json for a complete run: {"settings": {...}, "results": {dataset: {split:
    {n_users, auc, ndcg@10, mrr}}}}. Every dataset under `out` must be complete (else Incomplete).

    `revision`: the commit of the model's weights, for a vLLM run on a local folder, where the engine records none
    (a folder of the Hugging Face cache names its own). Without one, the row has no revision and a warning says so.
    """
    out = Path(out)
    runs = load_runs(out, split, bench=bench)
    if not runs:
        raise Incomplete(f"{out} holds no run of the {split} split")
    first = _first_runs(runs)
    names = [name for name in bench.datasets if name in first] + sorted(set(first) - set(bench.datasets))
    rows, used = {}, []
    for dataset in names:
        try:
            rows[dataset], requests, _, _ = _dataset(bench, out, split, dataset, first[dataset], None, "average",
                                                     DEFAULT_METRICS)
        except Incomplete as reason:
            raise Incomplete(f"{dataset}: {reason}; finish the run first") from None
        used.append(requests)
    requests = pd.concat(used, ignore_index=True)
    run = first[names[0]]
    sessions = run_sessions(runs)
    api = run.get("backend", "vllm") != "vllm"
    sampling, reasoning, seed = _sampling(run, sessions, api)
    settings = {"attempts": run["attempts"], "item_text": ITEM_TEXT.get(run.get("items", "public descriptions")),
                "labels": "none: zero-shot, nothing fitted", "model": model_id(run, sessions),
                "n_pairs": {name: row["n_pairs"] for name, row in rows.items()}, "reasoning": reasoning,
                "sampling": sampling, "seed": seed, "split": split,
                "tokens": {"input": _int_sum(requests.prompt_tokens), "output": _int_sum(requests.output_tokens),
                           "reasoning": _int_sum(requests.reasoning_tokens)},
                "users": f"all {split} users" if run.get("max_users") is None else run["max_users"],
                **{name: sum(row[name] for row in rows.values())
                   for name in ("requests", "truncated_requests", "unscored_pairs")}}
    if commit := _revision(out, sessions, revision):
        settings["revision"] = commit
    elif not api:
        print(f"textprefbench: warning: {out} records no revision of the model (model_commit): the row has none; "
              "give the commit of the weights as revision", file=sys.stderr, flush=True)
    settings |= _optional(bench, runs, first, names, api)
    return {"results": {name: {split: {key: row[key] for key in LEADERBOARD_METRICS}} for name, row in rows.items()},
            "settings": dict(sorted(settings.items()))}
