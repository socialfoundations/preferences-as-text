"""Option groups, argument types and result tables shared by the commands."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench.datasets import SPLITS
from textprefbench.errors import InputError
from textprefbench.llm import settings as llm_settings
from textprefbench.llm.api import API_KEY_ENV

if TYPE_CHECKING:
    from textprefbench.baselines import Scored

LABELS = {"auc": "AUC", "ndcg@10": "NDCG@10", "mrr": "MRR", "recall@10": "Recall@10"}


def shard(text: str) -> tuple[int, int]:
    """`i/n` with 0 <= i < n."""
    index, _, count = text.partition("/")
    if not (index.isdecimal() and count.isdecimal() and int(index) < int(count)):
        raise argparse.ArgumentTypeError("use i/n with 0 <= i < n, e.g. 0/4")
    return int(index), int(count)


def positive(text: str) -> int:
    """An integer >= 1."""
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return int(text)


def run_folder(text: str) -> tuple[str, Path]:
    """`KEY=DIR`: a run folder and the method key to score it as (--runs)."""
    key, equals, folder = text.partition("=")
    if not equals or not key or not folder:
        raise argparse.ArgumentTypeError("use KEY=DIR, e.g. text_mymodel=runs/mymodel")
    return key, Path(folder)


def runs(pairs: list[tuple[str, Path]]) -> dict[str, Path]:
    """The --runs pairs as a dict; InputError if a key is repeated."""
    found = dict(pairs)
    if len(found) < len(pairs):
        raise InputError("--runs names a key twice: give each run its own key")
    return found


def metric_tables(rows: Sequence[Scored], names: Sequence[str], metrics: Sequence[str], title: Callable[[str], str],
                  label: Callable[[str], str], cell: Callable[[Scored, str], str]) -> tuple[list[str], bool]:
    """(one Markdown table per metric: methods by the datasets of `names` that have rows, cells `cell(row, metric)`;
    whether a mean is over fewer users than the most of its column, which its cell then says as "(N users)")."""
    columns = [name for name in names if any(row.dataset == name for row in rows)]
    found = {(row.method, row.dataset): row for row in rows}
    most = {name: max(row.result["n_users"] for row in found.values() if row.dataset == name) for name in columns}

    def text(row: Scored | None, metric: str) -> str:
        if row is None:
            return ""
        users = f" ({row.result['n_users']} users)" if row.result["n_users"] < most[row.dataset] else ""
        return cell(row, metric) + users

    blocks = []
    for metric in metrics:
        lines = [title(metric), "| Method | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
        for key in dict.fromkeys(row.method for row in rows):
            lines.append(f"| {label(key)} | " + " | ".join(text(found.get((key, name)), metric) for name in columns)
                         + " |")
        blocks.append("\n".join(lines))
    return blocks, any(row.result["n_users"] < most[row.dataset] for row in found.values())


def key_value(text: str) -> str:
    """`KEY=VALUE` with a dotted KEY such as `sampling.max_tokens`; returned unchanged (settings parse the value)."""
    key, equals, _ = text.partition("=")
    if not equals or not llm_settings.KEY.fullmatch(key):
        raise argparse.ArgumentTypeError("use KEY=VALUE, e.g. sampling.max_tokens=8192")
    return text


def add_data(parser: argparse.ArgumentParser, *, folder: bool = True) -> argparse._ArgumentGroup:
    """--data (with `folder`), --revision, --offline."""
    group = parser.add_argument_group("data")
    if folder:
        group.add_argument("--data", type=Path, metavar="PATH",
                           help="benchmark download or dataset directory (default: $TEXTPREFBENCH_DATA, else the "
                                "Hugging Face cache, else download)")
    group.add_argument("--revision", metavar="REV",
                       help="benchmark revision on the Hugging Face Hub (default: the tested one; with a folder, the "
                            "folder's)")
    group.add_argument("--offline", action="store_true", help="never use the network (also: HF_HUB_OFFLINE=1)")
    return group


def add_select(parser: argparse.ArgumentParser, *, max_users: int | None = None) -> argparse._ArgumentGroup:
    """--dataset, --split, --max-users."""
    group = parser.add_argument_group("select")
    group.add_argument("--dataset", action="append", metavar="NAME",
                       help="dataset to use; repeat for several (default: all present)")
    group.add_argument("--split", choices=SPLITS, default="test", help="split of users (default: test)")
    group.add_argument("--max-users", type=positive, default=max_users, metavar="N",
                       help="users per dataset, in the benchmark's sampling order (default: "
                            f"{max_users or 'all'}; the first 100 sampled test users are the leaderboard's GPT-6 rows)")
    return group


def add_inputs(parser: argparse.ArgumentParser, *, profiler: bool = False) -> None:
    """--linked and --profiles; with `profiler` (the inputs of `profile`), only --linked, required."""
    group = parser.add_argument_group("inputs")
    if profiler:
        group.add_argument("--linked", type=Path, metavar="DIR", required=True,
                           help="output of `textprefbench link profiler-inputs` (or rebuild), or the --data dataset "
                                "directory: the users' profiler inputs")
        return
    group.add_argument("--linked", type=Path, metavar="DIR",
                       help="output of `textprefbench link`, or the --data dataset directory: the items' original "
                            "text with up to five reviews")
    group.add_argument("--profiles", type=Path, metavar="DIR",
                       help="own profiles: a `textprefbench profile` folder, or a folder of "
                            "<dataset>/profiles-<split>.parquet")


def add_settings(group: argparse._ArgumentGroup) -> None:
    """--backend, --model, --settings, --set."""
    group.add_argument("--backend", choices=llm_settings.BACKENDS, default="vllm",
                       help="vllm (local GPUs), api (a Chat Completions endpoint) or stub (offline test replies)")
    group.add_argument("--model", metavar="ID", help="Hugging Face id or local folder (vllm); openai/<name> (OpenAI, "
                       "or any OpenAI-compatible server with --base-url) or azure/<deployment> (api)")
    group.add_argument("--settings", type=Path, metavar="FILE",
                       help="settings file (default: the package's file that fits the model name)")
    group.add_argument("--set", action="append", default=[], type=key_value, metavar="KEY=VALUE", dest="overrides",
                       help="override one setting, e.g. --set sampling.max_tokens=8192; repeat for several")


BACKEND_DEFAULTS = {"seed": 0, "max_rpm": 500, "max_tpm": 2_000_000, "workers": 16, "timeout": 600}  # set once checked


def add_backend(parser: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """The backend and its options (vllm, api, stub). The default `backend_options`: {backend: the Actions of the
    options that only it reads}, all None (or False) unless given; BACKEND_DEFAULTS are set once checked."""
    group = parser.add_argument_group("backend")
    add_settings(group)
    group.add_argument("--attempts", type=positive, default=5, metavar="N",
                       help="most requests per key without a valid answer (default: 5)")
    group.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                       help="work only on every n-th user, from the i-th (default: 0/1)")
    group.add_argument("--steal-lock", action="store_true",
                       help="take over a shard whose lock names a job that is gone")
    vllm, api = parser.add_argument_group("vllm backend"), parser.add_argument_group("api backend")
    only = {  # the options that only one backend reads
        "vllm": [vllm.add_argument("--gpus", type=positive, metavar="N",
                                   help="GPUs to split the model over (default: all visible)"),
                 vllm.add_argument("--seed", type=int, metavar="N",
                                   help="seed of the vLLM engine (default: 0)"),
                 vllm.add_argument("--trust-remote-code", action="store_true",
                                   help="let the model's repository run its own Python code on this machine")],
        "api": [api.add_argument("--base-url", metavar="URL",
                                 help="OpenAI-compatible endpoint (https, or http on localhost)"),
                api.add_argument("--api-key-env", metavar="NAME",
                                 help=f"environment variable holding the API key (default: {API_KEY_ENV})"),
                api.add_argument("--max-rpm", type=positive, metavar="N",
                                 help="requests per minute (default: 500)"),
                api.add_argument("--max-tpm", type=positive, metavar="N",
                                 help="tokens per minute (default: 2,000,000)"),
                api.add_argument("--workers", type=positive, metavar="N",
                                 help="requests in flight at once (default: 16)"),
                api.add_argument("--timeout", type=positive, metavar="S",
                                 help="seconds before one request counts as failed (default: 600)"),
                api.add_argument("--max-requests", type=positive, metavar="N", help="stop after this many requests"),
                api.add_argument("--yes", action="store_true",
                                 help="send API requests without asking (needed when stdin is not a terminal)")]}
    parser.set_defaults(backend_options=only)
    return group
