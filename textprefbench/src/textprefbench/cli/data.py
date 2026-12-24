"""Commands `download` and `preview`, and the helpers the other command modules share: opening the benchmark,
choosing datasets, and refusing outputs inside the download."""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import fileio
from textprefbench.cli import _common
from textprefbench.errors import InputError

if TYPE_CHECKING:
    from textprefbench.data import Benchmark
    from textprefbench.llm.backends import Chat
    from textprefbench.llm.tasks import Task

PARTS = ("core", "baselines", "linking")  # the parts of `download --include`, in hub.PARTS order
TYPO_CUTOFF = 0.9  # `preview --template` takes a name this close to a benchmark dataset's for a typo


def configure(command: str, parser: argparse.ArgumentParser) -> None:
    """Add the arguments of `command` and set its `handler`."""
    _common.add_data(parser, folder=command != "download")  # download: --local-dir
    if command == "download":
        parser.add_argument("--include", action="append", choices=(*PARTS, "all"), metavar="PART",
                            help="part to fetch: core (the tables, ~66 MB), baselines (ALS weights and prediction "
                                 "files, ~285 MB), linking (keys and source lists, ~28 MB) or all; repeat for several "
                                 "(default: core)")
        parser.add_argument("--local-dir", type=Path, metavar="DIR",
                            help="download into this folder instead of the Hugging Face cache")
        parser.set_defaults(handler=download)
        return
    _common.add_select(parser, max_users=1)
    _common.add_inputs(parser)
    parser.add_argument("--profiler", action="store_true",
                        help="show the chat that asks for a profile (reads the profiler inputs of --linked)")
    parser.add_argument("--template", action="store_true",
                        help="show the prompts with placeholders instead of data (reads no data)")
    group = parser.add_argument_group("profiler", "with --profiler: the settings of `profile`, whose prompt "
                                      "limit (max_prompt_tokens) may shorten the profiler input")
    _common.add_settings(group)
    group.add_argument("--trust-remote-code", action="store_true",
                       help="let the model's repository run its own Python code (vllm: its tokenizer)")
    parser.set_defaults(handler=preview)


# --- shared helpers --------------------------------------------------------------------------------------------


def offline(args: argparse.Namespace) -> bool | None:
    """True with --offline, else None (then $HF_HUB_OFFLINE decides).

    --offline also sets HF_HUB_OFFLINE for the rest of the process: huggingface_hub reads only that setting before
    its own requests (it fetches a list of agents to name in its request headers, even for files it reads from
    disk)."""
    if not args.offline:
        return None
    os.environ["HF_HUB_OFFLINE"] = "1"
    if (constants := sys.modules.get("huggingface_hub.constants")) is not None:  # imported before: read at import
        constants.HF_HUB_OFFLINE = True
    return True


def refuse_offline(args: argparse.Namespace, needs: str) -> None:
    """InputError if --offline or $HF_HUB_OFFLINE is set: the command `needs` the network."""
    from textprefbench import hub

    if args.offline:
        raise InputError(f"{needs} over the network: leave out --offline")
    if hub.is_offline():
        raise InputError(f"{needs} over the network, and HF_HUB_OFFLINE is set: unset it for this command")


def open_benchmark(args: argparse.Namespace, *, linked: Path | None = None) -> Benchmark:
    """The benchmark of the data options (--data, --revision, --offline), with the link output `linked`."""
    from textprefbench.data import Benchmark

    return Benchmark.open(args.data, revision=args.revision, linked=linked, offline=offline(args))


def select(names: Sequence[str] | None, present: Sequence[str], where: object) -> list[str]:
    """`names` without repeats, in the order given (all of `present` if none); InputError with close matches for a
    name not in `present`."""
    if not names:
        return list(present)
    chosen = list(dict.fromkeys(names))
    for name in chosen:
        if name not in present:
            close = difflib.get_close_matches(name, present, n=3)
            hint = f"did you mean {', '.join(close)}?" if close else f"present: {', '.join(present) or 'none'}"
            raise InputError(f"{where} has no dataset {name!r}: {hint}")
    return chosen


def datasets(bench: Benchmark, names: Sequence[str] | None) -> list[str]:
    """The --dataset names of a command (default: every dataset of the download, in benchmark order), checked."""
    return select(names, bench.datasets, bench.root)


def outside(bench: Benchmark, path: Path, flag: str, *, linked: Path | None = None) -> Path:
    """`path`, refused if it is inside a `link.tables.protected` folder (`linked`: the link output, default
    `bench.linked`) or holds the download. Outputs with private text are checked by `link.tables.check_locations`."""
    from textprefbench.link.tables import protected

    resolved, root = fileio.resolved(path, flag), bench.root.resolve()
    for place, what in protected(bench, linked):
        if resolved.is_relative_to(place):
            raise InputError(f"{flag} {path} is inside {what}: write it elsewhere")
    if root.is_relative_to(resolved):
        raise InputError(f"{flag} {path} holds the benchmark download {bench.root}: write it elsewhere")
    return Path(path)


def show_chat(title: str, chat: Chat) -> None:
    """Print a chat as prefs-bench's preview did: a title line, then each message under its role."""
    print(f"===== {title}\n")
    for message in chat:
        print(f"--- {message['role']}\n{message['content']}\n")


# --- download --------------------------------------------------------------------------------------------------


def download(args: argparse.Namespace) -> None:
    """Fetch and check the parts; print the folder, the commit and the size of each part."""
    from textprefbench import hub

    include = args.include or ["core"]
    root = hub.download(revision=args.revision, local_dir=args.local_dir, include=include,
                        offline=hub.is_offline(offline(args)))
    files = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    print(f"TextPrefBench {hub.resolved_revision(root) or '(no revision recorded)'} in {root}")
    for part in PARTS if "all" in include else [part for part in PARTS if part in include]:
        sizes = [int(entry.get("bytes", 0)) for rel, entry in files.items() if hub.part_of(rel) == part]
        listed = " and MANIFEST.json" if part == "core" else ""  # the Hub client's count includes it
        print(f"  {part}: {len(sizes)} files{listed}, {size(sum(sizes))}, checked against MANIFEST.json")


def size(n_bytes: int) -> str:
    """A size in bytes for people: 1.2 GB, 66.3 MB, 25.0 kB."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n_bytes >= scale:
            return f"{n_bytes / scale:.1f} {unit}"
    return f"{n_bytes} bytes"


# --- preview ---------------------------------------------------------------------------------------------------


def preview(args: argparse.Namespace) -> None:
    """Print the first chat of each dataset: the scoring chat of its first sampled pair, or with --profiler the
    profiler chat of its first sampled user; with --template, the prompts with placeholders."""
    if args.profiler and args.profiles is not None:
        raise InputError("--profiles changes the scoring chats: leave it out with --profiler")
    if args.template:
        _templates(args)
        return
    from textprefbench.llm import profiles, tasks

    bench = open_benchmark(args, linked=args.linked)
    own = profiles.ProfileSet(args.profiles) if args.profiles is not None else None
    limit, count, note = _profiler_tokens(args) if args.profiler else (0, None, "")
    for dataset in datasets(bench, args.dataset):
        task: Task
        if args.profiler:
            task = profiles.profile_task(bench, dataset, args.split, max_users=args.max_users, shard=(0, 1),
                                         max_prompt_tokens=limit, count=count)
        else:
            task = tasks.score_task(bench, dataset, args.split, max_users=args.max_users, shard=(0, 1),
                                    linked=args.linked is not None, own_profiles=own)
        keys = task.keys()
        users = "sampled user" if args.max_users == 1 else f"{args.max_users} sampled users"
        title = f"{dataset}: prompt 1 of {len(keys)}, from the first {users}"
        chat = task.chat(keys[0])
        if isinstance(task, profiles.ProfileTask) and (fit := task.fitted(keys[0][0])) is not None:
            title += (f"; profiler input shortened from {fit.tokens} to {fit.fitted_tokens} tokens ({fit.stage}"
                      f"{note})")
        show_chat(title, chat)


def _profiler_tokens(args: argparse.Namespace) -> tuple[int, Callable[..., int], str]:
    """(max_prompt_tokens of `profile`'s settings, its token count, a note for the title): the model's tokenizer
    for vllm with --model (a Hugging Face one), else the byte estimate of the api and stub backends."""
    from textprefbench.llm import settings as llm_settings
    from textprefbench.llm.backends import estimate_tokens

    settings = llm_settings.load(args.model or "", args.backend, args.settings, args.overrides,
                                 task=llm_settings.PROFILE)
    limit, note = settings.max_prompt_tokens, ", tokens estimated as UTF-8 bytes / 4.4"
    if args.backend != "vllm" or args.model is None:
        return limit, estimate_tokens, note
    from textprefbench.llm.vllm import chat_tokens, open_tokenizer

    if (tokenizer := open_tokenizer(args.model, settings, args.trust_remote_code)) is None:
        return limit, estimate_tokens, (f"{note}: engine.tokenizer_mode {settings.engine['tokenizer_mode']} loads "
                                        "its tokenizer only in the engine")
    return limit, lambda chat, limit=None: chat_tokens(tokenizer, chat, settings.template), ""


def _templates(args: argparse.Namespace) -> None:
    """The chats with placeholders, for each --dataset (default: the six benchmark datasets)."""
    from textprefbench import datasets as layout
    from textprefbench.text import prompts

    if args.linked is not None or args.profiles is not None:
        raise InputError("--template reads no data: leave out --linked and --profiles")
    names = list(dict.fromkeys(args.dataset or layout.DATASETS))  # other names than DATASETS: own datasets
    for dataset in names:
        close = difflib.get_close_matches(dataset, layout.DATASETS, n=3, cutoff=TYPO_CUTOFF)
        if dataset not in layout.DATASETS and close:
            raise InputError(f"--template: no benchmark dataset {dataset!r}: did you mean {', '.join(close)}?")
    for dataset in names:
        chat = (prompts.profiler_chat(dataset, "{profiler_input}") if args.profiler
                else prompts.scoring_chat(dataset, "{profile}", "{item}"))
        show_chat(f"{dataset}: template ({layout.source_of(dataset)})", chat)
