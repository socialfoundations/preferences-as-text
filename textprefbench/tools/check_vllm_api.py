"""Check that a published vLLM release has every name the vllm backend (src/textprefbench/llm/vllm.py) uses.

Reads the Python sources of the release's x86-64 wheel from PyPI without installing it (only the zip directory and
the needed files are fetched, with HTTP range requests; no GPU, nothing imported) and looks for the classes,
methods, parameters and attributes in REQUIRED. The floor of the [vllm] extra is the oldest release that passes:

    python textprefbench/tools/check_vllm_api.py 0.22.0 0.21.0   # exit 1 if one lacks a name
    python textprefbench/tools/check_vllm_api.py --file vllm-0.22.0-cp38-abi3-manylinux_2_28_x86_64.whl

A class passes when one of its definitions in the release has every member, defined in the class body (methods,
properties, annotated or assigned attributes) or assigned to `self` in one of its methods.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

# class -> member -> parameter names the backend passes (None: an attribute, or a method called without keywords)
REQUIRED: Mapping[str, Mapping[str, tuple[str, ...] | None]] = {
    "LLM": {"__init__": ("model", "tensor_parallel_size", "seed"),
            "enqueue_chat": ("chat_template_kwargs", "use_tqdm"), "get_tokenizer": None, "llm_engine": None,
            "model_config": None},
    "LLMEngine": {"step": None, "has_unfinished_requests": None},
    "ModelConfig": {"get_diff_sampling_param": None, "max_model_len": None, "hf_config": None},
    "SamplingParams": {"skip_special_tokens": None, "max_tokens": None},
    "RequestOutput": {"request_id": None, "outputs": None, "finished": None, "prompt_token_ids": None,
                      "num_cached_tokens": None},
    "CompletionOutput": {"text": None, "token_ids": None, "finish_reason": None},
}
EXPORTS = ("LLM", "SamplingParams")  # used as vllm.<name>
PYPI = "https://pypi.org/pypi/vllm/{version}/json"
TIMEOUT = 60


class _RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a file served over HTTPS, read with range requests."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.position = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-"
                                                                     f"{self.position + count - 1}"})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = response.read()
        if response.status != 206 or len(data) != count:
            raise OSError(f"{self.url}: the server did not return the byte range asked for")
        buffer[:count] = data
        self.position += count
        return count


def wheel_url(version: str) -> tuple[str, int]:
    """(URL, size) of the manylinux x86-64 wheel of vLLM `version` on PyPI."""
    with urllib.request.urlopen(PYPI.format(version=version), timeout=TIMEOUT) as response:
        files = json.load(response)["urls"]
    for entry in files:
        if entry["packagetype"] == "bdist_wheel" and entry["filename"].endswith("x86_64.whl"):
            return entry["url"], entry["size"]
    raise SystemExit(f"vllm {version} has no x86-64 wheel on PyPI")


def sources(path_or_version: str, *, local: bool) -> Iterator[tuple[str, str]]:
    """(file name, source) of every vllm/*.py file of a wheel or sdist on disk, or of a release's wheel."""
    if local and not zipfile.is_zipfile(path_or_version):
        with tarfile.open(path_or_version) as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.endswith(".py") and "/vllm/" in f"/{member.name}":
                    yield member.name, archive.extractfile(member).read().decode("utf-8", "replace")
        return
    handle = (open(path_or_version, "rb") if local
              else io.BufferedReader(_RemoteFile(*wheel_url(path_or_version)), buffer_size=1 << 16))
    with handle, zipfile.ZipFile(handle) as archive:
        for name in archive.namelist():
            if name.startswith("vllm/") and name.endswith(".py"):
                yield name, archive.read(name).decode("utf-8", "replace")


def _members(node: ast.ClassDef) -> dict[str, tuple[str, ...] | None]:
    """Members of a class body: methods with their parameter names, attributes (class level or on self) as None."""
    found: dict[str, tuple[str, ...] | None] = {}
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = item.args
            found[item.name] = tuple(a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs))
            for sub in ast.walk(item):
                targets = (sub.targets if isinstance(sub, ast.Assign) else
                           [sub.target] if isinstance(sub, (ast.AnnAssign, ast.AugAssign)) else [])
                for part in (leaf for target in targets for leaf in ast.walk(target)):  # also a, b = ...
                    if isinstance(part, ast.Attribute) and isinstance(part.value, ast.Name) and part.value.id == "self":
                        found.setdefault(part.attr, None)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            found.setdefault(item.target.id, None)
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    found.setdefault(target.id, None)
    return found


def missing_names(files: Iterable[tuple[str, str]],
                  required: Mapping[str, Mapping[str, tuple[str, ...] | None]] = REQUIRED) -> list[str]:
    """What the release lacks of `required` and EXPORTS, e.g. "LLM.enqueue_chat(chat_template_kwargs)"; [] if
    nothing."""
    definitions: dict[str, list[dict]] = {name: [] for name in required}
    exported = ""
    for name, text in files:
        if name.endswith("vllm/__init__.py"):
            exported = text
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in definitions:
                definitions[node.name].append(_members(node))
    problems = []
    for cls, members in required.items():
        gaps = [_gaps(found, members) for found in definitions[cls]]
        if not gaps:
            problems.append(f"{cls}: no class definition")
        elif all(gaps):
            problems += [f"{cls}.{gap}" for gap in min(gaps, key=len)]
    problems += [f"vllm.{name}: not exported" for name in EXPORTS if f'"{name}"' not in exported]
    return problems


def _gaps(found: Mapping[str, tuple[str, ...] | None], members: Mapping[str, tuple[str, ...] | None]) -> list[str]:
    gaps = []
    for member, parameters in members.items():
        if member not in found:
            gaps.append(member)
        elif parameters and (lacking := [p for p in parameters if p not in (found[member] or ())]):
            gaps.append(f"{member}({', '.join(lacking)})")
    return gaps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("versions", nargs="*", metavar="VERSION", help="vLLM releases on PyPI, e.g. 0.22.0")
    parser.add_argument("--file", type=Path, action="append", default=[],
                        help="a vLLM wheel or sdist on disk instead (repeat)")
    args = parser.parse_args(argv)
    if not args.versions and not args.file:
        parser.error("name at least one VERSION or --file")
    failed = False
    for target, local in [(v, False) for v in args.versions] + [(str(f), True) for f in args.file]:
        problems = missing_names(sources(target, local=local))
        failed |= bool(problems)
        print(f"vllm {target}: " + ("has every name the backend uses" if not problems else
                                    "lacks " + "; ".join(problems)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
