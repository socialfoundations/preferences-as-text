"""tools/check_vllm_api.py on synthetic vLLM distributions (no network): what it finds and what it reports missing,
and that its list of names is the one the vllm backend uses: no stale name in it, and every attribute the backend
reads is in it, or is one of the package's own or of Python, torch or the tokenizer (NOT_VLLM)."""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import io
import re
import tarfile
import zipfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
BACKEND = PROJECT / "src" / "textprefbench" / "llm" / "vllm.py"
spec = importlib.util.spec_from_file_location("_tpb_check_vllm_api", PROJECT / "tools" / "check_vllm_api.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

RELEASE = {
    "vllm/__init__.py": 'MODULE_ATTRS = {"LLM": ".entrypoints.llm:LLM", "SamplingParams": ".sampling_params:X"}\n',
    "vllm/entrypoints/llm.py": '''
class LLM:
    def __init__(self, model, *, tensor_parallel_size=1, seed=0, **kwargs):
        self.llm_engine = None
        self.model_config: object = None
    def enqueue_chat(self, messages, sampling_params=None, use_tqdm=True, chat_template_kwargs=None):
        return []
    def get_tokenizer(self):
        return None
''',
    "vllm/engine/llm_engine.py": "LLMEngine = object\n",  # an alias: the definition below counts
    "vllm/v1/engine/llm_engine.py": '''
class LLMEngine:
    def step(self):
        return []
    async def has_unfinished_requests(self):
        return False
''',
    "vllm/config/model.py": '''
class ModelConfig:
    max_model_len: int = 0
    @property
    def hf_config(self):
        return None
    def get_diff_sampling_param(self):
        return {}
''',
    "vllm/sampling_params.py": "class SamplingParams:\n    skip_special_tokens: bool = True\n    max_tokens = 16\n",
    "vllm/outputs.py": '''
class CompletionOutput:
    text: str
    token_ids: list
    finish_reason: str
class RequestOutput:
    def __init__(self, request_id, outputs, finished, prompt_token_ids, num_cached_tokens=None):
        self.request_id, self.outputs, self.finished = request_id, outputs, finished
        self.prompt_token_ids = prompt_token_ids
        self.num_cached_tokens = num_cached_tokens
''',
}


def write_wheel(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


def test_complete_release(tmp_path):
    assert tool.missing_names(tool.sources(str(write_wheel(tmp_path / "v.whl", RELEASE)), local=True)) == []


def test_sdist(tmp_path):
    path = tmp_path / "vllm-0.0.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, text in RELEASE.items():
            data = text.encode()
            info = tarfile.TarInfo(f"vllm-0.0/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    assert tool.missing_names(tool.sources(str(path), local=True)) == []


@pytest.mark.parametrize("change, expected", [
    (("vllm/entrypoints/llm.py", "def enqueue_chat", "def enqueue_other"), ["LLM.enqueue_chat"]),
    (("vllm/entrypoints/llm.py", ", chat_template_kwargs=None", ""), ["LLM.enqueue_chat(chat_template_kwargs)"]),
    (("vllm/outputs.py", "self.num_cached_tokens = num_cached_tokens", "pass"), ["RequestOutput.num_cached_tokens"]),
    (("vllm/sampling_params.py", "skip_special_tokens", "skip_tokens"), ["SamplingParams.skip_special_tokens"]),
    (("vllm/v1/engine/llm_engine.py", "class LLMEngine", "class Engine"), ["LLMEngine: no class definition"]),
    (("vllm/__init__.py", '"SamplingParams"', '"Params"'), ["vllm.SamplingParams: not exported"]),
])
def test_reports_what_is_missing(tmp_path, change, expected):
    name, old, new = change
    files = {**RELEASE, name: RELEASE[name].replace(old, new)}
    assert tool.missing_names(tool.sources(str(write_wheel(tmp_path / "v.whl", files)), local=True)) == expected


def test_one_complete_definition_suffices(tmp_path):
    """A second, partial definition of a class (an old engine) does not hide the complete one."""
    files = {**RELEASE, "vllm/engine/old.py": "class LLMEngine:\n    def step(self):\n        return []\n"}
    assert tool.missing_names(tool.sources(str(write_wheel(tmp_path / "v.whl", files)), local=True)) == []


def test_required_names_are_the_backends():
    """Every name in REQUIRED (and every keyword it lists) appears in llm/vllm.py, so the list holds no stale name;
    and the backend's vllm.<name> uses are EXPORTS."""
    backend = BACKEND.read_text()
    for cls, members in tool.REQUIRED.items():
        for member, parameters in members.items():
            assert member == "__init__" or re.search(rf"\b{member}\b", backend), f"{cls}.{member}"
            for parameter in parameters or ():
                assert re.search(rf"\b{parameter}\s*=", backend), f"{cls}.{member}({parameter})"
    assert set(re.findall(r"\bvllm\.([A-Za-z_]+)\(", backend)) == set(tool.EXPORTS)


# Attributes the backend reads that are not vLLM's: Python's (dict, list, str, re, pathlib, exceptions), torch's, the
# Hugging Face tokenizer's and model config's, and the module version. Every other attribute name must be in REQUIRED
# or EXPORTS, or be a field of the package's Settings or Request.
NOT_VLLM = frozenset({
    "clear", "get", "keys", "partition", "pop", "update", "encode",  # Python (str.encode, tokenizer.encode)
    "fromkeys", "join", "split", "startswith", "fullmatch", "exists", "parent", "name", "__name__",
    "contextmanager", "deepcopy", "__mro__", "errno",  # contextlib, copy; the classes and errno of an exception
    "cuda", "device_count", "get_device_name", "is_available",  # torch
    "apply_chat_template", "_commit_hash",  # transformers: tokenizer, model config
    "AutoTokenizer", "from_pretrained",  # transformers: the tokenizer `preview --profiler` loads
    "__version__",
})


def attributes_read(source: str) -> set[str]:
    """The attribute names `source` reads off objects other than `self` (`a.b`, `getattr(a, "b")`,
    `hasattr(a, "b")`)."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name) and node.value.id == "self"):
            found.add(node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr")
              and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)):
            found.add(node.args[1].value)
    return found


def unlisted(source: str) -> set[str]:
    """The attributes `source` reads that are neither in REQUIRED, EXPORTS and NOT_VLLM nor fields of the package's
    own Settings and Request."""
    from textprefbench.llm.backends import Request
    from textprefbench.llm.settings import Settings

    own = {field.name for cls in (Settings, Request) for field in dataclasses.fields(cls)}
    listed = {member for members in tool.REQUIRED.values() for member in members} | set(tool.EXPORTS)
    return attributes_read(source) - listed - own - NOT_VLLM


def test_backend_names_are_required():
    """Every attribute the backend reads off a vLLM object is in REQUIRED, so the floor check covers it; and
    NOT_VLLM holds no stale name."""
    source = BACKEND.read_text()
    assert unlisted(source) == set()
    assert NOT_VLLM <= attributes_read(source), sorted(NOT_VLLM - attributes_read(source))


@pytest.mark.parametrize("line", ["reason = output.outputs[0].stop_reason",
                                  "self._llm.llm_engine.abort_request(ids)",
                                  "found = getattr(output, 'metrics', None)"])
def test_a_new_backend_name_is_found(line):
    source = BACKEND.read_text() + f"\n\ndef _new(self, output, ids):\n    {line}\n"
    assert len(unlisted(source)) == 1
