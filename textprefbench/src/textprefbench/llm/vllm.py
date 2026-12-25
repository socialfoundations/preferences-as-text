"""The vLLM backend: one offline engine on the local GPUs ([vllm] extra, vllm >= 0.22).

Requests go in with `LLM.enqueue_chat` and come back from `llm_engine.step()` as they finish, so a long reply never
holds up the others. Sampling = the model's generation config, then `settings.sampling`; special tokens are kept in
the reply, because some models mark the end of their reasoning with one.
"""
from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from textprefbench.errors import InputError, RunStopped, check_int, install_hint, require
from textprefbench.llm.backends import Chat, ContextTooShort, Reply, Request
from textprefbench.llm.settings import COMMIT, HUB_ID, checked

if TYPE_CHECKING:
    from textprefbench.llm.settings import Settings

QUEUE_PER_SEQUENCE = 16  # requests kept submitted per sequence the engine runs at once
DEFAULT_MAX_NUM_SEQS = 256  # vLLM's own default
TEMPLATE_MARGIN = 16  # tokens added to the template's measured overhead in the prompt length screen
CONFIG_FILES = ("config.json", "params.json")  # a file every model repository holds (params.json: Mistral format)
# vLLM's RuntimeError when its engine process fails while it starts (e.g. too little memory for the KV cache)
ENGINE_START_FAILED = ("Engine core initialization failed", "failed during engine core initialization")
ENGINE_STOPPED = ("EngineDeadError", "OutOfMemoryError")  # a running engine that died; torch's CUDA out of memory
HF_TOKENIZER_MODES = ("auto", "hf", "slow")  # engine.tokenizer_mode values that load a Hugging Face tokenizer


def engine_options(settings: Settings, trust_remote_code: bool) -> dict:
    """The LLM(...) options of `settings`, with trust_remote_code only when the caller allows it: neither a model's
    settings file nor --set may switch it on. engine.max_num_seqs, which sizes the queue, must be a positive
    integer. A copy: changing it changes neither the settings nor what an engine got."""
    engine = copy.deepcopy(settings.engine)
    check_int(engine.get("max_num_seqs", DEFAULT_MAX_NUM_SEQS), "engine.max_num_seqs", minimum=1)
    if trust_remote_code:
        engine["trust_remote_code"] = True
    elif engine.get("trust_remote_code"):
        raise InputError("these settings run Python code from the model's repository; if you have checked that "
                         "code, allow it with --trust-remote-code")
    return engine


def _sampling_params(vllm, values: dict):
    """vllm.SamplingParams(**values); a mistake in the settings (an unknown name, a bad value) is an InputError."""
    try:
        return vllm.SamplingParams(**values)
    except (TypeError, ValueError) as error:
        raise InputError(f"sampling: {error}") from None


def model_commit(model: str, engine: Mapping, hf_config: Any = None) -> str | None:
    """The commit of the weights of a model given by Hub id; None for a local folder, or a commit not found.

    The engine's config names it with older transformers (`_commit_hash`); otherwise it is the snapshot of the Hugging
    Face cache (engine.download_dir, then the default cache) that engine.revision (default: main) points to, which the
    engine has just downloaded (no request is sent). A full commit given as engine.revision is that commit.
    """
    if found := getattr(hf_config, "_commit_hash", None):
        return found
    if not HUB_ID.fullmatch(model) or model.startswith(".") or Path(model).exists():
        return None
    revision = engine.get("revision")
    if isinstance(revision, str) and COMMIT.fullmatch(revision):
        return revision
    try:
        from huggingface_hub import try_to_load_from_cache

        for cache_dir in dict.fromkeys((engine.get("download_dir"), None)):  # the weights' folder, the HF cache
            for name in CONFIG_FILES:
                path = try_to_load_from_cache(model, name, cache_dir=cache_dir, revision=revision)
                if isinstance(path, str) and COMMIT.fullmatch(commit := Path(path).parent.name):
                    return commit
    except Exception:  # a commit is provenance only: never stop a run for it
        return None
    return None


@contextlib.contextmanager
def _engine_errors() -> Iterator[None]:
    """Turn the death of a running engine (vLLM's EngineDeadError, CUDA out of memory) into RunStopped."""
    try:
        yield
    except Exception as error:
        if not any(cls.__name__ in ENGINE_STOPPED for cls in type(error).__mro__):
            raise
        raise RunStopped(f"the vLLM engine stopped ({_one_line(error)}); the saved replies are kept: "
                         "see the engine log above, then rerun to resume") from error


def _one_line(error: BaseException) -> str:
    """"<class>: <message>" of an error, its white space collapsed to single spaces."""
    return f"{type(error).__name__}: {' '.join(str(error).split())}"


def chat_tokens(tokenizer, chat: Chat, template: Mapping) -> int:
    """Tokens of the chat as the engine renders it with `tokenizer` (template and generation prompt included). The
    template's refusal of its arguments (DeepSeek V4.1's tokenizer raises ValueError for an unknown reasoning_effort, a
    Jinja template TemplateError) is an InputError."""
    try:
        found = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, **template)
    except Exception as error:
        if not isinstance(error, (TypeError, ValueError)) and not any(
                cls.__name__ == "TemplateError" for cls in type(error).__mro__):
            raise
        raise InputError(f"the chat template refuses these settings ({_one_line(error)}): check template.* "
                         f"(--set template.<name>=<value>; now {dict(template) or 'none'})") from error
    if isinstance(found, Mapping):  # a BatchEncoding (transformers 5)
        found = found["input_ids"]
    return len(found)


def open_tokenizer(model: str, settings: Settings, trust_remote_code: bool = False):
    """The model's Hugging Face tokenizer as the engine loads it (engine.tokenizer, engine.tokenizer_revision or
    engine.revision), without an engine: for `preview --profiler`. None if engine.tokenizer_mode names another kind of
    tokenizer (such as mistral), which only the engine loads."""
    transformers = require("transformers", "vllm")
    engine = engine_options(settings, trust_remote_code)
    if engine.get("tokenizer_mode", "auto") not in HF_TOKENIZER_MODES:
        return None
    name = engine.get("tokenizer") or model
    try:
        return transformers.AutoTokenizer.from_pretrained(
            name, revision=engine.get("tokenizer_revision") or engine.get("revision"),
            trust_remote_code=trust_remote_code)
    except (OSError, ValueError) as error:
        if isinstance(error, OSError) and error.errno is not None:  # a failed system call
            raise
        raise InputError(f"cannot load the tokenizer of {name} ({_one_line(error)}): check --model, whether it "
                         "needs --trust-remote-code, and the network or the Hugging Face cache") from error


def _refused_setting(error: Exception) -> bool:
    """Whether an error of vllm.LLM(...) is about the settings: a ValueError (pydantic's ValidationError is one), or a
    TypeError about a keyword argument (an engine option vLLM does not know). Other TypeErrors are bugs, kept whole."""
    return not isinstance(error, TypeError) or "keyword argument" in str(error)


class VLLMBackend:
    """Scores with a vLLM engine; `start()` loads the model (slow), everything before it is cheap."""

    name = "vllm"

    def __init__(self, model: str, settings: Settings, *, gpus: int | None = None, seed: int = 0,
                 trust_remote_code: bool = False) -> None:
        self._settings = checked(settings, "vllm")  # what is sent: a later change of `settings` changes nothing
        self.model, self.gpus, self.seed = model, gpus, seed
        self._options = engine_options(self._settings, trust_remote_code)  # the engine's LLM(...) options
        self.queue_limit = QUEUE_PER_SEQUENCE * self._options.get("max_num_seqs", DEFAULT_MAX_NUM_SEQS)
        self._llm: Any = None  # vllm.LLM once started
        self._sampling: Any = None  # vllm.SamplingParams
        self._tokenizer: Any = None
        self._waiting: dict[str, Request] = {}  # engine request id -> request
        self._overheads: dict[tuple[str, ...], int | None] = {}  # message roles -> template tokens

    @property
    def settings(self) -> Settings:
        """A copy of the settings the backend sends, as `settings.load` checks them: changing it changes nothing."""
        return copy.deepcopy(self._settings)

    @property
    def engine(self) -> dict:
        """A copy of the options the engine gets (`engine_options`): changing it changes nothing."""
        return copy.deepcopy(self._options)

    @property
    def planned(self) -> dict:
        """The session fields of `runner.planned_session` the backend starts with: the model, the engine seed and
        options. The runner compares them with the run folder's before the model is loaded."""
        return {"model_path": self.model, "seed": self.seed, "engine": self.engine}

    def start(self) -> dict:
        """Load the model; the session fields: gpus, max_model_len (the engine's context: the one set, or with -1 the
        model's own or what fits in GPU memory), sampling (repr of the effective SamplingParams), model_commit."""
        vllm = require("vllm", "vllm")
        torch = require("torch", "vllm")
        if not hasattr(vllm.LLM, "enqueue_chat"):
            raise InputError(f"vllm {getattr(vllm, '__version__', '')} has no LLM.enqueue_chat: the vllm backend "
                             f"needs vllm>=0.22: {install_hint('vllm')}")
        _sampling_params(vllm, self._settings.sampling)  # shows a mistake before the slow loading
        gpus = self.gpus or max(torch.cuda.device_count(), 1)
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        try:
            llm = vllm.LLM(model=self.model, tensor_parallel_size=gpus, seed=self.seed, **self.engine)  # a copy
        except (TypeError, ValueError) as error:
            if not _refused_setting(error):
                raise
            raise InputError(f"vLLM cannot start {self.model} with these settings ({_one_line(error)}): "
                             "check --model and the engine settings (--set engine.<name>=<value>)") from error
        except RuntimeError as error:
            if not any(text in str(error) for text in ENGINE_START_FAILED):
                raise
            raise InputError(f"vLLM could not start {self.model} with these settings: its engine failed while loading "
                             "(see the engine log above); check engine.max_model_len and gpu_memory_utilization "
                             "(--set engine.<name>=<value>) and the GPUs") from error
        defaults = llm.model_config.get_diff_sampling_param()
        self._sampling = _sampling_params(vllm, {**defaults, **self._settings.sampling, "skip_special_tokens": False})
        self._llm, self._tokenizer = llm, llm.get_tokenizer()
        return {"gpus": f"{gpus} x {device}", "max_model_len": llm.model_config.max_model_len,
                "sampling": repr(self._sampling),
                "model_commit": model_commit(self.model, self._options, llm.model_config.hf_config)}

    def preflight(self, chats: Iterable[Chat]) -> None:
        """Refuse prompts longer than max_model_len - max_tokens, which would make vLLM reject a whole batch. With
        settings.max_prompt_tokens (a profile run, whose prompts are fitted to it with `prompt_tokens`), a context
        that holds that limit plus max_tokens passes without reading the prompts; a shorter one checks them fitted."""
        engine = self._engine()
        max_len, max_tokens = engine.model_config.max_model_len, getattr(self._sampling, "max_tokens", None) or 0
        limit = max_len - max_tokens
        if limit < 1:
            raise ContextTooShort(f"sampling.max_tokens ({max_tokens}) leaves no room for a prompt in "
                                  f"engine.max_model_len ({max_len})", "raise engine.max_model_len (--set "
                                  "engine.max_model_len=N) or lower sampling.max_tokens", max_tokens + 1)
        if (fitted_to := self._settings.max_prompt_tokens) and fitted_to <= limit:
            return
        over = [tokens for chat in chats if (tokens := self.prompt_tokens(chat, limit)) > limit]
        if over:
            needed = max(over) + max_tokens
            shorten = f"lower max_prompt_tokens (--set max_prompt_tokens={limit}), " if fitted_to else ""
            raise ContextTooShort(f"{len(over)} {'prompt exceeds' if len(over) == 1 else 'prompts exceed'} {limit} "
                                  f"tokens (engine.max_model_len {max_len} - sampling.max_tokens {max_tokens}; "
                                  f"longest prompt {max(over)})", f"{shorten}set --set engine.max_model_len={needed} "
                                  "if the model and the GPUs allow it, lower sampling.max_tokens, or ask fewer users "
                                  "(--max-users)", needed)

    def submit(self, requests: Sequence[Request]) -> None:
        if not requests:
            return
        with _engine_errors():
            ids = self._engine().enqueue_chat([request.chat for request in requests], self._sampling,
                                              chat_template_kwargs=self._settings.template, use_tqdm=False)
        # vLLM returns "<id>-<random suffix>" here, while the outputs carry "<id>".
        new = dict(zip((request_id.partition("-")[0] for request_id in ids), requests, strict=True))
        if len(new) < len(requests) or new.keys() & self._waiting.keys():
            raise RuntimeError("vLLM gave two requests the same id")
        self._waiting.update(new)

    def poll(self) -> list[Reply]:
        engine = self._engine().llm_engine
        with _engine_errors():
            while engine.has_unfinished_requests():
                if finished := [output for output in engine.step() if output.finished]:
                    return [self._reply(output) for output in finished]
        return []

    def pending(self) -> int:
        return len(self._waiting)

    def count_tokens(self, text: str | None) -> int | None:
        return len(self._tokenizer.encode(text, add_special_tokens=False)) if text else 0

    def prompt_tokens(self, chat: Chat, limit: int | None = None) -> int:
        """The chat's tokens as the engine renders it. With `limit`, first a cheap bound: a token covers at least one
        byte (byte-level BPE, or SentencePiece with byte fallback), so a chat has at most its UTF-8 bytes + one per
        message + the template's own tokens, measured once on one-character messages (templates may leave out empty
        ones), plus TEMPLATE_MARGIN. The chat is tokenized only when that bound exceeds `limit`."""
        if limit is not None and (overhead := self._overhead(tuple(message["role"] for message in chat))) is not None:
            bound = overhead + len(chat) + sum(len(message["content"].encode()) for message in chat)
            if bound <= limit:
                return bound
        return chat_tokens(self._tokenizer, chat, self._settings.template)

    def close(self) -> None:
        self._llm = self._tokenizer = None
        self._waiting.clear()

    # --- helpers ---------------------------------------------------------------------------------------------

    def _engine(self):
        if self._llm is None:
            raise RuntimeError("VLLMBackend.start() must load the model first")
        return self._llm

    def _reply(self, output) -> Reply:
        request = self._waiting.pop(output.request_id, None)
        if request is None:
            raise RuntimeError(f"vLLM returned request {output.request_id!r}, which was not submitted")
        reply = output.outputs[0]
        return Reply(key=request.key, attempt=request.attempt, text=reply.text, reasoning=None,
                     finish_reason=reply.finish_reason, prompt_tokens=len(output.prompt_token_ids),
                     cached_tokens=output.num_cached_tokens, output_tokens=len(reply.token_ids),
                     reasoning_tokens=None, model=None)

    def _overhead(self, roles: tuple[str, ...]) -> int | None:
        """The template's own tokens for messages with these roles, with TEMPLATE_MARGIN; None if the template
        refuses such messages (then every prompt is tokenized)."""
        if roles not in self._overheads:
            try:
                self._overheads[roles] = TEMPLATE_MARGIN + chat_tokens(
                    self._tokenizer, [{"role": role, "content": "x"} for role in roles], self._settings.template)
            except Exception:  # templates may refuse empty or unusual messages: count exactly instead
                self._overheads[roles] = None
        return self._overheads[roles]
