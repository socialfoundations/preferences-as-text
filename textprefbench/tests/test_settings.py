"""Model settings files, --set overrides and the run description (ported from the vLLM runner prefs-bench)."""
import pytest

from textprefbench.errors import InputError
from textprefbench.llm import runner, settings, vllm


def test_every_file_loads_and_fits_its_model():
    for model, name in {"zai-org--GLM-5.3-Flash": "glm-5.3-flash", "deepseek-ai/DeepSeek-V4-Flash-0731":
                        "deepseek-v4-flash", "Qwen/Qwen3.5-122B-A10B": "qwen3.5-122b",
                        "mistralai--NemoChonk-Flash-422B-A24B-Preview": "nemochonk-flash"}.items():
        assert settings.find_file(model, "vllm").stem == name
    files = sorted(settings.MODELS.glob("*.toml"))
    assert len(files) >= 21 and files[0].parent.name == "models"
    for path in files:
        assert settings.load("some-model", "vllm", str(path)).sampling["max_tokens"] > 0
    for path in sorted((settings.MODELS / "api").glob("*.toml")):
        assert settings.load("some-model", "api", str(path)).request["temperature"] == 1.0


def test_a_folder_of_the_hugging_face_cache_names_its_model():
    folder = "/cache/hub/models--zai-org--GLM-5.3-Flash/snapshots/0123abc"
    assert settings.model_name(folder) == "models--zai-org--GLM-5.3-Flash"
    assert settings.find_file(folder, "vllm").stem == "glm-5.3-flash"


def test_unknown_model_uses_the_defaults():
    assert settings.find_file("/models/Some-New-Model", "vllm") is None
    assert settings.load("/models/Some-New-Model", "vllm").answer_after == "</think>"


def test_overrides_win():
    loaded = settings.load("mistral-small-4", "vllm", overrides=["template.reasoning_effort=none",
                                                                 "sampling.max_tokens=99", "answer_after=''"])
    assert loaded.template == {"reasoning_effort": "none"}
    assert loaded.sampling == {"temperature": 0.7, "max_tokens": 99}
    assert loaded.answer_after == ""


def test_nested_tables_merge_key_by_key(tmp_path):
    """A nested key, from --set or a later file, replaces only itself: the other values of the package's nested
    tables (workarounds that keep vLLM from crashing or garbling text) stay. Lists and other values replace."""
    ergo = settings.load("org/Ergo", "vllm", overrides=["engine.attention_config.backend=FLASHINFER"])
    assert ergo.engine["attention_config"] == {"use_trtllm_attention": False, "backend": "FLASHINFER"}
    muse = settings.load("org/Muse-Spark-Open-NVFP4", "vllm",
                         overrides=["engine.hf_overrides.text_config.rope_theta=1000000"])
    assert muse.engine["hf_overrides"]["text_config"] == {"muse_spark_tep_fused_attn_all_reduce": False,
                                                          "rope_theta": 1000000}
    mimo = settings.load("org/MiMo-V2.6-Flash", "vllm", overrides=["engine.compilation_config.cudagraph_mode=NONE"])
    assert mimo.engine["compilation_config"] == {"custom_ops": ["+rotary_embedding"], "cudagraph_mode": "NONE"}
    replaced = settings.load("org/MiMo-V2.6-Flash", "vllm", overrides=["engine.compilation_config.custom_ops=[]"])
    assert replaced.engine["compilation_config"] == {"custom_ops": []}
    assert settings.load("org/MiMo-V2.6-Flash", "vllm").engine["compilation_config"] == {
        "custom_ops": ["+rotary_embedding"]}  # the merges changed no file's parsed values
    path = tmp_path / "mine.toml"
    path.write_text("[engine.attention_config]\nbackend = 'TRITON_ATTN'\n[profile.engine.attention_config]\n"
                    "x = 1\n")
    loaded = settings.load("m", "vllm", path, ["engine.attention_config.y=2"], task="profile")
    assert loaded.engine["attention_config"] == {"backend": "TRITON_ATTN", "x": 1, "y": 2}


@pytest.mark.parametrize("text, value", [("false", False), ("False", False), ("high", "high"), ("it's", "it's"),
                                         ("3", 3)])
def test_override_values(text, value):
    assert settings.load("some-model", "vllm", overrides=[f"template.x={text}"]).template["x"] == value


def test_an_empty_table_given_with_set():
    loaded = settings.load("openai/m", "api", overrides=["request.extra_body={}", "request.metadata.tags={}"])
    assert loaded.request["extra_body"] == {} and loaded.request["metadata"] == {"tags": {}}
    assert settings.load("m", "vllm", overrides=["engine.x={a={}}"]).engine["x"] == {"a": {}}


@pytest.mark.parametrize("text", ["2026-12-23", "2026-12-23T10:00:00Z", "10:00:00"])
def test_a_date_given_with_set_stays_text(text):
    """A TOML date is a value run.json cannot store: an override keeps it as typed, as the Muse files set it."""
    loaded = settings.load("org/muse-spark-open", "vllm", overrides=[f"template.current_date={text}"])
    assert loaded.template["current_date"] == text
    assert loaded.template == settings.load("org/muse-spark-open", "vllm",
                                            overrides=[f'template.current_date="{text}"']).template
    with pytest.raises(InputError, match=r"template\.x\.0 is a TOML date or time, .*: quote it"):
        settings.load("m", "vllm", overrides=["template.x=[2026-12-23]"])


@pytest.mark.parametrize("task", settings.TASKS)
def test_a_date_in_a_settings_file_is_refused(tmp_path, task):
    path = tmp_path / "mine.toml"
    path.write_text("[template]\ncurrent_date = 2026-12-23\n")
    with pytest.raises(InputError, match=r'template\.current_date is a TOML date or time, which run.json cannot '
                                         r'store: quote it$'):
        settings.load("m", "vllm", path, task=task)
    path.write_text("[profile.sampling]\nx = 2026-12-23T10:00:00\n")
    with pytest.raises(InputError, match=r"profile\.sampling\.x is a TOML date"):
        settings.load("m", "vllm", path, task=task)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "+nan", "[1.0, nan]"])
def test_non_finite_numbers_are_refused(tmp_path, value):
    """nan and inf cannot be stored in run.json, and nan never equals itself, so a run would never match its own
    run.json: refused before anything starts, naming the key."""
    with pytest.raises(InputError, match=r"--set request\.temperature: request\.temperature(\.0|\.1)? is nan or "
                                         "infinite, which run.json cannot store: use a finite number"):
        settings.load("m", "api", overrides=[f"request.temperature={value}"])
    path = tmp_path / "mine.toml"
    path.write_text(f"[profile.sampling]\ntemperature = {value}\n")
    with pytest.raises(InputError, match=r"profile\.sampling\.temperature(\.1)? is .*, which run.json cannot store"):
        settings.load("m", "vllm", path)


def test_subclasses_of_plain_values_are_sent_as_their_values():
    """A setting given from Python as an enum of text or numbers, or a NumPy number, is sent and saved as the value
    JSON writes for it, not as the enum's name."""
    import enum

    import numpy as np

    class Effort(str, enum.Enum):
        HIGH = "high"

    class Tokens(enum.IntEnum):
        MANY = 4096

    options = settings.load("openai/m", "api")
    options.update({"request": {"reasoning_effort": Effort.HIGH, "max_completion_tokens": Tokens.MANY,
                                "temperature": np.float64(0.5)}})
    sent = settings.checked(options, "api").request
    assert {key: (value, type(value)) for key, value in sent.items()} == {
        "reasoning_effort": ("high", str), "max_completion_tokens": (4096, int), "temperature": (0.5, float)}


def test_text_subclass_keys_are_checked_and_saved_as_their_text():
    """A key given from Python as an enum of text is checked and saved as its text, at any level: a credential's
    name is refused in nested tables and lists too, and another key is sent as plain text."""
    import enum

    class Field(str, enum.Enum):
        KEY = "api_key"
        HEADERS = "headers"
        EFFORT = "reasoning_effort"

    for request in ({Field.KEY: "x"}, {"extra_body": {Field.KEY: "x"}},
                    {"extra_body": {"routes": [{"name": "r", Field.HEADERS: {"a": "b"}}]}}):
        options = settings.load("openai/m", "api")
        options.update({"request": request})
        with pytest.raises(InputError, match="hold no endpoint or credential"):
            settings.checked(options, "api")
    options = settings.load("openai/m", "api")
    options.update({"request": {Field.EFFORT: "high", "extra_body": {Field.EFFORT: "low"}}})
    sent = settings.checked(options, "api").request
    assert sent["reasoning_effort"] == "high" and sent["extra_body"] == {"reasoning_effort": "low"}
    assert all(type(key) is str for key in [*sent, *sent["extra_body"]])


@pytest.mark.parametrize("override", ["answer_after", "sampling.max_tokens", "=3", "sampling. x=3", "sampling.=3",
                                      "answer_after=3", "template=high", "max_tokens=3"])
def test_malformed_overrides_are_refused(override):
    with pytest.raises(InputError):
        settings.load("some-model", "vllm", overrides=[override])


@pytest.mark.parametrize("override", ['request.metadata=[{api_key="MARKER",date=2026-12-24}]',
                                      'request.metadata={token="MARKER",x=nan}', "MARKER", "bad key=MARKER",
                                      "request.x MARKER"])
def test_refused_overrides_name_keys_only(override):
    """A diagnostic names the keys, never the values or the text of an override: one of them may be a credential."""
    with pytest.raises(InputError) as raised:
        settings.load("openai/m", "api", overrides=[override])
    assert "MARKER" not in str(raised.value)


def test_remote_code_needs_the_flag():
    """Neither a model's settings file nor --set may switch it on."""
    for model, overrides in (("org/my-MiMo-V2.6-Flash", []), ("m", ["engine.trust_remote_code=true"])):
        options = settings.load(model, "vllm", overrides=overrides)
        with pytest.raises(InputError, match="--trust-remote-code"):
            vllm.VLLMBackend(model, options)
        with pytest.raises(InputError, match="--trust-remote-code"):
            runner.planned_session("vllm", model, options)
        assert runner.planned_session("vllm", model, options, trust_remote_code=True)["engine"][
            "trust_remote_code"] is True
    assert "trust_remote_code" not in settings.load("m", "vllm").engine


def test_mistakes_end_in_one_line(tmp_path):
    for call, message in ((lambda: settings.load("m", "vllm", tmp_path / "absent.toml"), "no such file"),
                          (lambda: settings.load("m", "gpu"), "unknown backend"),
                          (lambda: settings.load("m", "vllm", task="tags"), "unknown task"),
                          (lambda: settings.load("m", "vllm", overrides=["engines.x=1"]), "unknown setting")):
        with pytest.raises(InputError, match=message) as error:
            call()
        assert "\n" not in str(error.value)
    (tmp_path / "bad.toml").write_text("answer_after = ")
    with pytest.raises(InputError, match="not a valid TOML file"):
        settings.load("m", "vllm", tmp_path / "bad.toml")


def test_api_settings():
    luna = settings.load("openai/gpt-6-luna", "api")
    assert (luna.answer_after, luna.request) == ("", {"temperature": 1.0, "seed": 0})
    assert settings.load("openai/gpt-6-luna", "stub").request == {"temperature": 1.0, "seed": 0}
    assert settings.load("bifrost/gpt-6-luna", "api").request == {"temperature": 1.0, "seed": 0}
    assert settings.load("openai/other", "api").request == {"temperature": 1.0}
    recipe = settings.load("openai/gpt-6-luna", "api", overrides=["request.max_completion_tokens=1024",
                                                                  "retry_request.max_completion_tokens=4096"])
    assert recipe.retry_request == {"max_completion_tokens": 4096} and recipe.request["max_completion_tokens"] == 1024
    assert settings.find_file("Qwen/Qwen3.5-122B-A10B", "api") is None


@pytest.mark.parametrize("backend, override, message", [
    ("vllm", "request.seed=1", "request applies to the api backend only"),
    ("vllm", "retry_request.max_completion_tokens=9", "retry_request applies to the api backend only"),
    ("api", "sampling.max_tokens=9", "sampling applies to the vllm backend only"),
    ("stub", "engine.max_model_len=9", "engine applies to the vllm backend only"),
])
def test_sections_of_the_other_backend_are_refused(backend, override, message):
    with pytest.raises(InputError, match=message):
        settings.load("m", backend, overrides=[override])


@pytest.mark.parametrize("override, message", [
    ("request.model=x", "request.model is set by --model"),
    ("retry_request.messages=[]", "retry_request.messages is set by the benchmark's prompts"),
    ("request.api_key=sk-x", "request.api_key: settings are saved in run.json.*--api-key-env"),
    ("request.extra_headers={Authorization='Bearer x'}", "request.extra_headers, request.extra_headers.Authorization:"),
    # headers at any level, whatever their names
    ("request.extra_body={routes=[{headers={X-Auth='MARKER'}}]}", r"request.extra_body.routes\[0\].headers: "),
    ("retry_request.extra_body={a={default_headers={x='MARKER'}}}", r"retry_request.extra_body.a.default_headers"),
    ("retry_request.base_url='http://h'", "retry_request.base_url: .*--base-url"),
    ("request.extra_body={x_api_key='k'}", "request.extra_body.x_api_key: "),
    ("request.client_secret=s", "request.client_secret: "),
    ("request.api-key=k", "request.api-key: "),  # keys may hold hyphens, as HTTP header names do
    ("request.extra_body={x-api-key='k'}", "request.extra_body.x-api-key: "),
    ("request.Ocp-Apim-Subscription-Key=k", "request.Ocp-Apim-Subscription-Key: "),
    ("request.x-auth-token=t", "request.x-auth-token: "),
    # inside lists too
    ("request.extra_body={a=[{api_key='MARKER'}]}", r"request.extra_body.a\[0\].api_key: "),
    ("retry_request.extra_body={a=[[{password='MARKER'}]]}", r"retry_request.extra_body.a\[0\]\[0\].password: "),
    # where the client merges the payload, and over the retry payload
    ("request.extra_body={messages=[{role='user',content='x'}]}", "request.extra_body.messages is set by the "
                                                                  "benchmark's prompts"),
    ("retry_request.extra_body={model='other'}", "retry_request.extra_body.model is set by --model"),
    # options of the client: one call sends one request, to --model, within --timeout
    ("request.max_retries=3", "request.max_retries: the backend sends each request once"),
    ("retry_request.num_retries=1", "retry_request.num_retries: the backend sends each request once"),
    ("request.fallbacks=[{model='x',api_key='MARKER'}]", "request.fallbacks: the backend sends each request once"),
    ("request.context_window_fallbacks=[]", "request.context_window_fallbacks: "),
    ("request.retry_policy={}", "request.retry_policy: "),
    ("request.model_list=[]", "request.model_list: "),
    ("request.timeout=5", "request.timeout is set by the backend's timeout"),
    # arguments the backend binds to every call, and options with which LiteLLM answers without sending the request
    ("request.logger_fn='x'", "request.logger_fn is set by the backend"),
    ("retry_request.client='x'", "retry_request.client is set by the backend"),
    ("request.mock_response='[[9]]'", "request.mock_response: LiteLLM would answer the call itself"),
    ("retry_request.mock_timeout=true", "retry_request.mock_timeout: LiteLLM would answer"),
    # arguments that send the request to another model or provider than --model
    ("request.deployment_id='alternate'", "request.deployment_id is set by --model"),
    ("retry_request.deployment_id='alternate'", "retry_request.deployment_id is set by --model"),
    ("request.custom_llm_provider='azure'", "request.custom_llm_provider is set by --model"),
    ("retry_request.azure=true", "retry_request.azure is set by --model"),
    ("request.api_version='2024-01-01'", r"request.api_version is set by \$AZURE_API_VERSION"),
    # a streamed reply, which the backend does not read
    ("request.stream=true", "request.stream is set by the backend, which reads whole replies"),
    ("retry_request.extra_body={stream=true}", "retry_request.extra_body.stream is set by the backend"),
])
def test_requests_hold_no_credentials_and_no_prompt(override, message):
    """run.json and leaderboard rows keep the request settings: an endpoint or key there would be published, and
    a model or messages field would replace the request's own."""
    with pytest.raises(InputError, match=message) as raised:
        settings.load("openai/gpt-6-luna", "api", overrides=[override])
    assert "MARKER" not in str(raised.value)
    allowed = ["request.prompt_cache_key=a", "request.top_p=0.9", "request.extra_body={top_k=20}",
               "retry_request.max_completion_tokens=4096"]
    assert settings.load("openai/gpt-6-luna", "api", overrides=allowed).request["prompt_cache_key"] == "a"


@pytest.mark.parametrize("override, message", [
    ("engine.hf_token=hf_SECRET", "engine.hf_token: settings are saved in run.json.*HF_TOKEN"),
    ("engine.hf_overrides={api_key='k'}", "engine.hf_overrides.api_key: "),
    ("template.token=t", "template.token: "),
    ("engine.hf_overrides={x=[{api_key='k'}]}", r"engine.hf_overrides.x\[0\].api_key: "),
    ("sampling.skip_special_tokens=true", "sampling.skip_special_tokens: the vllm backend keeps special tokens"),
])
def test_vllm_settings_hold_no_credentials(override, message):
    """The engine options go into every session of run.json and into the run's identity: no token there."""
    with pytest.raises(InputError, match=message):
        settings.load("Qwen/Qwen3-0.6B", "vllm", overrides=[override])
    allowed = ["engine.max_num_batched_tokens=8192", "engine.tokenizer_mode='auto'", "sampling.max_tokens=10"]
    assert settings.load("Qwen/Qwen3-0.6B", "vllm", overrides=allowed).engine["max_num_batched_tokens"] == 8192


def test_describe_keeps_runner_identities():
    """A run of prefs-bench described answer_after, template, sampling and the scoring rule: unchanged here."""
    options = settings.load("Qwen/Qwen3.5-122B-A10B", "vllm")
    assert list(settings.describe(options)) == ["answer_after", "template", "sampling", "scoring"]
    assert settings.describe(options)["scoring"] == 2
    api = settings.describe(settings.load("openai/gpt-6-luna", "api", overrides=["retry_request.seed=1"]))
    assert list(api) == ["answer_after", "template", "sampling", "request", "retry_request", "scoring"]
    described = settings.describe(options)
    described["template"]["enable_thinking"] = False
    assert options.template["enable_thinking"] is True  # a copy


def test_profile_task_uses_the_whole_context_and_scoring_keeps_its_defaults():
    """The profiler prompts of the benchmark reach 727,699 tokens (Qwen3 tokenizer), far over the scoring defaults:
    the profile task shortens those over 100,000 tokens and lets vLLM use the model's own context (-1), over a model
    file's scoring length too; sampling is the same for both tasks."""
    score, profile = settings.load("m", "vllm"), settings.load("m", "vllm", task="profile")
    assert score.engine["max_model_len"] == 32768 and profile.engine["max_model_len"] == -1
    assert {**profile.engine, "max_model_len": 32768} == score.engine
    assert settings.describe(profile) == {**settings.describe(score), "max_prompt_tokens": 100000}
    glm = settings.load("zai-org/GLM-5.3", "vllm", task="profile")
    assert glm.engine["max_model_len"] == -1 and glm.engine["kv_cache_dtype"] == "fp8_e4m3"
    assert glm.sampling["max_tokens"] == 65536
    assert settings.load("m", "vllm", overrides=["engine.max_model_len=131072"],
                         task="profile").engine["max_model_len"] == 131072  # --set wins
    only = ["profile.engine.max_model_len=65536"]
    assert settings.load("m", "vllm", overrides=only, task="profile").engine["max_model_len"] == 65536
    assert settings.load("m", "vllm", overrides=only).engine["max_model_len"] == 32768


def test_profile_table_of_a_settings_file(tmp_path):
    path = tmp_path / "mine.toml"
    path.write_text('[engine]\nmax_model_len = 8192\n[profile]\nanswer_after = ""\n'
                    '[profile.engine]\nmax_model_len = 262144\n[profile.sampling]\nmax_tokens = 4096\n')
    score, profile = settings.load("m", "vllm", path), settings.load("m", "vllm", path, task="profile")
    assert (score.engine["max_model_len"], score.sampling["max_tokens"], score.answer_after) == (8192, 16384,
                                                                                                 "</think>")
    assert (profile.engine["max_model_len"], profile.sampling["max_tokens"], profile.answer_after) == (262144, 4096,
                                                                                                       "")


def test_a_settings_file_of_the_user_overrides_the_profile_defaults(tmp_path):
    """A --settings file's [engine] applies to `profile` too (over the package's [profile.engine]); a model file of
    the package does not (test above: GLM)."""
    path = tmp_path / "mine.toml"
    path.write_text('[engine]\nmax_model_len = 65536\n')
    assert settings.load("m", "vllm", path, task="profile").engine["max_model_len"] == 65536
    path.write_text('[engine]\nmax_num_seqs = 8\n')
    assert settings.load("m", "vllm", path, task="profile").engine["max_model_len"] == -1


@pytest.mark.parametrize("text, message", [
    ("profile = 3\n", "profile must be a table of settings"),
    ("[profile.engines]\nx = 1\n", "unknown setting 'engines'"),
    ("[profile.profile.engine]\nx = 1\n", "profile tables do not nest"),
])
def test_profile_table_mistakes_show_in_every_task(tmp_path, text, message):
    path = tmp_path / "bad.toml"
    path.write_text(text)
    for task in settings.TASKS:
        with pytest.raises(InputError, match=message):
            settings.load("m", "vllm", path, task=task)


def test_the_prompt_limit_of_the_profile_task():
    """max_prompt_tokens: 100,000 for `profile` (both backend folders), none for `run`; only a set limit is part of
    the run's description, so that score runs and earlier profile runs keep their identity."""
    for backend, model in (("vllm", "m"), ("api", "openai/m"), ("stub", "stub")):
        assert settings.load(model, backend, task="profile").max_prompt_tokens == 100000
        assert settings.load(model, backend).max_prompt_tokens == 0
    for override in ("max_prompt_tokens=5000", "profile.max_prompt_tokens=5000"):
        assert settings.load("m", "vllm", overrides=[override], task="profile").max_prompt_tokens == 5000
    unlimited = settings.load("m", "vllm", overrides=["max_prompt_tokens=0"], task="profile")
    assert settings.describe(unlimited) == settings.describe(settings.load("m", "vllm"))
    assert settings.describe(settings.load("m", "vllm", task="profile"))["max_prompt_tokens"] == 100000
    with pytest.raises(InputError, match="applies to `textprefbench profile` only: set it as profile.max_prompt"):
        settings.load("m", "vllm", overrides=["max_prompt_tokens=5000"])
    for value in ("true", "-1", "2.5", "'many'"):
        with pytest.raises(InputError, match=r"^max_prompt_tokens \(0: no limit\) must be an integer >= 0, not "):
            settings.load("m", "vllm", overrides=[f"profile.max_prompt_tokens={value}"], task="profile")
