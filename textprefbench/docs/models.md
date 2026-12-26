# Models and settings

## Settings

Settings are small TOML files in the package (`textprefbench/llm/models/`), chosen by the model's name: the longest
file name contained in the name of `--model` applies, after `default.toml`. They say how to switch reasoning on,
after which marker the answer starts, and which sampling and vLLM options to use. A model without a file uses
`default.toml`, its own chat template and its own generation config, which is often enough. `run` prints the file it
used and the resulting settings.

| Section | What it sets | Backend |
|---|---|---|
| `answer_after` | the end-of-reasoning marker; `""` for a model that does not reason | all |
| `template` | arguments of the chat template, such as `reasoning_effort` or `enable_thinking` | vllm |
| `sampling` | vLLM `SamplingParams`, such as `max_tokens` or `temperature` | vllm |
| `engine` | vLLM `LLM(...)` options, such as `max_model_len` or `kv_cache_dtype` | vllm |
| `request` | Chat Completions fields of every request, such as `seed` or `max_completion_tokens` | api |
| `retry_request` | fields merged over `request` from the second attempt on | api |
| `max_prompt_tokens` | `profile` only: longer prompts are shortened ([long inputs](profiles.md#long-profiler-inputs)); 0: no limit; in a file `run` also reads, set it under `[profile]` | all |
| `profile` | tables of the sections above that apply to `textprefbench profile` only ([prompt length](profiles.md#prompt-length)) | all |

Change single values with `--set`, or put them in a file and pass `--settings my-model.toml`:

- A `--settings` file replaces the package's file for the model (`default.toml` still applies first). To change one
  value of a model the package has a file for, use `--set`, or copy its file from `textprefbench/llm/models/` and
  edit the copy.
- A key of a nested table replaces only itself: `--set engine.compilation_config.cudagraph_mode=NONE` keeps the other
  values of the file's `compilation_config`; a list or any other value replaces the old one.
- A TOML date or time cannot be stored in `run.json`: quote it in a file (`current_date = "2026-12-23"`); `--set`
  keeps it as text.
- `nan` and `inf` are refused.

```bash
textprefbench run ... --set template.reasoning_effort=high --set answer_after="[/THINK]" --set sampling.max_tokens=8192
```

`answer_after` matters most. Models often quote "[[10]]" from the instructions while they reason, so a score counts
only after the last marker in the reply. A marker directly between quotes or backticks is ignored, and a reply cut at
the token limit gets no score. A marker the model mentions without quotes can still be mistaken for the real one. If
200 replies (or one per open pair or user, if fewer) have ended on their own and none contains the marker, `run` and
`profile` stop and ask you to set `answer_after`; if most of them were cut at the token limit, they ask for a larger
`sampling.max_tokens`. Use `--set answer_after=` for a model that does not reason.

Some models, such as MiMo-V2.6, bring their own Python code. It runs only with `--trust-remote-code`; read the code
first, and pin its version with `--set engine.revision=<commit>` and `--set engine.code_revision=<commit>`. Settings
cannot hold credentials or endpoints, because `run.json` keeps them: give a Hugging Face token with `HF_TOKEN`, an
API endpoint with `--base-url` and the name of its key variable with `--api-key-env`.

## vLLM

`--backend vllm` (the default) needs the extra `vllm` ([install](../README.md#install)): vLLM 0.22 or later, which
pins torch and transformers itself.

| Topic | Rule |
|---|---|
| GPUs | the model is split over all visible GPUs, or `--gpus N` |
| Seed | `--seed` seeds the engine (0); an API request takes its seed from `--set request.seed=N`, and each backend refuses the other's options, also given with their default (`--workers 16` with vllm, `--seed 0` with api) |
| Reproducibility | not exact across sessions even with the same seed: sampling follows the model's generation config and vLLM's batching is not batch-invariant (two runs of the quick start: mean NDCG@10 0.2906 and 0.2846) |
| Length check | before the first request, prompts longer than `engine.max_model_len` minus `sampling.max_tokens` are refused with their count and the `engine.max_model_len` they need (`profile`: once shortened to `max_prompt_tokens`) |
| Engine errors | settings vLLM refuses when it builds the engine (such as a `max_model_len` above the model's) stop the command with vLLM's message |

Replies are saved as they finish.

The open-weight rows of `reference_results.json` ran on these builds:

| Model | vLLM | torch | transformers |
|---|---|---|---|
| DeepSeek-V4-Flash, DeepSeek-V4.1-Flash, GLM-5.3-Flash, MiMo-V2.6-Flash, MiniMax-M3.1-Flash, Mistral-Small-4, Nemotron-3.5-Super, Qwen3.5-122B, Muse-Glimmer-1.5, GLM-5.3, Step-5-Preview | 0.34.0 | 2.14.0 | 5.22.2 |
| Inkling-Small | 0.34.0 with the fix [#51951](https://github.com/vllm-project/vllm/pull/51951) applied | 2.14.0 | 5.22.2 |
| Qwen3.8-Flash-Next | 0.34.0 with the fix [#66461](https://github.com/vllm-project/vllm/pull/66461) applied | 2.14.0 | 5.22.2 |
| Mistral-5-Nano, Mistral-5-Flash (`mistralai/NemoChonk-*-Preview`), Inkling-2-Small, Muse-Spark-Open, Hy4, Ergo | 0.36.0rc1.dev322+g254f5daec with [#75326](https://github.com/vllm-project/vllm/pull/75326) applied | 2.14.0+cu132 | 5.27.1 |
| ERNIE-5.5-Flash-Preview | 0.32.0 with Baidu's plugin [vLLM-ERNIE](https://github.com/baidu/vLLM-ERNIE) at `ba322a56` and its fix [#28](https://github.com/baidu/vLLM-ERNIE/pull/28) | 2.13.0 | 5.19.0 |

## API endpoints

`--backend api` needs the extra `api` ([install](../README.md#install)) and sends each request through
[LiteLLM](https://docs.litellm.ai/docs/providers) to an OpenAI-compatible endpoint. Settings for API models live in
`textprefbench/llm/models/api/`: `default.toml` sends temperature 1.0 and reads the whole reply as the answer
(providers return the reasoning apart, or not at all).

| Behaviour | Rule |
|---|---|
| Models | `openai/<name>` (OpenAI, or any OpenAI-compatible server or gateway with `--base-url`) or `azure/<deployment>`. Other providers are refused; most offer an OpenAI-compatible endpoint, which `openai/<name> --base-url URL` reaches. |
| Key | with `--base-url`: `$TEXTPREFBENCH_API_KEY` (unset: the placeholder `EMPTY`), or the variable `--api-key-env NAME`, which must be set. Without it: the provider's own endpoint and key variable (`OPENAI_API_KEY`, `AZURE_API_KEY` with `AZURE_API_BASE` and `AZURE_API_VERSION`), and `--api-key-env` is refused. The key is the only credential sent (`Authorization: Bearer`, or `api-key` for `azure/`); others in the environment, such as `AZURE_OPENAI_AD_TOKEN`, are not. The OpenAI account of `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` goes only to OpenAI's own endpoint (`openai/` without `--base-url`). |
| URL | https, or http on localhost; the endpoint is verified with the CA certificates of `$SSL_CERT_FILE`, if set. Requests to a local server never go through a proxy; others use the proxy of the environment (`https_proxy`). |
| Transport | requests go to `--base-url` only. Settings or models that would retry, redirect, reroute, mock or stream are refused (such as `num_retries`, `fallbacks`, `mock_response`, `custom_llm_provider`, `stream`, or a model LiteLLM sends through the Responses API), and so are replies whose fields have non-OpenAI types. |
| Privacy | the key never enters `run.json` or the logs. What LiteLLM and the HTTP libraries log during a request is withheld, since an endpoint's error may quote the prompt. LiteLLM's logging and success callbacks do not run for these requests. |
| Scored replies | only a reply whose finish reason, as the endpoint wrote it in the response (`finish_reason`), is a natural end (`stop`, or an equivalent such as `end_turn`) is scored or gives tags; `length`, `error`, or a missing or null reason is not. |
| Limits | [spend and rate](score-api.md#spend-and-rate); prompt tokens are estimated as UTF-8 bytes / 4.4, and a prompt over `--max-tpm` is refused before the run |
| Resends | a request that fails in transport is sent again once after 10 s; two failures of one request or 20 in a row stop the run. A rerun resumes. |
| Prompts | sent as configured: the client drops no parameter and cuts no prompt (`profile` shortens profiler inputs over `max_prompt_tokens` before they reach it: [long profiler inputs](profiles.md#long-profiler-inputs)). |
| Confirmation | before the first request, `run` and `profile` print the most requests they can send and the endpoint, and say when the prompts hold community reviews or the users' own reviews; on a terminal they ask, otherwise they need `--yes`. The endpoint may charge for every request, including those cut off when a run stops. |

The published GPT-6 rows used these settings. `<luna id>` and `<astra id>` stand for the two models' names at your
endpoint (`openai/<name>` or `azure/<deployment>`); `gpt-6-luna.toml` applies to a name that contains `gpt-6-luna`.

| Row | Command options |
|---|---|
| GPT-6 Luna, Hub descriptions | `--model <luna id> --set request.max_completion_tokens=1024 --set retry_request.max_completion_tokens=4096` (5 attempts) |
| GPT-6 Luna, with reviews | `--model <luna id> --linked DIR` (no token limit) |
| GPT-6.3 Astra, Hub descriptions | `--model <astra id> --set request.seed=0 --set request.max_completion_tokens=1024 --set retry_request.max_completion_tokens=4096 --attempts 8` |

All three rows sent seed 0 (`gpt-6-luna.toml` sets it for Luna), temperature 1 and the provider's default reasoning, on
the [first 100 test users](data.md#sampling-order) (`--max-users 100`). Fresh outputs can vary; `textprefbench baselines
--check` checks the saved ones.

## Stub

`--backend stub` answers every request offline with a score derived from the SHA-256 of its prompt, the rule of the
benchmark's own `baselines/text_llm.py --stub`. Use it to try the commands and the run folder without a model.
