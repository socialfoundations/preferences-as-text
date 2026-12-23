# prefs-bench

Scores reasoning LLMs on [TextPrefBench](https://huggingface.co/datasets/acruz/TextPrefBench)
with [vLLM](https://docs.vllm.ai), on your own GPUs. For every user and candidate item, the model reads the user's text
profile and the item's description, reasons, and answers with a score from 0 to 10. Items are ranked by score.

## Install

Linux with NVIDIA GPUs and Python 3.11 to 3.13. From this folder:

```bash
pip install ".[vllm]"                 # without [vllm]: preview and evaluate only, no GPU needed
hf download acruz/TextPrefBench --repo-type dataset --local-dir benchmark
```

The runner imports Python files from the `--data` folder (prompts, score parser, metrics). Use only a copy you trust,
such as the download above.

## Run

```bash
prefs-bench preview  --data benchmark --dataset amazon_movies_tv
prefs-bench run      --data benchmark --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b --max-users 5
prefs-bench evaluate --data benchmark --out runs/qwen3-0.6b --max-users 5
```

- `--model` is a Hugging Face id or a local folder. The model is split over all visible GPUs, or `--gpus N`.
- Without `--max-users` and `--dataset` the whole test split runs: 297,434 pairs of a user and an item in six
  datasets. Its 5,952 users are 5,821 distinct ids, because some appear in several datasets. Each pair takes one
  request, or more if a reply has no score. `--max-users 100` takes the users of the published GPT-6 Luna rows.
- Run datasets in parallel as separate commands with `--dataset`, and split one further with `--shard 0/4`, `1/4`, ...,
  all with the same `--out`. Start each combination only once at a time, and use at most one shard per user. The file
  system of `--out` must support hard links.
- **An interrupted run resumes** when you repeat the command. One `--out` folder holds one run: another model path or
  revision, seed, sampling, template, engine option, benchmark version, `--max-users` or number of shards is refused.
  Only the GPUs and the options that fit a model to them (`HARDWARE` in [`saved.py`](prefs_bench/saved.py), such as
  `engine.max_num_seqs`) may change between sessions. A run whose replies were scored by an older rule (`scoring` in
  `run.json`) can be evaluated but not continued.
- **Size:** a 119B model on one 180 GB GPU took 1 to 2 hours per dataset, at about 1,000 output tokens per request.
- `--linked FOLDER` uses the items' original text and reviews, from a local rebuild (the benchmark's `LINKING.md`).

## Models

Settings are small TOML files in [`prefs_bench/models/`](prefs_bench/models/), chosen by the model's name. They say how
to switch reasoning on, after which marker the answer starts, and which sampling and vLLM options to use. A model without
a file uses `default.toml`, its own chat template and its own generation config, which is often enough.

To add a model, change single values with `--set`, or put them in a file and pass `--settings my-model.toml`:

```bash
prefs-bench run ... --set template.reasoning_effort=high --set answer_after="[/THINK]" --set sampling.max_tokens=8192
```

`answer_after` matters most. Models often quote "[[10]]" from the instructions while reasoning, so a score counts only
after the last marker in the reply. A marker directly between quotes or backticks is ignored, and a reply that was cut
off at the token limit gets no score. A marker that the model mentions without quotes can still be mistaken for the real
one. Use `--set answer_after=` for a model that does not reason.

Some models, such as MiMo-V2.6, bring their own Python code. It runs only if you pass `--trust-remote-code`; read the
code first, and pin its version with `--set engine.revision=<commit>` and `--set engine.code_revision=<commit>`.

### Tested versions

`.[vllm]` installs vLLM 0.34.0 and transformers 5.22.2. The other models in this table need another build of vLLM:

| Model | vLLM | transformers |
|---|---|---|
| DeepSeek-V4-Flash, DeepSeek-V4.1-Flash, GLM-5.3-Flash, MiMo-V2.6-Flash, MiMo-V2.6-Pro, MiniMax-M3.1-Flash, Mistral-Small-4, Nemotron-3.5-Super, Qwen3.5-122B, Muse-Glimmer-1.5, GLM-5.3, Step-5-Preview | 0.34.0 | 5.22.2 |
| Inkling-Small | 0.34.0 with the fix [#51951](https://github.com/vllm-project/vllm/pull/51951) applied | 5.22.2 |
| Qwen3.8-Flash-Next | 0.34.0 with the fix [#66461](https://github.com/vllm-project/vllm/pull/66461) applied | 5.22.2 |
| NemoChonk-Nano, NemoChonk-Flash, Inkling-2-Small, Muse-Spark-Open, Hy4, Ergo | 0.36.0rc1.dev322+g254f5daec with [#75326](https://github.com/vllm-project/vllm/pull/75326) applied | 5.27.1 |
| ERNIE-5.5-Flash-Preview | 0.32.0 with Baidu's plugin [vLLM-ERNIE](https://github.com/baidu/vLLM-ERNIE) at `ba322a56` and its fix [#28](https://github.com/baidu/vLLM-ERNIE/pull/28) | 5.19.0 |

vLLM 0.35.0 contains both fixes, but we have not run it.

## Output

`<out>/<dataset>/<split>/part-<i>-of-<n>/` holds:

- `run.json`: settings, scoring rule, benchmark version, and for each session the model path, GPUs, package versions and
  sampling.
- `answers.jsonl`: one row per request with the score (0 to 1, or null), answer, finish reason and token counts:
  `prompt_tokens` (of which `cached_tokens`) and `output_tokens` (of which `reasoning_tokens`).
- `reasoning.jsonl`: the reasoning of each request. After a crash it may hold one that `answers.jsonl` lacks.

`<out>/run-<split>.json` and `<out>/<dataset>/<split>/run.json` hold the settings of the first job that started. Jobs that
start together compare theirs with these.

A pair without a score is requested again, up to `--attempts` times (5), and counts as 0.5 if none succeeds.

`evaluate` prints NDCG@10, AUC and MRR and the number of unscored pairs; give it the same `--max-users` as `run`.

- It names and leaves out datasets with missing pairs or shards, and then labels the mean as partial.
- It stops at files that one run cannot have written: different settings, repeated attempts, scores outside 0 to 1,
  unknown pairs, or another benchmark version than `--data`.
- `--save FILE` also writes 95% intervals. `--predictions FOLDER` writes `<dataset>.parquet` with the scores, which the
  benchmark's `evaluate.py` accepts for runs with all users.

To put the results on the leaderboard, see [Add a model](../docs/leaderboard.md#add-a-model).

Prompts, score parser and metrics are imported from the downloaded benchmark, so they always match its version.

## Test

```bash
pip install ".[test]" && PREFS_BENCH_DATA=benchmark pytest
```

Without `PREFS_BENCH_DATA`, the tests that read the benchmark are skipped. No test needs a GPU.

## License

[MIT](LICENSE)
