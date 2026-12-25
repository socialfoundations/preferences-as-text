# textprefbench

TextPrefBench asks a model to rank items for 12K users across six Amazon and Goodreads categories, from a text
profile, categorical tags or past interactions. This package downloads the benchmark, scores language models with
vLLM or a Chat Completions endpoint, evaluates runs and prediction files, and reproduces the reference baselines.

[Paper](https://arxiv.org/abs/2612.27582) · [Benchmark on Hugging Face](https://huggingface.co/datasets/acruz/TextPrefBench)
· [Leaderboard](https://socialfoundations.github.io/preferences-as-text/benchmark.html)
· [Code](https://github.com/socialfoundations/preferences-as-text)

## Install

Python 3.11 to 3.13. textprefbench is not on PyPI yet: install it from the root of a clone of the
[repository](https://github.com/socialfoundations/preferences-as-text).

```bash
pip install ./textprefbench            # download, preview, evaluate
pip install "./textprefbench[vllm]"    # score with local GPUs (Linux, NVIDIA)
```

| Extra | Adds | For |
|---|---|---|
| `vllm` | vLLM 0.22 or later | `run` and `profile` with `--backend vllm` |
| `api` | `llm_api_client` | `run` and `profile` with `--backend api` |
| `baselines` | SciPy, scikit-learn, implicit, threadpoolctl | fitted baselines (`clicks_1m`, item ALS, `--refit`) and `tune` |
| `link` | DuckDB | `link rebuild` (the interaction pool) |
| `tags` | sentence-transformers, transformers 4.51.1 or later | the `tags` command and `textprefbench.tags` (item tags) |
| `all` | `api`, `baselines`, `link`, `test` | everything except `vllm` and `tags`, which pull torch |

## Quick start

```bash
textprefbench download
textprefbench preview --dataset amazon_movies_tv
textprefbench run --model Qwen/Qwen3-0.6B --out runs/qwen3-0.6b --max-users 5
textprefbench evaluate runs/qwen3-0.6b
```

`download` fetches the core tables (66 MB) of the tested revision into the Hugging Face cache and checks every file
against `MANIFEST.json`; every later command finds them there. `run` (vLLM, one NVIDIA GPU) scores the 1,500
candidate pairs of the first five sampled test users of each dataset, and resumes when you repeat it. On one A100
this took about three minutes, including the model download. `evaluate` prints NDCG@10, AUC and MRR per dataset.

Without `--max-users`, `run` scores the whole test split: 297,434 candidate pairs in six datasets. The
leaderboard's GPT-6 rows scored only the first 100 sampled test users (`--max-users 100`); a sample of N users is the
first N of any larger one. Run datasets as separate jobs with `--dataset`, and split one further with `--shard 0/4`,
`1/4`, ..., all with the same `--out`. See [runs](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/runs.md) and
[models](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/models.md) for settings, reasoning markers and the tested versions of vLLM.

## Evaluate your own scores

Score every candidate pair of a split, higher is better, and evaluate the scores in Python. `my_model` stands for
your own model: it gets the pairs without their labels and returns one score per pair.

```python
import textprefbench

bench = textprefbench.load()
candidates = bench.candidates("amazon_movies_tv", "test")          # user_id, item_id, label
pairs = candidates[["user_id", "item_id"]]
predictions = pairs.assign(score=my_model(pairs))
per_user, means = textprefbench.evaluate(candidates, predictions)
```

or from a file with the columns `user_id`, `item_id` and `score` (Parquet or CSV):

```bash
textprefbench evaluate predictions.parquet --dataset amazon_movies_tv
textprefbench evaluate predictions/          # a folder of <dataset>.parquet
```

Metrics are averaged over users. Tied scores count as their expected value over all orders. A file that scores only
some users is refused unless you pass `--max-users N` (the first N sampled users) or `--partial`. Fit and tune on the
`train` split; keep test labels out of training and ranking. See [metrics](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/metrics.md) and the
[Python API](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/python-api.md).

## API models

```bash
export TEXTPREFBENCH_API_KEY=...
textprefbench run --backend api --model openai/my-model --base-url https://host/v1 --out runs/my-model --max-users 5
```

The endpoint must be OpenAI-compatible: `openai/<model>`, with `--base-url` for any server or gateway other than
OpenAI's, or `azure/<deployment>`. Before it sends anything, `run` says how many requests it may send and asks you to
confirm (`--yes` without a terminal). See
[API endpoints](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/models.md#api-endpoints) for keys, rate limits and retries.

## More tasks

| Task | Command | Guide |
|---|---|---|
| Write profiles with your own model from the users' reviews, then score with them | `link profiler-inputs`, `profile`, `run --profiles` | [Own profiles](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/profiles.md) |
| Run the whole study with one open-weight model: profiles of both splits, the Text row, item tags, CF and the categorical MLP tuned on train and reported on test | `link rebuild`, `profile`, `run`, `tags`, `tune` | [Full study](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/study.md) |
| Score the reference baselines and compare them with `reference_results.json` | `download --include baselines`, then `baselines --check` (exit 1 on a difference) | [Baselines](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/baselines.md) |
| Use another benchmark revision, a download outside the cache, or no network | `--revision REV`; `--data DIR` or `TEXTPREFBENCH_DATA`; `--offline` or `HF_HUB_OFFLINE=1` (`link --download` and `--backend api` refuse) | [Data](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/data.md) |
| Rebuild the original item text, the reviews behind each profile or the full benchmark from the upstream files | `link items`, `link reviews`, `link rebuild` | [Linking](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/linking.md) |
| Pick metrics and tie modes | `evaluate runs/my-model --metrics auc,ndcg@5 --ties average` | [Metrics](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/metrics.md) |
| Run folders, resuming, exit codes, private outputs; model settings and reasoning markers | `run`, `evaluate` | [Runs](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/runs.md), [Models](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/models.md) |
| Load tables, score and evaluate in Python | `textprefbench.load()` | [Python API](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/python-api.md) |
| Run the tests and make a release | `pytest textprefbench/tests` | [Development](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/development.md) |

## Tested with

| vLLM | torch | transformers | Checks |
|---|---|---|---|
| 0.22.1 | 2.11.0 | 4.57.6 | the GPU tests and a stopped and resumed run; one A100, Python 3.12 (the oldest tested; the extra allows 0.22.0) |
| 0.35.0 | 2.14.0 | 5.25.1 | the GPU tests, the quick start and a stopped and resumed run; one A100, Python 3.12 (the latest release on 2026-12-23) |

[Models](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/models.md#vllm) lists the builds of the leaderboard's open-weight runs.

## Citation

```bibtex
@article{cruz2026description,
  title         = {A Description is Worth a Million Clicks},
  author        = {Cruz, Andr{\'e} F. and Bjerre-Nielsen, Andreas and Kleinberg, Jon and Abebe, Rediet},
  journal       = {arXiv preprint arXiv:2612.27582},
  year          = {2026},
  eprint        = {2612.27582},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  doi           = {10.48550/arXiv.2612.27582},
  url           = {https://arxiv.org/abs/2612.27582}
}
```

## Licence

The code is [MIT](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/LICENSE). The benchmark data has its own terms, stated on the
[dataset card](https://huggingface.co/datasets/acruz/TextPrefBench): our contributions are CC BY 4.0, and source
material keeps its original terms (Goodreads: academic use only, no redistribution).
