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

## Own profiles

Write profiles with your own model from the users' reviews, then score with them:

```bash
textprefbench link profiler-inputs goodreads_mystery_thriller_crime --raw sources --out linked --download
textprefbench profile --model M --linked linked --out profiles --dataset goodreads_mystery_thriller_crime \
    --split train --max-users 20
textprefbench run --model M --profiles profiles --out scores --dataset goodreads_mystery_thriller_crime \
    --split train --max-users 20
textprefbench evaluate scores --split train
```

`M` is a model id, such as `Qwen/Qwen3-0.6B`. The first command downloads the upstream files of that dataset (about
6 GB, 25 GB on disk; `textprefbench link sources` prints the sizes) and rebuilds the profiler inputs. Profiler prompts
hold all of a user's reviews, so `profile` needs a long context; it shortens prompts over 100,000 tokens (0.9% of
the users; [long profiler inputs](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/profiles.md#long-profiler-inputs)). See
[own profiles](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/profiles.md) and [linking](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/linking.md).

## Full study

The paper's whole study with one open-weight model: `link rebuild`, then `profile` for both splits, `run` with those
profiles (the Text row), `tags` from them, and `tune` for CF and the categorical MLP, tuned on the train split and
reported on the test split. See [full study](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/study.md).

## Baselines

```bash
textprefbench download --include baselines
textprefbench baselines --check
```

`baselines` scores the reference methods (random, popularity, tag overlap, two ALS models, the categorical MLP and
the published language-model files); `--check` compares them with `reference_results.json` and exits with 1 if one
differs. See [baselines](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/baselines.md).

## Data versions

The package pins the benchmark revision it was tested with (`textprefbench --version` names it). `--revision` takes
another branch, tag or commit with a warning. `--data DIR` or `TEXTPREFBENCH_DATA` points at a download outside the
cache, `--offline` or `HF_HUB_OFFLINE=1` keeps every command off the network (`link --download` and `--backend api`
then refuse to start). A run records the digests of the files
and prompts it used, so a later revision that only adds results keeps it valid. See [data](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/data.md).

## Tested with

| vLLM | torch | transformers | Checks |
|---|---|---|---|
| 0.22.1 | 2.11.0 | 4.57.6 | the GPU tests and a stopped and resumed run; one A100, Python 3.12 (the oldest tested; the extra allows 0.22.0) |
| 0.32.0 | 2.13.0 | 5.19.0 | open-weight runs on the leaderboard |
| 0.34.0 | 2.14.0 | 5.22.2 | open-weight runs on the leaderboard |
| 0.35.0 | 2.14.0 | 5.25.1 | the GPU tests, the quick start and a stopped and resumed run; one A100, Python 3.12 (the latest release on 2026-12-23) |
| 0.36.0rc1.dev322 | 2.14.0+cu132 | 5.27.1 | open-weight runs on the leaderboard |

[Models](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/models.md) lists which
leaderboard model needed which build.

## Documentation

[Data](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/data.md) · [Runs](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/runs.md) · [Models](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/models.md) · [Own profiles](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/profiles.md) ·
[Metrics](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/metrics.md) · [Linking](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/linking.md) · [Baselines](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/baselines.md) ·
[Full study](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/study.md) · [Python API](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/python-api.md) · [Development](https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/docs/development.md)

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
