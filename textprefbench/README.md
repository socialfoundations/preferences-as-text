# textprefbench

TextPrefBench asks a model to rank items for 12K users across six Amazon and Goodreads categories, from a text
profile, categorical tags or past interactions. This package downloads the benchmark, scores language models with
vLLM or a Chat Completions endpoint, evaluates runs and prediction files, and reproduces the reference baselines.

[Paper](https://arxiv.org/abs/2612.27582) · [Documentation](https://socialfoundations.github.io/preferences-as-text/textprefbench/)
· [Benchmark on Hugging Face](https://huggingface.co/datasets/acruz/TextPrefBench)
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

The whole test split, jobs per dataset or shard, and the comparison with the leaderboard: [score a local
model](https://socialfoundations.github.io/preferences-as-text/textprefbench/score-local/). A model behind an OpenAI-compatible endpoint: [score a web API model](https://socialfoundations.github.io/preferences-as-text/textprefbench/score-api/).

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
`train` split; keep test labels out of training and ranking. See [metrics](https://socialfoundations.github.io/preferences-as-text/textprefbench/metrics/) and the
[Python API](https://socialfoundations.github.io/preferences-as-text/textprefbench/python-api/).

## More tasks

| Task | Command | Guide |
|---|---|---|
| Score an open-weight model on local GPUs and compare it with the reference methods | `run`, `evaluate`, `baselines --runs` | [Score a local model](https://socialfoundations.github.io/preferences-as-text/textprefbench/score-local/) |
| Score a model behind an OpenAI-compatible endpoint (a provider, a gateway or `vllm serve`) | `run --backend api` | [Score a web API model](https://socialfoundations.github.io/preferences-as-text/textprefbench/score-api/) |
| Write profiles with your own model from the users' reviews, then score with them | `link profiler-inputs`, `profile`, `run --profiles` | [Own profiles](https://socialfoundations.github.io/preferences-as-text/textprefbench/profiles/) |
| Run the whole study with one open-weight model: profiles of both splits, the Text row, item tags, CF and the categorical MLP tuned on train and reported on test | `link rebuild`, `profile`, `run`, `tags`, `tune` | [Full study](https://socialfoundations.github.io/preferences-as-text/textprefbench/study/) |
| Score the reference baselines and compare them with `reference_results.json` | `download --include baselines`, then `baselines --check` (exit 1 on a difference) | [Baselines](https://socialfoundations.github.io/preferences-as-text/textprefbench/baselines/) |
| Use another benchmark revision, a download outside the cache, or no network | `--revision REV`; `--data DIR` or `TEXTPREFBENCH_DATA`; `--offline` or `HF_HUB_OFFLINE=1` (`link --download` and `--backend api` refuse) | [Data](https://socialfoundations.github.io/preferences-as-text/textprefbench/data/) |
| Rebuild the original item text, the reviews behind each profile or the full benchmark from the upstream files | `link items`, `link reviews`, `link rebuild` | [Linking](https://socialfoundations.github.io/preferences-as-text/textprefbench/linking/) |
| Pick metrics and tie modes | `evaluate runs/my-model --metrics auc,ndcg@5 --ties average` | [Metrics](https://socialfoundations.github.io/preferences-as-text/textprefbench/metrics/) |
| Run folders, resuming, exit codes, private outputs; model settings and reasoning markers | `run`, `evaluate` | [Runs](https://socialfoundations.github.io/preferences-as-text/textprefbench/runs/), [Models](https://socialfoundations.github.io/preferences-as-text/textprefbench/models/) |
| Load tables, score and evaluate in Python | `textprefbench.load()` | [Python API](https://socialfoundations.github.io/preferences-as-text/textprefbench/python-api/) |
| Run the tests and make a release | `pytest textprefbench/tests` | [Development](https://socialfoundations.github.io/preferences-as-text/textprefbench/development/) |

## Tested with

| vLLM | torch | transformers | Checks |
|---|---|---|---|
| 0.22.1 | 2.11.0 | 4.57.6 | the GPU tests and a stopped and resumed run; one A100, Python 3.12 (the oldest tested; the extra allows 0.22.0) |
| 0.35.0 | 2.14.0 | 5.25.1 | the GPU tests, the quick start and a stopped and resumed run; one A100, Python 3.12 (the latest release on 2026-12-23) |

[Models](https://socialfoundations.github.io/preferences-as-text/textprefbench/models/#vllm) lists the builds of the leaderboard's open-weight runs.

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
