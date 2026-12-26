# Score a local model

`textprefbench run` loads an open-weight model with vLLM on the local GPUs and asks it for a score of every
candidate pair. This guide scores five users of two datasets with Qwen3-0.6B and compares the run with the reference
methods.

```mermaid
flowchart LR
    install["pip install<br/>./textprefbench[vllm]"] --> download["download<br/>(66 MB, once)"]
    download --> run["run --model M --out R"]
    run -->|"stopped (exit 3): run it again"| run
    run --> evaluate["evaluate R"]
    evaluate --> compare["baselines --runs text_M=R"]
```

## Install and download

From the root of a clone of the repository ([install](../README.md#install)), on Linux with an NVIDIA GPU:

```bash
pip install "./textprefbench[vllm]"
textprefbench download
textprefbench run --backend stub --out runs/stub --max-users 5     # no GPU or model: stub scores, to try the commands
```

## Score

```bash
textprefbench run --model Qwen/Qwen3-0.6B --dataset amazon_movies_tv --dataset goodreads_history_biography \
    --max-users 5 --out runs/qwen3-0.6b
```

The model comes from the Hugging Face Hub. Each user has up to 50 candidates; here that makes 500 pairs. `run` prints
the settings it uses, then one progress line per dataset (shortened here):

```
Settings from default.toml only: Settings(answer_after='</think>', ..., sampling={'max_tokens': 16384}, ...)
Model loaded in 110 s on 1 x NVIDIA A100-SXM4-80GB
[goodreads_history_biography] 250/250 pairs, 26.89/s, 11047 output tokens/s, 0 of 250 replies without score, 0.0 h left
```

On one A100, Qwen3-0.6B scores 15 to 27 pairs per second. Ctrl-C stops the run with `stopped; saved work is kept:
rerun the command to resume` and exit code 3, as do SIGTERM and a full disk. The same command then asks only the
pairs left, and on a complete folder prints `amazon_movies_tv: already complete (250 pairs)`. Which options may change
between sessions: see [one folder per run](runs.md#one-folder-per-run).

## Evaluate and compare

```bash
textprefbench evaluate runs/qwen3-0.6b
textprefbench baselines --runs text_qwen3-0.6b=runs/qwen3-0.6b --dataset amazon_movies_tv \
    --dataset goodreads_history_biography
```

An example of what `evaluate` prints (sampling makes every run a little different):

| Dataset | Users | NDCG@10 | AUC | MRR | Unscored | Output tokens |
|---|---:|---:|---:|---:|---:|---:|
| amazon_movies_tv | 5 | 0.2461 | 0.5677 | 0.4428 | 0 | 393 |
| goodreads_history_biography | 5 | 0.2528 | 0.5880 | 0.4743 | 0 | 411 |
| Mean of 2 | | 0.2494 | 0.5779 | 0.4585 | | |

| Output | Meaning |
|---|---|
| `evaluate --save runs/metrics.json` | the same metrics with 95% intervals |
| `baselines` | NDCG@10, AUC and MRR of the reference methods with the run as one more row, `qwen3-0.6b`; it fetches the baseline files it needs, and several `--runs` go into one table |
| a mean marked `(5 users)` | over fewer users than the rest of its column, so not comparable with it: score `--max-users 100` and add `--matched` to compare on the same users ([sampling order](data.md#sampling-order)) |
| the leaderboard's open-weight rows | on the [website](https://socialfoundations.github.io/preferences-as-text/benchmark.html) and in `bench.reference_results()`, not in `baselines` |

## Larger runs

| Goal | Command |
|---|---|
| the whole test split (297,434 pairs in six datasets) | leave out `--max-users` and `--dataset` |
| the users of the leaderboard's GPT-6 rows | `--max-users 100` ([sampling order](data.md#sampling-order)) |
| one job per dataset | `--dataset NAME` in each job, the same `--out` |
| one dataset over several jobs | `--shard 0/4`, `--shard 1/4`, ... with the same `--out` |
| a model over several GPUs | `--gpus N` (default: every visible GPU) |

## When `run` stops or refuses

| Message | Fix |
|---|---|
| asks you to set `answer_after` | the model's end-of-reasoning marker: `--set answer_after=...`, or `--set answer_after=` for a model that does not reason ([models and settings](models.md#settings)) |
| most replies were cut at the token limit | `--set sampling.max_tokens=N` with a larger N |
| prompts longer than `engine.max_model_len` | `--set engine.max_model_len=N` with the length it names ([vLLM](models.md#vllm)) |
| a shard is held by another job | the host and process it names; `--steal-lock` once that job is gone ([runs](runs.md#one-folder-per-run)) |

The run folder holds the model's replies about real users: keep it private and out of git
([private outputs](runs.md#private-outputs); [files](runs.md#files) lists what it holds).
