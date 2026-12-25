# Runs

`textprefbench run` asks a model for a score from 0 to 10 for every candidate pair of the sampled users: the user's
text profile and the item's description go into the benchmark's scoring prompt (`textprefbench preview` prints it).
`answer_after` is the model's end-of-reasoning marker ([models](models.md)).

```mermaid
flowchart LR
    prompt["prompt"] --> ended{"reply ended<br/>on its own?"}
    ended -->|yes| marker{"answer_after in the reply?<br/>(always, if it is empty)"}
    marker -->|yes| answer["answer: the text after the last marker<br/>(the whole reply if answer_after is empty)"]
    answer --> number{"an [[n]] in the answer?"}
    number -->|yes| score["score: the first [[n]] / 10"]
    ended -->|no: cut at the token limit| left{"attempts left?<br/>(--attempts, 5)"}
    marker -->|no| left
    number -->|no| left
    left -->|yes| prompt
    left -->|no| half["the pair counts as 0.5"]
```

## One folder per run

`--out` holds one run: the same model, settings and benchmark inputs in all datasets, shards and sessions of a split.
It is a [private output](#private-outputs). Repeat the command to resume an interrupted run; pairs that have a score or
no attempts left are not asked again. A command that differs from the saved run of its split is refused:

| Between sessions of a split | Rule |
|---|---|
| model, seed, sampling, template, request fields, inputs, `--max-users`, `--attempts`, number of shards | must match |
| revision | must match by the commit it loads, for a model given by Hub id: pin it from the first session with `--set engine.revision=<commit>`, or, if the branch moved during a run, pin the `model_commit` of its sessions to finish it |
| API root and version: `--base-url`, or `$AZURE_API_BASE` and `$AZURE_API_VERSION` | must match, compared when a command starts a session for that split (below) |
| the GPUs, and the engine options that fit a model to them: `max_num_seqs`, `max_num_batched_tokens`, `gpu_memory_utilization`, `kv_cache_memory_bytes`, `cpu_offload_gb`, `pipeline_parallel_size` | may change |

A model or deployment name means a model at that API root only; final slashes, the default port and the case of the
scheme and host do not count. The root is recorded when the backend starts and compared when a command starts a
session to ask the pairs left: a command that finds its shards complete says so without reaching the endpoint, and the
train and test splits of one `--out` may use different roots. An API run whose sessions do not record their API root
(an earlier version of the package wrote them) is refused: start it again in another folder.

Run datasets in parallel as separate jobs with `--dataset`, and split one further with `--shard i/n`; give all of them
the same `--out`. A shard holds whole users: numbered from 0 in the order they first appear in the candidates, user
k goes to shard k mod n, so n can be at most the number of sampled users.
Each shard has one writer at a time: a second job on the same shard stops at once with the host and process that
hold it. If that job is gone, the lock is taken over automatically on the same host and PID namespace; elsewhere, pass
`--steal-lock`. The file system of `--out` must support hard links. `run` stops cleanly on Ctrl-C and on SIGTERM
(`condor_rm`, eviction), and when the disk or quota of `--out` fills; the saved replies are kept.

## Exit codes

For every command:

| Code | Meaning | Remedy |
|---|---|---|
| 1 | nothing done: a `--check` difference, nothing complete to evaluate or selected, or API requests declined | |
| 2 | an error in the input, also an output (`--out`, `--save`, ...) that cannot be written or is not a valid path | fix the command |
| 3 | stopped, also by a full disk or quota | rerun to resume |
| 70 | a bug | please report it |
| 74 | another operating-system error, such as disk I/O | fix its cause and rerun |
| 141 | a closed output pipe | |

## Files

```
<out>/run-<split>.json                          settings of the first job of the run
<out>/<dataset>/<split>/run.json                settings of the first job of the dataset
<out>/<dataset>/<split>/part-<i>-of-<n>/
    run.json        description and sessions
    answers.jsonl   one row per request
    reasoning.jsonl the reasoning of each request
```

The two reply files are plain files of your own with a single name, created readable by you alone: a symbolic link, a
hard link, a special file or another user's file in their place is refused before either file is changed. A named pipe
or another special file in place of any file of the run, its lock included, is refused before it is read, as is a
symbolic link to nothing in place of the lock; a lock that cannot be read is reported as such, not as another
writer.

`run.json` holds the model, dataset, split, `max_users`, shard, attempts, item text, settings (`answer_after`,
`template`, `sampling`, and for API runs `request` and `retry_request`), the scoring rule, the input digests (`inputs`,
`inputs_sha256`) and the benchmark revision. A profile run records `task` instead of the item text, and its prompt limit
`max_prompt_tokens` (for API runs with `token_estimate`, how tokens were counted). Each session adds when it started,
the model path, the engine options and seed (vLLM), the GPUs, the context length the engine used (`max_model_len`: with
`engine.max_model_len = -1`, the model's own or what fits in GPU memory), the effective sampling, the weights' commit
(`model_commit`, for a model given by Hub id), the endpoint host, API root and Azure API version (API) and the
package versions.

A row of `answers.jsonl` holds `user_id`, `item_id`, `attempt`, `score` (0 to 1, or null), `answer`, `finish_reason`
and the token counts `prompt_tokens` (of which `cached_tokens`) and `output_tokens` (of which `reasoning_tokens`).
A profile run's row holds `tags` (the parsed tag list, or null) instead of `item_id` and `score`. For a user whose
profiler input was shortened ([long profiler inputs](profiles.md#long-profiler-inputs)) it also holds `fitted`: the
prompt's tokens before and after (`tokens`, `fitted_tokens`), the last step reached (`stage`: reviews, details,
short_reviews or ratings_only) and the lengths the review texts and item details were cut to (`review_chars`,
`detail_chars`; null if none of that kind was cut).
`reasoning.jsonl` holds the reasoning of the same request, written first; an API run adds the model the endpoint
named. Both files only grow: a line cut off by a killed job is removed by the next writer and ignored by readers.

## Evaluate

```bash
textprefbench evaluate runs/my-model                       # test split, every dataset of the run
textprefbench evaluate runs/my-model --max-users 100       # the first 100 of the run's users
textprefbench evaluate runs/my-model --save metrics.json --export scores/ --per-user scores/users.csv
```

`evaluate` prints NDCG@10, AUC, MRR, the unscored pairs and the mean output tokens per dataset, then their mean. It
names and leaves out datasets with pairs still to ask or shards not started, and labels the mean as partial. It stops
at files one run cannot have written (repeated attempts, scores outside 0 to 1, pairs outside the shard), at a folder
of the run it cannot read (exit 74) and at a run made with other candidates or another sampling order than `--data`
(for a sample, also other users in that order). It reads stored scores only and never parses a reply again.

`--save` writes the metrics with 95% intervals and the counts, `--export DIR` writes `<dataset>.parquet` with the
scores used (unscored pairs as 0.5), and `--per-user` writes one CSV row per dataset and user. `--ties`, `--metrics`:
see [metrics](metrics.md). `evaluate FILE --candidates CANDIDATES` reads only these two files, prints the means as the
benchmark's former `evaluate.py` did, and saves the same summary with `--save`. Outputs are written through a
temporary file, and one that is an input (also through a link), inside the run folder (also where a link in it
leads) or a predictions file of the folder evaluated, or a file that `--export` writes, is refused. `--export` and
`--per-user` name users: they are [private outputs](#private-outputs). `--per-user users.csv.gz` is compressed as
its name says.

## Private outputs

Replies, profiles, tags, per-user scores, reviews and source ids are private. Every writer of them, command or Python
function, checks its place before its work (before a model loads or a request is sent) and again for each file it
writes:

- never inside the benchmark download, its link output, a Hugging Face cache or the installed package;
- in a clone of the repository, only in a folder git ignores (as the README's are);
- no link inside it that leads out of it;
- new folders are readable by you alone (0700), and so are new files (0600).

| Output | Holds | May go |
|---|---|---|
| run folder: `run --out`, `profile --out` (`store.RunFolder`), with the export `profiles-<split>.parquet` (`profiles.export`) | replies, reasoning, own profiles | by the rules above, also each folder the run writes in it: a dataset folder of `--out` that is the link output, or a link to it, is refused |
| `evaluate --export`, `--per-user` (`results.evaluate(export=...)`) | scores and user ids | by the rules above; each file is checked, and a link out of `--export` is refused |
| `baselines --export` | scores and user ids | by the rules above; two of its files that a link makes one are refused before scoring |
| `tags --out` (`tags.derive`) | item tags, which may quote own profiles | by the rules above ([full study](study.md#item-tags)) |
| `tune --out` (`tune.fit`, `tune.select`) | results; predictions with `--save-predictions` and always on the test split | outside the download, its link output, a Hugging Face cache and the package; with predictions, by all the rules above |
| `link --out` | linked tables with reviews and source ids | by the rules above; empty or an earlier link output |
| `link --raw` downloads and extractions | upstream reviews and source user ids | where `--out` may go, never through a link out of `DIR` ([upstream files](linking.md#upstream-files)) |
| `datasets.write_dataset` | dataset tables with source ids and text | by the rules above but the first: it takes no benchmark |

## Runs of prefs-bench

Folders written by `prefs-bench` 0.1 to 0.3, the runner this package replaces, evaluate as they are: their `run.json`
names the SHA-256 of the `MANIFEST.json` they ran with, and the package knows every published one plus the
unpublished one of the leaderboard's open-weight runs. Runs scored by the first scoring rule (prefs-bench 0.1 and
0.2; no `scoring` key in `run.json`) evaluate but do not resume: start them again in another `--out`. prefs-bench 0.3
is in `benchmark_runner/` at the tag `paper-reproduction` of the repository.

## Leaderboard rows

`textprefbench.llm.results.leaderboard_entry(bench, out)` returns the row of a complete run in the shape of
`reference_results.json`: results per dataset, and the settings the leaderboard shows (model and revision, sampling,
reasoning, attempts, requests, truncated requests, unscored pairs, token counts). For a vLLM run on a local folder,
pass the weights' commit as `revision`. To add the row to the leaderboard, see the repository's
`docs/leaderboard.md`.
