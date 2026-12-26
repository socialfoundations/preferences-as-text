# Python API

`import textprefbench` is light: the data layer and the metrics load when first used.

## Data

```python
import textprefbench

bench = textprefbench.load()                       # --data, $TEXTPREFBENCH_DATA, the cache, or a download
bench = textprefbench.load("benchmark", linked="linked", offline=True)
```

| Call | Returns |
|---|---|
| `bench.datasets` | names of the datasets present |
| `bench.candidates(ds, split, max_users=None)` | `user_id`, `item_id`, `label`; the sampled users' rows with `max_users` |
| `bench.profiles(ds, split)` | `user_id`, `profile_text`, `tags`, `writer_model` |
| `bench.history(ds, split)` | `user_id`, `item_id` |
| `bench.items(ds)` | `item_id`, `rating_count` |
| `bench.item_tags(ds, vocabulary)` | Series `item_id` -> five tags |
| `bench.item_descriptions(ds)` | Series `item_id` -> Hub description |
| `bench.cooccurrences(ds)` | `item_id`, `other_item_id`, `n_users` |
| `bench.sample_users(ds, split, n)` | the first n users of the benchmark's sample |
| `bench.pairs(ds, split, max_users=None, shards=1)` | sampled pairs with their shard |
| `bench.reference_results(matched=False)` | `reference_results.json` (or `matched_results.json`) |
| `bench.predictions(ds, name)` | published predictions: `luna`, `luna_hub`, `astra_hub`, `mlp` |
| `bench.item_text(ds)` | with `linked`: Series `item_id` -> original text with community reviews |
| `bench.item_metadata(ds, columns=None)` | with `linked`: `item_id` and the item fields of the full benchmark, e.g. `text_concise` |
| `bench.input_digest(ds, table, split)` | the digest a result records for one input table |
| `bench.profiler_inputs(ds, split)` | with `linked`: Series `user_id` -> profiler input |
| `bench.profile_interactions(ds, split)` | with `linked` from `link profiler-inputs` or a rebuild: each user's profile items |
| `bench.pool(ds)` | with a full rebuild as `linked`: the pool users' interactions |

Every table comes back as a new DataFrame, in file order, after its file is checked against `MANIFEST.json`;
list columns hold Python lists of strings.
`textprefbench.DATASETS` and `textprefbench.SPLITS` list the benchmark's names.

## Metrics

```python
per_user, means = textprefbench.evaluate(candidates, predictions, ties="average")
summary = textprefbench.summarise(candidates, predictions)
```

See [metrics](metrics.md) for every function, metric and tie mode.

## Prompts and parsing

```python
from textprefbench.text import parse, prompts

chat = prompts.scoring_chat("amazon_movies_tv", profile_text, item_text)   # [system, user]
chat = prompts.profiler_chat("goodreads_history_biography", profiler_input)
reasoning, answer = parse.split_reply(reply, "</think>")
score = parse.parse_score(answer)                                          # 0 to 1, or None
tags = parse.profile_tags(answer)
```

## Runs

The commands are thin layers over `textprefbench.llm`. A run in Python:

```python
from textprefbench.llm import results, runner, settings, store, tasks
from textprefbench.llm.backends import StubBackend

options = settings.load("stub", "stub")
task = tasks.score_task(bench, "amazon_movies_tv", "test", max_users=5, shard=(0, 1), linked=False,
                        own_profiles=None)
description = runner.description(bench, "amazon_movies_tv", "test", model="stub", backend="stub", settings=options,
                                 max_users=5, shard=(0, 1), attempts=5)
folder = store.RunFolder("runs/stub", description, runner.planned_session("stub", "stub", options), task.keys(), task,
                         bench=bench)
runner.run([(task, folder)], StubBackend, options)
found = results.evaluate(bench, "runs/stub", "test", ["amazon_movies_tv"])
```

- Other backends: `textprefbench.llm.vllm.VLLMBackend(model, settings, gpus=, seed=, trust_remote_code=)` and
  `textprefbench.llm.api.ChatAPIBackend(model, settings, base_url=, api_key_env=, ca_bundle=, max_rpm=, max_tpm=,
  workers=, timeout_s=, max_requests=, max_consecutive_failures=, flags=)`. The limits are those of the command
  line (`--max-rpm`, `--max-tpm`, `--workers`, `--timeout`, `--max-requests`); `max_consecutive_failures` (20) is the
  number of failures in a row that stops sending. `ca_bundle` names the CA certificates that verify the endpoint,
  and `flags` the options that set its API root and limits, as its messages name them (default: those of the command
  line, such as `--base-url` and `--max-tpm`).
- A backend, `runner.description` and `runner.planned_session` check the settings as `settings.load` does and keep a
  copy as `run.json` stores it (a tuple becomes a list). `backend.settings` and the vLLM engine options
  `backend.engine` give copies, so changing them changes nothing.
- Change the settings (`Settings.update`) before making the run folders and the backend, or `runner.run` refuses the
  run before the model is loaded.
- `runner.run` also refuses a backend whose `backend.planned` (its model, and for vLLM its seed and engine options) is
  not the run folder's `runner.planned_session`.
- Own profiles: `textprefbench.llm.profiles.profile_task`, `export` and `ProfileSet`, with the settings of
  `settings.load(model, backend, task="profile")`: give the task their `max_prompt_tokens` and the `prompt_tokens` of
  the backend that runs it (`count=backend.prompt_tokens`, then `runner.run(work, lambda: backend, options)`).

`results.leaderboard_entry(bench, out)` gives a complete run's leaderboard row.

## Baselines and models

```python
from textprefbench import baselines

scored = baselines.score(bench, "als_alpha40", "amazon_movies_tv", "test")   # candidates, scores, result
checks = baselines.check(bench, ["popularity"], ["amazon_movies_tv"])
```

The models behind them work on DataFrames of benchmark ids: `textprefbench.models.simple` (random, popularity, tag
overlap), `models.als` (fit, fold-in, score, `cap_pool`), `models.item_als`, `models.sampling` (training negatives),
`models.tag_features` and `models.mlp` (`[baselines]` extra). `textprefbench.tags` matches item embeddings to a tag
vocabulary (`[tags]` extra).

## Item tags and tuning

```python
from textprefbench import tags, tune
from textprefbench.llm.profiles import ProfileSet

profiles = ProfileSet("profiles")
embedder = tags.open_embedder()                          # Qwen/Qwen3-Embedding-8B at the benchmark's revision
tags.derive(bench, "amazon_movies_tv", "out/tags", embedder, profiles=profiles)   # item_tags-<split>.parquet, .json
own = tags.TagSet("out/tags")
own.item_tags("amazon_movies_tv", "test")                # item_id -> five tags of the own test vocabulary

grid = tune.grid("cf", max_interactions=1_000_000)       # also cf_default, mlp, popularity, tag_overlap
for config in grid.configs():                            # independent: one process per config is fine
    tune.fit(bench, grid, config, "amazon_movies_tv", "out/study", profiles=profiles, tags=own)
selected = tune.select(bench, grid, "amazon_movies_tv", "out/study", profiles=profiles, tags=own)
rows = tune.collect(bench, "out/study")                  # baselines.Scored rows; baselines.save writes them
```

`tags.vocabulary`, `tags.tag_texts` and `tags.item_tag_table` are the parts of `derive`; `tags.pending` with
`tags.describe_embedder()` runs its checks and lists the splits still to write without loading the model, as the
`tags` command does before the load. `tune.score` scores one config on one split, `tune.inputs` names what it reads.
`bench` needs a link output with the pool for the CF grids. `tune.grid` and `tune.grids` take the
[options for a dataset directory](study.md#options-for-a-dataset-directory) as keywords (`tune.OPTIONS`:
`cap_users="table"`, `matrix_order="sorted"`, `negatives_from="catalogue"`, `heldout_positives=True`), and
`tags.derive(..., items="catalogue")` tags the catalogue.

Every writer of user ids, profiles, replies and tags follows the [rules for private outputs](runs.md#private-outputs).
