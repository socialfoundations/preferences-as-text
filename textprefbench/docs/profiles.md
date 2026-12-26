# Write your own profiles

The published profiles were written by GPT-5 (test users) and GPT-5 mini (train users) from each user's own
reviews. `textprefbench profile` writes them again with a model of your choice, and `run --profiles` scores with
them.

```bash
textprefbench link profiler-inputs goodreads_mystery_thriller_crime --raw sources --out linked --download
textprefbench profile --model M --linked linked --out profiles --dataset goodreads_mystery_thriller_crime \
    --split train --max-users 20
textprefbench run --model M --profiles profiles --out scores --dataset goodreads_mystery_thriller_crime \
    --split train --max-users 20
textprefbench evaluate scores --split train
```

`M` is a model id, such as `Qwen/Qwen3-0.6B`. The first command downloads the upstream files of that dataset (about
6 GB, 25 GB on disk; `textprefbench link sources` prints the sizes) and rebuilds the profiler inputs. `profile` needs
a context of at least the longest prompt plus `sampling.max_tokens`; 116,384 tokens covers every user with the
defaults ([prompt length](#prompt-length)).

## Profiler inputs

A profiler input is the text a profile writer reads: the user's profile reviews, oldest first, each with the item's
short description and the user's rating. `link profiler-inputs` rebuilds them from the upstream Goodreads or Amazon
files and checks them against the reference ([rebuild from upstream files](linking.md)); they are local copies of the
source data, keep them private. `textprefbench preview --profiler --linked linked` prints the first chat.

## Prompt length

A profiler prompt holds all of a user's profile reviews, so it is much longer than a scoring prompt. Tokens per
prompt with the Qwen3 tokenizer (chat template included), train / test users:

| Dataset | Users | Median | Longest | Over 32,768 | Over 131,072 |
|---|---|---|---|---|---|
| amazon_movies_tv | 992 / 990 | 5,556 / 6,182 | 727,699 / 154,663 | 64 / 60 | 6 / 2 |
| amazon_toys_games | 992 / 995 | 4,177 / 4,185 | 74,560 / 161,732 | 9 / 11 | 0 / 1 |
| amazon_digital_music | 986 / 985 | 5,391 / 5,080 | 521,529 / 262,434 | 67 / 59 | 8 / 8 |
| goodreads_fantasy_paranormal | 994 / 997 | 7,957 / 7,649 | 353,375 / 422,406 | 104 / 110 | 7 / 12 |
| goodreads_history_biography | 992 / 986 | 7,491 / 6,777 | 190,040 / 179,578 | 93 / 63 | 11 / 3 |
| goodreads_mystery_thriller_crime | 999 / 999 | 6,831 / 6,480 | 211,897 / 195,407 | 66 / 80 | 4 / 8 |

- Engine length: `profile` loads the vLLM engine with `max_model_len = -1`, the model's own context or the longest
  that fits in GPU memory (the `[profile.engine]` table of `default.toml`, applied over the package's settings file
  of the model). `run` keeps the engine length of the settings, 32768 in `default.toml`. Sampling is the same for
  both tasks.
- Refusal: before the first request, `profile` refuses prompts (once shortened) longer than the engine's length minus
  `sampling.max_tokens` and names the `--set max_prompt_tokens=N` and `--set engine.max_model_len=N` that fit;
  `max_prompt_tokens` plus `sampling.max_tokens` holds every prompt.
- Fixed settings: until a shard's first session is saved, the same `--out` takes such new settings; after that they
  are fixed for it. With `max_model_len = -1` the context depends on the GPUs (and `gpu_memory_utilization`), so
  resume on GPUs that give at least the context of the earlier sessions, or start again in a new `--out`.
- Precedence: a file given with `--settings` replaces the package's file for the model (`default.toml` still applies
  first) and applies over these defaults for both tasks, so its `[engine] max_model_len` also sets the length for
  `profile`; it may hold its own `[profile.*]` tables for `profile` only. `--set profile.engine.max_model_len=N` sets
  a value for `profile` only and keeps the package's file.

## Long profiler inputs

A prompt over `max_prompt_tokens` (100,000 by default; 0: no limit) has its profiler input shortened until it fits.
On the benchmark this concerns 110 of the 11,907 users of both splits with the Qwen3 tokenizer (0.9%; at most 15 of
the about 990 users of a split). The input is cut in this order:

| Step | Cut | Down to |
|---|---|---|
| 1 | the user's review texts | 500 characters |
| 2 | the item details after title and author or brand (genres and summary; categories, price, features and description) | nothing |
| 3 | the review texts | nothing |
| 4 | the reviews' likes and comments, or helpful votes and "Verified purchase" | nothing |

Each step cuts every text of its kind to one common length, the largest that fits, so only the longest texts are
shortened; a cut ends at a word, with "...", and a price is kept whole or left out. The summary statistics and the line
of every reviewed item, with its title, author or brand and the user's rating, always stay; nothing is cut from the end.
Each item line marks once what is left out:

- details cut to 30 characters: `Genres: fantasy, science fiction, classics | Summary: Set on ...` becomes
  `Genres: fantasy, science...` (its "..." also stands for the summary);
- details cut to nothing: `Title: Dune | Author(s): Frank Herbert | Genres: ...` becomes
  `Title: Dune | Author(s): Frank Herbert ...`;
- review text cut to nothing: `User's Review: A long review ... | Likes: 3 | Comments: 1 | User rating: 4 (out of 5)`
  becomes `User's ... | Likes: 3 | Comments: 1 | User rating: 4 (out of 5)`.

If even the last form is too long, `profile` refuses the command before any request and names the user and the limit
it needs; `--set max_prompt_tokens=N` then raises the limit for that split. The limit is part of the run's settings,
and the answer rows of a shortened input hold `fitted` ([runs](runs.md#files)). `preview --profiler` shows the
shortened chat. The published profiles were written from inputs not shortened this way.

Token counts: the vllm backend counts with the model's tokenizer; the api and stub backends estimate UTF-8 bytes / 4.4
(`token_estimate` in `run.json`), so for them the limit is approximate. In its last form the longest benchmark prompt
(1,830 items) has 95,164 Qwen3 tokens.

## Profile runs

`profile` takes the backend options of `run` and stores its replies the same way ([runs](runs.md)), with
`task: "profile"` in `run.json`. The tags are the comma-separated list in the last bracketed line of the answer;
a reply without such a list, cut at the token limit, or refused gets no profile and is asked again, up to
`--attempts` times. Each command exports a dataset once every sampled user is settled:

```
<out>/<dataset>/profiles-<split>.parquet    user_id, profile_text, tags, writer_model (sampling order)
<out>/<dataset>/profiles-<split>.json       writer, settings, prompt and input digests, n_users, n_failed,
                                            n_fitted and `fitted` (the users with shortened inputs)
```

`profile_text` is the whole answer, tag line included, cleaned as the published profiles were: invisible characters
removed, no-break spaces as spaces, and a tag list written as a JSON array (`["a", "b"]`) as the plain list `[a, b]`.
Users without a profile after all attempts get no row and count in `n_failed`. With shards, the job that finishes
last exports.

## Scoring with your own profiles

`run --profiles DIR` reads `<dataset>/profiles-<split>.parquet` from a profile run folder or any folder of such files
(columns `user_id`, `profile_text`, `tags`, `writer_model`; other columns are ignored). Each `tags` list must be as the
released tag rule writes it (`textprefbench.text.parse.normalise_tag_list`: invisible characters removed, stripped, no
empty tags or repeats), as in the published and exported profiles; other lists are refused. Every sampled user needs a
profile: use the same `--split` and a `--max-users` no larger than the profile run's. The run records the table's
content digest and the writer, so a run with other profiles needs another `--out`.

Tags and tuning need your own profiles of every user of both splits: see
[run the full study](study.md#profiles-of-both-splits).
