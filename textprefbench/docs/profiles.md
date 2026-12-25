# Own profiles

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
6 GB, 25 GB on disk; `textprefbench link sources` prints the sizes) and rebuilds the profiler inputs.
The prompts of these 20 users reach 21,073 tokens (Qwen3 tokenizer), so `profile` needs a model with a context of at
least 37,457 tokens with the default `sampling.max_tokens` of 16,384, such as Qwen3 (40,960). Other datasets and
more users need more ([prompt length](#prompt-length)); prompts over 100,000 tokens are shortened ([long profiler
inputs](#long-profiler-inputs)), so a context of 100,000 tokens plus the model's `sampling.max_tokens` is enough for
every user: 116,384 with the default, more for the package's model files that set 32,768 or 65,536.

## Profiler inputs

A profiler input is the text a profile writer reads: the user's profile reviews, oldest first, each with the item's
short description and the user's rating. `link profiler-inputs` rebuilds them from the upstream Goodreads or Amazon
files and checks them against the reference ([linking](linking.md)); they are local copies of the source data, keep
them private. `textprefbench preview --profiler --linked linked` prints the first chat.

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
| 1 | the user's review texts | 500 characters (the paper's profiles used reviews of at least 500 characters) |
| 2 | the item details after title and author or brand (genres and summary; categories, price, features and description) | nothing |
| 3 | the review texts | nothing |
| 4 | the reviews' likes and comments, or helpful votes and "Verified purchase" | nothing |

Each step cuts every text of its kind to one common length, the largest that fits, so only the longest texts are
shortened; a cut ends at a word (inside a first word longer than the cap), with "...". The item details keep their
parts (such as genres, then summary) whole and in order. Then either the next part is cut in its text after the
label, and its "..." also stands for the parts after it (`Genres: fantasy,...`), or " ..." follows the last part
kept (`Title: Dune | Author(s): Frank Herbert ...` when no detail is left). A price is kept whole or left out. Each
item line marks what is left out once: the " ..." of an item with no detail left also stands for its review parts
left out (the text, the short fields of step 4), and otherwise "..." comes before the fields that stay (`User's ...
| User rating: 4 (out of 5)`).
The summary statistics and the line of every reviewed item, in order, with its title, author or brand and the
user's rating, always stay; nothing is cut from the end. If even the last form is too long, `profile` refuses the
command before any request (no dataset is profiled) and names the user and the limit it needs. In that form the
longest benchmark prompt (a user of amazon_movies_tv train with 1,830 items) has 95,164 tokens with the Qwen3
tokenizer, and 94,693 to 97,243 with those of DeepSeek V4.1, Llama 3.3 and Gemma 4; a model whose tokenizer needs more
than the limit needs `--set max_prompt_tokens=N` for that split.

The vllm backend counts tokens with the model's tokenizer. The api and stub backends estimate them as UTF-8 bytes
/ 4.4, the median bytes per Qwen3 token of the benchmark's longest profiler prompts (`token_estimate` in `run.json`;
112 users shortened), so for them the limit is approximate: the shortened prompts have 92,686 to 126,403 Qwen3
tokens. The limit is part of the run's settings, and the answer rows of a shortened input hold `fitted`
([runs](runs.md)). `preview --profiler` shows the shortened chat (counted with the model's Hugging Face tokenizer for
vllm with `--model`, else estimated). The published profiles were written from inputs not shortened this way (the
paper's API client cut the end of the few prompts over the model's input limit).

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

## Scoring with own profiles

`run --profiles DIR` reads `<dataset>/profiles-<split>.parquet` from a profile run folder or any folder of such
files (columns `user_id`, `profile_text`, `tags`, `writer_model`; other columns are ignored). Each `tags` list must be as the released tag rule
writes it (`textprefbench.text.parse.normalise_tag_list`: invisible characters removed, stripped, no empty tags or
repeats), as in the published and exported profiles; other lists are refused. Every sampled user needs a profile: use
the same `--split` and a `--max-users` no larger than the profile run's. The run records the table's content digest
and the writer, so a run with other profiles needs another `--out`.

Tags and tuning need own profiles of every user of both splits: see [full study](study.md#profiles-of-both-splits).
