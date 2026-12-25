# Full study

The paper compares three representations of each user: text (an LLM scores items from the user's profile),
interactions (collaborative filtering) and categorical tags (an MLP on profile and item tags), with popularity as a
reference. With one open-weight model, the package runs the whole study on TextPrefBench: it writes the profiles,
scores with them, builds the tags from them, and tunes CF and the MLP on the train split.

```bash
pip install "./textprefbench[vllm,link,tags,baselines]"                # in a clone: scoring, rebuild, tags, fits
textprefbench link rebuild all --raw R --out L --download              # pool, item text, profiler inputs
textprefbench profile --model M --linked L --out P --split train       # and again with --split test
textprefbench run --model M --linked L --profiles P --out S            # the Text row
textprefbench tags --linked L --profiles P --out T --dataset D         # one GPU job per dataset
textprefbench tune grid --linked L --profiles P --tags T --out O --parts 20 > fits.txt   # one job per line
textprefbench tune select --linked L --profiles P --tags T --out O
textprefbench tune collect --linked L --out O --runs text_M=S --save study.json
```

`--download` fetches the upstream files that `R` does not hold yet (about 165 GB with archives; [linking](linking.md)).

`profile` shortens the profiler inputs of prompts over 100,000 tokens, so every user fits a context of that limit
plus the model's `sampling.max_tokens` ([own profiles](profiles.md)). With a shorter context, `profile` refuses a
dataset before any request if a prompt does not fit; lower the limit then (`--set max_prompt_tokens=N`), which
shortens more users (6.6% of the users have prompts over 32,768 tokens).

The Text row scores with the items' original text and up to five community reviews (`run --linked`), as in the
paper; without `--linked` it would use the Hub descriptions (the leaderboard's "Hub only" rows). `evaluate S`
summarises the run on its own.

## Profiles of both splits

Tags and tuning need an own profile for every user of both splits: the train vocabulary comes from the train users'
tags, the test vocabulary from the test users' tags, and the MLP of the test split reads both. `tags` and `tune`
refuse a profile set that misses users and name the fix. Train tuning needs the train split only: `tags --split
train`, then `tune grid` and `tune fit`, can run before the test profiles exist; `tune select` needs both. A user
whose reply never yields a tag list (cut at the token limit, a refusal, no bracketed list) usually needs more
`--attempts` or a larger `--set sampling.max_tokens`; both are settings of the profile run, so profile again into a
new `--out`. If some users still fail, `--allow-missing-profiles` lets `tags` and `tune` go on: those users add no
tags to the vocabulary and get an empty tag list (tag overlap 0, all-zero MLP user features). The number of such
users is recorded in the item tags' provenance and the result files. `run --profiles` still needs a profile for
every user it samples.

## Item tags

`textprefbench tags` makes the categorical representation from the profiles of `--profiles` (the published ones
without it):

- user tags: the profiles' `tags` (the last bracketed list of each answer, as `profile` parses it);
- vocabulary of a split: the sorted distinct tags of that split's profiles;
- item tags: for every catalogue item, the K = 5 tags of the vocabulary most similar by cosine, most similar first,
  with Qwen/Qwen3-Embedding-8B at the revision of the benchmark's item tags (`--embedder`, `--embedder-revision`);
- item text: the text the paper embedded. Goodreads: the item text with up to five community reviews (`text_full`).
  Amazon: the concise text (`item_metadata.text_concise`) with the first three of those reviews
  (`AmazonProduct.describe(concise=True, max_reviews=3)` of the paper). Both are the clean release rendering.

Items are embedded with the paper's instruction prompt, in blocks of `--batch-size` (50) items in item id order.
Output, per dataset and split:

```
T/<dataset>/item_tags-<split>.parquet    item_id, vocabulary, tags: the benchmark's item_tags columns
T/<dataset>/item_tags-<split>.json       profiles digest and writer, embedder, revision and snapshot commit, k,
                                         batch size, item text digests, vocabulary size and digest, the Parquet's
                                         table digest, device, dtype
```

Tags of own profiles may quote their text: as `run --out`, `T` must be outside a clone of the repository or a folder
git ignores, and its new folders and tag tables are readable by you alone; where every dataset writes (its files,
lock and `.work` checkpoint folder) is checked before the embedder loads, and a dataset with nothing left to write
is not touched. `--split` derives one vocabulary at a time. Item embeddings are checkpointed in `T/<dataset>/.work`,
which the run that writes the last vocabulary removes (one left by a job stopped just after that write can be
deleted). A stopped job resumes and a rerun with the same inputs keeps the files (a Parquet that is not the table its .json names is derived
again, and refused by `--tags` and `TagSet`; one that cannot be read stops the command and is kept); other inputs or
settings need another `--out` (both vocabularies need the same `--k`, embedder and batch size). The package reads own
tags through `--tags T` (`TagSet` in Python);
`TagSet(T).table(dataset)` gives both vocabularies in the layout of the benchmark's `item_tags` table.

With the published profiles, `tags` derives the published vocabularies again, but its item tags are not the
published ones: those came from the paper's tag files (vocabularies of the paper's parsed tags, then repaired and
normalised), Goodreads items were embedded on the paper's raw text, and three Amazon vocabularies were derived on
text before the clean rules, with a tag map applied afterwards. The blocks also hold other items than the paper's
(item id order, not database order), and GPU numerics differ.

## Tuning

`tune` fits every point of a grid on the train split (the paper's validation users), selects the best, fits it on
the test split and reports it. Grids, from the paper's job files (`scripts/jobs/<dataset>/`):

| Grid | Points | Values | Job files |
|---|---:|---|---|
| `cf-<cap>` | 154 | factors 10, 25, 50, 100, 250, 500, 1000; regularization 0.01, 0.1; alpha 0.4, 1, 4, 10, 40, 100, 400, 1000, 4000, 10000, 40000; 100 iterations | `3-*CF_grid-search_train-interactions-ablation{,-expanded-alpha-search}_validation.json` |
| `cf_default-<cap>` | 1 | factors 100, regularization 0.01, alpha 1, 15 iterations | `4-*CF_default-hyperparams_*_test.json` |
| `mlp` | 160 | hidden (32), (64), (128), (64, 32); alpha 1e-4, 1e-3, 1e-2, 0.1, 1; negatives per positive 5, 10, 20, 50; popularity-weighted (T = 1.2) or uniform negatives | `3-*SupervisedTabular_v2_unclustered-mlp_validation.json` |
| `popularity`, `tag_overlap` | 1 | no settings | |

The cap is the number of pool interactions CF trains on: 100,000 and 1,000,000 by default, as in Table 1
(`--max-interactions`, repeatable; `none` for the whole pool; the paper's scaling figures used 1,000 to 10,000,000).
`tune fit` fits one cap (1,000,000 by default). With the default caps, `tune select` skips (with a note) a cap
without results when the other cap has them.
CF is the `clicks_1m` path of the baselines: whole pool users in a seeded random order up to the cap, the evaluated
users' history folded in. The MLP is the benchmark's categorical MLP (learning rate 1e-3, at most 500 epochs, early
stopping on 10%, both classes weighted equally, one thread). Every fit uses seed 0.

### Selection

Per dataset and grid, the config with the highest mean NDCG@10 over all train users (per-user metrics, ties
averaged), ties to the first config in grid order; CF is selected separately per cap. This is the paper's rule for
Table 1 (`summarize_best_results.py --selection-metric user_wise_ndcg_at_10`, per training cap). `--metric` picks
another column. `tune grid` and `tune fit` take `--ties numpy-2.3.5`, which applies NumPy 2.3.5's tie order to the
benchmark's candidate row order (sorted by item id), not the paper's order; `tune select` and `tune collect` use the
tie mode of the results. A later `tune select` replaces the selection of the grid and dataset.

### Running a grid

- `tune grid` prints one `textprefbench tune fit` command per config, or with `--parts N` one per part of each grid
  and dataset. `--json` prints each as a JSON object with its `dataset`, `grid` and `argv`: a config's adds its
  `config_id`, `grid_index` and `config`; a part covers several configs and adds only its `part`. It checks `--out` as `tune fit`
  does and the inputs of every grid first (the cf grids need `--linked` with the pool).
- Each `tune fit` command writes its own result files and can run anywhere, in any order; a rerun keeps finished
  results (with `--save-predictions`, those whose predictions file is there unchanged). A result file it must write
  but cannot (a folder in its place, or in a folder you cannot write) stops `tune fit` and `tune grid` before the
  first fit or command.
- `tune select` refuses until every config has a result (`--partial`: selects among those present), then fits the
  chosen config on the test split.
- `tune collect` prints one table per metric (test means, train means in brackets). `--runs text_<name>=DIR` adds
  text runs. `--save` writes the rows in the shape of `reference_results.json` (`"rows": "study"`), each with how its
  config was chosen (`selection`); the study rows of one file, those saved before included, have one tie mode. A
  folder under `--out` or `--runs` that cannot be read stops it (exit 74) before anything is saved.

```
O/<grid>/<dataset>/train/<config id>.json   one per config (--save-predictions: also <config id>.parquet)
O/<grid>/<dataset>/selected.json            the ranking on train and the chosen config
O/<grid>/<dataset>/test/<config id>.json    the chosen config on the test split, with its .parquet
```

`<grid>` is the method, the training cap for CF (`cf-1000000`, `cf-all`) and a `--seed` other than 0
(`mlp-seed123`), so that the grids of each seed keep their own selection in one `--out`. The predictions name users:
with them (`--save-predictions`, `select`), `O` must be outside a clone of the repository or a folder git ignores,
and they are readable by you alone.

A result file names its grid point (`config`, `config_id`, `grid_index`) and its grid (`grid_sha256`: the method, the
fixed values and the axes in their order, which sets the grid indices and so breaks ties), the digest of every table
it read (`inputs`, own profiles and tags as `own:` digests), the profiles' writer model and the tags' embedder, the
tie mode, unrounded means and the summary (AUC, NDCG@10, MRR, Recall@10, with 95% intervals), and the software and
CPU of the fit. Results with other inputs refuse to mix: `select` names the inputs that differ.

## Differences from the paper

- Training pairs of the MLP. Train split: the train users' history items are the positives, and their candidates are
  never drawn as negatives; the paper also excluded every other held-out item of those users, which the benchmark
  does not publish. Test split: the positives are the history items of train and test users plus the train users'
  positive candidates; the paper used every interaction of its validation users (history and all held-out items) as
  positives. So the test MLP trains on fewer positive pairs than the paper's (on the paper's Goodreads History and
  Movies & TV data, 46,867 and 46,185 instead of 65,912 and 60,012). This is the benchmark's rule by design: the
  published rows of `categorical_mlp` use it, and the held-out items are not part of the benchmark.
- The negatives are drawn from the benchmark's items, not the whole catalogue (the benchmark publishes no other
  items).
- Seed 0 for every fit (the paper: 123), the benchmark's cap draw and matrix order for CF: CF numbers differ from the
  paper's also on its data.
- Item tags: k = 5 as the paper, on the clean release text and in item id order (see above).
- Users without an own profile are refused, or with `--allow-missing-profiles` kept without tags; the paper's jobs
  left such users out of every model (`data_filter_users_without_profiles`).
- Profiler inputs over 100,000 tokens are shortened; the published profiles were written from inputs not shortened
  this way.

## Costs

| Step | Work | Where |
|---|---|---|
| `link rebuild all` | about 10 minutes from local upstream files, about 165 GB with archives | CPU, local disk |
| `profile` | about 12,000 users (six datasets, two splits) | GPU |
| `run` | 297,434 pairs (six test splits) | GPU |
| `tags` | 42,000 to 104,000 items per dataset with an 8B embedder (Digital Music: about 80 minutes) | GPU, one job per dataset |
| `tune fit` | CF 154 x 2 caps x 6 datasets = 1,848 fits; MLP 160 x 6 = 960 one-thread fits; 24 more (CF defaults, popularity, tag overlap) | CPU |
| `tune select` | one test fit per dataset and grid: 42 | CPU |

The full CF sweep of the scaling figures (nine caps) is 8,316 fits.
