# Data

## Parts and versions

The benchmark is the Hugging Face dataset [`acruz/TextPrefBench`](https://huggingface.co/datasets/acruz/TextPrefBench).
`textprefbench download` fetches it in parts:

| Part | Size | Holds |
|---|---:|---|
| `core` (default) | 66 MB | `MANIFEST.json`, the reference results, the tables under `data/core/`, the sampling orders |
| `baselines` | 285 MB | ALS factors (`weights/`) and published predictions (`predictions/`) |
| `linking` | 28 MB | keys and source lists for [linking](linking.md) the upstream files |

`--include all` fetches all three. Each package release pins the benchmark revision it was tested with
(`textprefbench --version`); `--revision` takes another branch, tag or commit and warns that it is untested. Files of
a part that is not on disk are fetched when a command first reads them, unless you are offline.

| Situation | Behaviour |
|---|---|
| Finding the benchmark folder | `--data DIR`, then `$TEXTPREFBENCH_DATA`, then the Hugging Face cache at the pinned revision, then a fresh download; `--local-dir DIR` downloads into a folder of your choice |
| `--revision` with a folder | must be the revision the folder holds |
| Online | `MANIFEST.json` is fetched from the Hub each time; if the Hub cannot be reached, `download` stops instead of using the local files |
| Two downloads into one folder | the second waits for the first (up to an hour); a download stops if another program changes `MANIFEST.json` meanwhile |
| Offline | the files already there are checked, and a `--revision` must be the commit the folder was downloaded at (for a copy, one that served its `MANIFEST.json`) |
| `MANIFEST.json` changed after the download | the folder is refused until that revision is downloaded into it again |
| `--offline` or `HF_HUB_OFFLINE=1` | no command uses the network; a missing file is an error that names the command to run, and the commands that need the network (`link --download`, `run` and `profile` with `--backend api`) refuse to start |

Every file is checked against `MANIFEST.json` before it is read: its size each time, its SHA-256 once per process.
Nothing is imported or run from a download.

## Tables

Each dataset has the tables `data/core/<dataset>/<table>/<split>.parquet`:

| Table | Splits | Columns |
|---|---|---|
| `candidates` | train, test | `user_id`, `item_id`, `label` (1 held out, 0 sampled) |
| `profiles` | train, test | `user_id`, `profile_text`, `tags`, `writer_model` |
| `history` | train, test | `user_id`, `item_id`: the items of each user's profile |
| `items` | items | `item_id`, `rating_count` (ratings by pool users) |
| `item_tags` | items | `item_id`, `vocabulary` (train or test), `tags` (five) |
| `item_descriptions` | items | `item_id`, `description`: training-vocabulary tags and up to ten TF-IDF terms |
| `cooccurrences` | pool | `item_id`, `other_item_id`, `n_users`: item pairs shared by at least five pool users |

| Dataset | Test users |
|---|---:|
| `amazon_movies_tv` | 990 |
| `amazon_toys_games` | 995 |
| `amazon_digital_music` | 985 |
| `goodreads_fantasy_paranormal` | 997 |
| `goodreads_history_biography` | 986 |
| `goodreads_mystery_thriller_crime` | 999 |

Each candidate list holds 3 to 10 held-out items and 40 sampled items. The pool users are never evaluated. Fit and
tune on `train`, evaluate each dataset separately: users can appear in more than one. The
[Python API](python-api.md#data) reads these tables.

## Sampling order

`--max-users N` and `Benchmark.sample_users` take the first N users of the benchmark's sample: the split's profile
users in the order of `linking/keys/<dataset>/user_order_<split>.npy`, then
`numpy.random.RandomState(0).permutation(...)`. A sample of N users is the first N of any larger sample. The
candidate pairs of a sample keep the file order.

The leaderboard's GPT-6 rows are means over the first 100 sampled test users, the other rows over the whole split;
`baselines --matched` scores the reference methods on those 100 users, and `run --max-users 100` scores a model on
them.

## Run inputs

A run records, per dataset and split, the digests of what it read (`inputs` in `run.json`); a score run also records
the ids of its users in sampling order (`public_users`):

| Recorded | Checked by `run` when it resumes | Checked by `evaluate` |
|---|---|---|
| candidates | yes | yes |
| sampling order (with `--max-users`, and always in profile runs) | yes | yes |
| `public_users` (they decide every sample, also with your own profiles) | yes | for a sample: the users in that order |
| profiles, item texts, prompts | yes | no |

A new revision that only adds results or prediction files leaves these unchanged, so the run can resume and evaluate
on it. Runs of `prefs-bench`: see [runs](runs.md#runs-of-prefs-bench).

## Linked tables and your own tags

A link output (`--linked`, or `load(linked=...)`) adds the tables `item_text` (original text with up to five community
reviews), `item_metadata` (the item fields of the full benchmark, among them `text_concise`), `profiler_inputs`,
`profile_interactions` and, after `link rebuild`, `pool`; each is checked by content
([rebuild from upstream files](linking.md)).

`bench.profiles(ds, split, own=ProfileSet(P))` and `bench.item_tags(ds, vocabulary, own=TagSet(T))` read your own
profiles and item tags (`textprefbench tags`) instead of the published ones; your own item tags must tag at least every
item of the items table.

## Dataset directories

Any folder with a `MANIFEST.json` and tables in this layout opens as a benchmark (`--data DIR`), with any dataset
names; `datasets.write_dataset` writes one. Such a folder has no pinned revision and fetches nothing. The tables of a
link output that it holds (`item_text`, `item_metadata`, `profiler_inputs`, `interactions/pool`) are read from it and
checked by its `MANIFEST.json`. Where a command asks for them with `--linked` (`run` for the original item text,
`tags`), pass the same folder (`--data DIR --linked DIR`); the others, such as the cf grids of `tune`, read them with
`--data DIR` alone.
A folder built from source data can hold tables the benchmark does not publish, which some options read:
`tags --items catalogue` and the [tuning options](study.md#options-for-a-dataset-directory).
