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

The benchmark folder is found in this order: `--data DIR`, then `$TEXTPREFBENCH_DATA`, then the Hugging Face cache at
the pinned revision, then a fresh download. With a folder, a `--revision` must be the one the folder holds.
`--local-dir DIR` downloads into a folder of your choice. Online, `MANIFEST.json` is fetched from the Hub every time,
so a folder is recorded as a revision only once the Hub has served that revision; without the Hub, the download stops
rather than take the files already there. Offline, it checks the files already there, and a `--revision` must be the
commit the folder was downloaded at (for a copy, one that served its `MANIFEST.json`). A folder whose `MANIFEST.json`
changed after its download is refused until that revision is downloaded into it again. Online downloads into one
folder run one after the other (a second one waits up to an hour), and one stops if another program changes
`MANIFEST.json` meanwhile, so the record names the revision of the file the download checked. With
`--offline` or `HF_HUB_OFFLINE=1` no command uses the network; a missing file is then an error that names the command to run, and the commands that need the network
(`link --download`, `run` and `profile` with `--backend api`) refuse to start.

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

Each candidate list holds 3 to 10 held-out items and 40 sampled items. The `train` split is the paper's validation
users; the pool users (the paper's training users) are never evaluated. Fit and tune on `train`, evaluate each
dataset separately: users can appear in more than one.

```python
import textprefbench

bench = textprefbench.load()                      # the same search order as the commands
bench.datasets                                    # the six names
bench.candidates("goodreads_history_biography", "test")
bench.profiles("goodreads_history_biography", "test")
bench.item_tags("goodreads_history_biography", "test")   # item_id -> five tags of the test vocabulary
```

Tables are returned as new DataFrames in file order; list columns hold Python lists of strings.

## Sampling order

`--max-users N` and `Benchmark.sample_users` take the first N users of the benchmark's sample: the split's profile
users in the order of `linking/keys/<dataset>/user_order_<split>.npy`, then
`numpy.random.RandomState(0).permutation(...)`. A sample of N users is the first N of any larger sample, and the first
100 sampled test users are those of the leaderboard's GPT-6 rows. The candidate pairs of a sample keep the file order.

## Run inputs

A run records, per dataset and split, the digests of what it read: candidates, sampling order (with `--max-users`,
and always in profile runs, whose users and profiler inputs it orders), profiles, item texts and prompts (`inputs` in
`run.json`). A score run also records the ids of the users in sampling order (`public_users`): they decide every
sample, also with own profiles, since the order is that of the published profile rows. A new revision that only adds
results or prediction files leaves these unchanged, so the run can resume and evaluate on it. `evaluate` compares
only the candidates and the sampling order with the download, and for a sample (`--max-users`, the run's or fewer
users of a full run) the users in that order. Runs of
`prefs-bench` 0.1 to 0.3, which recorded the SHA-256 of `MANIFEST.json` only, are resolved through the list of
published manifests that ships with the package. See [runs](runs.md).

## Linked tables and own tags

A link output (`--linked`, or `load(linked=...)`) adds the tables `item_text` (original text with up to five community
reviews), `item_metadata` (the item fields of the full benchmark, among them `text_concise`), `profiler_inputs`,
`profile_interactions` and, after `link rebuild`, `pool`; each is checked by content ([linking](linking.md)).
`bench.profiles(ds, split, own=ProfileSet(P))` and `bench.item_tags(ds, vocabulary, own=TagSet(T))` read own profiles
and own item tags (`textprefbench tags`) instead of the published ones; own item tags must tag every item of the
items table.

## Dataset directories

Any folder with a `MANIFEST.json` and tables in this layout opens as a benchmark (`--data DIR`), with any dataset
names; `datasets.write_dataset` writes one. The paper code builds its datasets this way. Such a folder has no
pinned revision and fetches nothing.
