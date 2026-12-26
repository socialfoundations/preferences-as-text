# Rebuild from upstream files

The download holds keys that link benchmark records to the upstream
[Goodreads](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) and
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) files. `textprefbench link` uses them to rebuild what the
benchmark does not redistribute: the items' original text with community reviews, the reviews behind each profile,
the profiler inputs, and the full local benchmark with source ids. The outputs are for local use only: they are
[private outputs](runs.md#private-outputs).

## Tasks

| Task | Writes | Used by |
|---|---|---|
| `link items DATASET` | `item_metadata`, `item_text` (up to five community reviews per item) | `run --linked` |
| `link reviews DATASET` | `<out>/<dataset>-<split>-reviews.parquet` (`<split>`: train, test or both) | your own analyses |
| `link profiler-inputs DATASET` | `users`, `profile_interactions`, `profiler_inputs`, plus the items | `profile` |
| `link rebuild DATASET` | all 16 tables of the dataset, with source ids | `baselines clicks_1m --linked` |
| `link verify [DATASET]` | nothing: checks an output | |

`DATASET` is a benchmark dataset or `all`; `--split` restricts `reviews` and `profiler-inputs` to one split.

```bash
textprefbench download --include linking
textprefbench link sources goodreads_history_biography --task items      # URLs; sizes on stderr
textprefbench link items goodreads_history_biography --raw sources --out linked --download
textprefbench run --model M --linked linked --out runs/with-reviews --dataset goodreads_history_biography
```

Outputs follow the layout of the full benchmark (`<out>/data/<layer>/<dataset>/<table>/<split>.parquet`) with a
`LINKED.json` that records the benchmark revision. Several tasks may write into one `--out`: a task keeps the tables
already there after checking them, and a folder from another benchmark revision is refused. `--out` must be empty
or an earlier link output.

Reviews file, one row per profile review: `split`, `user_id`, `source_user_id`, `position` (0: first), `item_id`,
`source_item_id`, `rating`, `review_title` (Amazon), `review_text`, `source_file`, `source_line` (from 1). Join it to
the benchmark on `split` and `user_id`, or to the full rebuild, which uses source user ids, on `source_user_id`. In
`item_source_ids`, `source_item_id` is Amazon's `parent_asin` or Goodreads' `book_id`. Keep source ids and held-out
information out of model features.

## Upstream files

- Location: `--raw DIR` holds the upstream files in `DIR/amazon/` and `DIR/goodreads/`, uncompressed with the names
  in the download's `linking/sources.json`, or as the publishers' gzip archives.
- `--download` fetches the missing files a task reads, and only those; an interrupted transfer resumes when the host
  supports ranges. A partial download is resumed only if it is a file of yours with no other name (no link); complete
  files already there may be links to anywhere.
- `--mirror hub` takes the Amazon files uncompressed from the
  [Hugging Face mirror](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), at the commit whose files
  match `sources.json`; Goodreads files always come from their publisher.
- Verification: every file is checked by size and SHA-256 before use; the results are kept in
  `DIR/.textprefbench-verified.json` so that a later task does not hash the same file again, and `--recheck` hashes
  it anyway.
- Privacy: the files hold reviews and source user ids: downloads and extractions are
  [private outputs](runs.md#private-outputs).

| Output | Disk, archives included |
|---|---:|
| `link items` or `link profiler-inputs` for one dataset | 22 to 29 GB; 80 GB for amazon_toys_games (Amazon Books) |
| `link rebuild all` | about 165 GB (128.5 GB of uncompressed JSON Lines) |

A dataset can need files of other categories: 40,253 of the 41,091 Digital Music profile reviews come from
CDs_and_Vinyl. `textprefbench link sources DATASET --task TASK` prints the URLs and exact sizes for one task.

A killed job leaves these files, each up to the size of the file it writes (20 GB for Amazon Books):

| File | Left by | Next run |
|---|---|---|
| `<name>.part`, next to the file | a download | continues it; kept while `<name>.part.lock` exists for a download on another host: delete the lock once that download no longer runs |
| `<name>.<tag>.extracting`, next to the file | an extraction | removes it once the file is in place; reports it if it comes from another host, container or an earlier version: delete it once no job extracts that file |
| `<table>.parquet.<tag>.partial`, in `--out` | a link task writing a table | the next link command on that folder removes it, or reports it if it comes from another host or container |

## Verification

Every table is checked against the reference before it takes its place. By default the check compares row counts
and a digest of the table's content, which does not depend on the versions of pandas, pyarrow or zstd, on row groups
or on compression. The reference digests ship with the package for the tested benchmark revision; for another
revision, upgrade the package. `link reviews` is also checked against the public profile histories.

`--strict` also compares each file's size and SHA-256 with the download's `linking/local/MANIFEST.json.in`. Those
bytes only come out of the pinned environment: Python 3.11 and `pip install -r linking/requirements.txt` from the
download (DuckDB 1.4.2, NumPy 2.3.5, pandas 2.3.3, pyarrow 23.0.1). Outside it, `--strict` stops before any download
or read.

```bash
textprefbench link rebuild all --raw sources --out full --download
textprefbench link verify all --out full
```

`verify` checks the tables present, `link reviews` outputs included, and says how many of the rebuilt tables (16 per
dataset, 96 in all) are missing; a full rebuild has none. Pass `--out full` as `--linked` to the commands that read
linked tables, such as `textprefbench baselines clicks_1m --linked full`.
