# Data and databases

The pipeline reads two databases under `$LLMS_FOR_MD_DB_DIR`. The datasets are not redistributed here.

| File | Engine | Source |
|---|---|---|
| `amazon/amazon.db` | DuckDB | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io) (Hou et al., 2024) |
| `goodreads/goodreads.db` | SQLite | [Goodreads](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html) (Wan and McAuley, 2018; Wan et al., 2019) |

For the [replication data on Zenodo](https://doi.org/10.5281/zenodo.25304576), use `paper-results.tar.gz` to [rebuild the tables and plots](experiments/reproduce.md) or `paper-inputs.tar.gz` to inspect the generated profiles, tags and evaluation data.

Only fresh runs require the source databases.
Run commands from the repository root and export `LLMS_FOR_MD_DB_DIR` in your shell first. Choose a local disk
that supports database locking and has space for both the database and temporary files. The databases and their
copies in a temporary folder (`--use-tmp-dir`) hold reviews and source user ids. In a clone of the repository, the
importers and the copies refuse a folder that git does not ignore, since side files go there too; `databases/` is
ignored. The importers refuse an existing database: they build a new one, with its side files, in a folder that only
the owner can open, and give it its name once it is complete. Databases and copies can be read by the owner alone.

## Amazon

Download and decompress the **raw** review and metadata files from
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). The paper used nine source categories in one
database. A product's `main_category` can differ from its source file. For example, most Digital Music
products come from `CDs_and_Vinyl`.

Place the nine pairs `<Category>.jsonl` and `meta_<Category>.jsonl` in `downloads/amazon/`. The importer loads
every matched pair, including any extra categories in that directory, into one new database.

```text
All_Beauty   Amazon_Fashion  Books          CDs_and_Vinyl  Digital_Music
Kindle_Store Movies_and_TV   Toys_and_Games Video_Games
```

```bash
python scripts/tools/ingest_amazon_data.py --data-dir downloads/amazon \
    --db-path "${LLMS_FOR_MD_DB_DIR:?}/amazon/amazon.db"
```

The jobs filter `product.main_category` to Movies & TV (369,202 items), Toys & Games (715,483) or
Digital Music (761,559). Reviews join products on `parent_asin`. Only verified purchases count.
When a user reviews a product more than once, the pipeline keeps the latest review.

## Goodreads

The [Goodreads Book Graph authors](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)
specify academic use only and ask users to refrain from redistribution and commercial use.
Download the nine files in [goodreads_urls.txt](../llms_for_md/sources/goodreads_urls.txt) to `downloads/goodreads/`.
Keep the original `.json.gz` files or extract them as `.json` or `.jsonl`. Use a new database path.

```bash
python scripts/tools/ingest_goodreads_data.py --data-dir downloads/goodreads \
    --db-path "${LLMS_FOR_MD_DB_DIR:?}/goodreads/goodreads.db"
```

For one genre, add e.g. `--genres history_biography`. You need only that genre's books and interactions
plus the three shared files (authors, initial genres and deduplicated reviews).
SQLite stages full review text in a temporary table. Allow several GB of temporary space.

The importer keeps books with descriptions of at least 500 characters and interactions that have a positive
rating, a read flag and more than 24 hours between start and completion. It joins full reviews on
`review_id` and retains qualifying interactions even when a review is absent. The importer builds the four
tables used for each genre directly. No additional SQL scripts are needed.

Reference sizes, with the database hash (of the user, item and interaction IDs) that step 0 printed in the code
of the tag `paper-reproduction`:

| Genre (`<genre>`) | Rows in `reviews_and_interactions_<genre>` | Rows in `books_<genre>` | `db_hash` |
|---|---:|---:|---|
| `fantasy_paranormal` | 4,675,458 | 188,933 | `a1633b9c` |
| `history_biography` | 2,570,545 | 209,324 | `b3bb6745` |
| `mystery_thriller_crime` | 2,463,592 | 156,212 | `157eaa07` |

## Evaluation users

Users with at least 5 reviews of 500 or more characters (the profile) and at least 10 further rated items (the
held-out positives) are eligible. A seeded 1% of users forms the test set and another 1% the validation set;
all other users are the training pool of collaborative filtering. In `scripts/build_dataset.py`,
`--n-test-users` and `--n-validation-users` cap the two sets (`None`: no cap); in `scripts/run_eval.py`,
`--n-eval-users` evaluates a random sub-sample of a set. Other arguments: `--test-frac`, `--validation-frac`, `--seed`,
`--min-profile-reviews`, `--min-profile-review-len`, `--min-eval-nonreview-ratings`. The job files hold the arguments
of each dataset.

For Mystery, Thriller & Crime the 1% split holds 2,775 users on each side before subsampling.
The other five datasets cap each split at 1,000. Content filtering can reduce the number of scored users.

## Layout of `$LLMS_FOR_MD_DATA_DIR`

```
datasets/profiling/<dataset>/       the dataset directory the profile step reads (step 0)
datasets/<dataset>/                 the dataset directory of the later steps, with profiles and item tags (steps 1.1, 2)
profile_runs/<dataset>/<model>/     the replies of the profile writer (step 1; a rerun resumes)
<amazon|goodreads>/train_tabular/   training pairs of the categorical model (step 1.5)
llm_runs/<dataset>/<model>/         the replies of the text model (steps 3 and 4; a rerun resumes)
tag_clusters/<dataset>/             tag clusters (step 2, an ablation)
```

Dataset names are those of the benchmark: `amazon_movies_tv`, `amazon_toys_games`, `amazon_digital_music`,
`goodreads_fantasy_paranormal`, `goodreads_history_biography` and `goodreads_mystery_thriller_crime`.
