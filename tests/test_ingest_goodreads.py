"""Check the compressed source path and the interface used by the paper pipeline."""
import gzip
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from llms_for_md.sources import goodreads
from scripts.tools.ingest_goodreads_data import GENRES, ingest


def test_ingest(tmp_path):
    def write(name, *rows):
        with gzip.open(tmp_path / f"goodreads_{name}.json.gz", "wt", encoding="utf-8") as file:
            for row in rows:
                print(json.dumps(row), file=file)

    write("book_authors", dict(author_id="a", name="Author", average_rating="4", ratings_count="3"))
    write("book_genres_initial", dict(book_id="01", genres={"fiction": 3}))
    write("reviews_dedup", dict(review_id="r", review_text="Full review", n_votes=0, n_comments=2))
    book = dict(book_id="01", work_id="w", title="Title", description="x" * 500, authors=[{"author_id": "a"}],
                popular_shelves=[], similar_books=[], series=[])
    event = dict(user_id="u", review_id="r", book_id="01", is_read=True, rating=4,
                 date_added="", date_updated="", started_at="Mon Jan 01 00:00:00 -0700 2018",
                 read_at="Wed Jan 03 00:00:00 -0700 2018", review_text_incomplete="Excerpt")
    for genre in GENRES:
        write(f"books_{genre}", book, dict(book, book_id="02", description="x" * 499))
        write(f"interactions_{genre}", event, dict(event, review_id="s", user_id="v"),
              dict(event, review_id="short", book_id="02"), dict(event, review_id="unrated", rating=0),
              dict(event, review_id="day", read_at="Tue Jan 02 00:00:00 -0700 2018"),
              dict(event, review_id="unknown", started_at=""), dict(event, review_id="unread", is_read=False))
    db_path = tmp_path / "goodreads" / "goodreads.db"
    umask = os.umask(0o022)
    try:
        ingest(tmp_path, db_path)
    finally:
        os.umask(umask)
    assert (db_path.stat().st_mode & 0o777, db_path.parent.stat().st_mode & 0o777) == (0o600, 0o700)  # source ids
    for genre in GENRES:
        source = goodreads.load(db_path, genre)
        reviews = source.interactions.set_index("review_id")
        assert set(reviews.index) == {"r", "s"}
        assert reviews.review_text["r"] == "Full review"
        assert pd.isna(reviews.review_text["s"])
        books = source.items.set_index("item_id")
        assert books.authors["01"] == [{"author_id": "a"}] and source.authors == {"a": "Author"}
        assert books.genres["01"] == {"fiction": 3}
    with pytest.raises(FileExistsError):
        ingest(tmp_path, db_path)


def test_paper_download_list():
    urls = (Path(__file__).parents[1] / "llms_for_md/sources/goodreads_urls.txt").read_text().splitlines()
    expected = {"book_authors", "book_genres_initial", "reviews_dedup"}
    expected.update(f"{table}_{genre}" for table in ("books", "interactions") for genre in GENRES)
    assert {Path(url).name for url in urls} == {f"goodreads_{name}.json.gz" for name in expected}
