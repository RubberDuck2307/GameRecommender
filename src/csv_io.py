"""Load cached reviews and define their CSV columns."""

import csv
from bisect import bisect_left
from pathlib import Path

from .review import Review

REVIEWS_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "reviews"
CACHE_FIELDS = (
    "appid", "recommendationid", "author_id", "review", "weighted_vote_score", "votes_up",
    "voted_up",
)


def load_review_texts(path: Path) -> dict[str, str]:
    """Return nonblank reviews for the file's game, keyed by review ID.

    Repeated IDs keep the last nonblank text. Other games' rows are ignored.
    """
    with path.open(encoding="utf-8", newline="") as file:
        return {
            row["recommendationid"]: row["review"]
            for row in csv.DictReader(file)
            if row["review"].strip() and int(row["appid"]) == int(path.stem)
        }


def _parse_voted_up(value: str | None) -> bool | None:
    """Keep missing legacy sentiment distinct from a negative review."""
    if value is None or value.strip() == "":
        return None
    normalized = value.strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    raise ValueError(f"Invalid voted_up value: {value!r}")


def _find_reviews_file(app_id: int) -> Path | None:
    """Binary-search numerically sorted CSV filenames for a game.

    Directory enumeration and sorting happen before the binary search. Ignore
    unrelated filenames; game files use canonical positive integer app IDs.
    """
    if type(app_id) is not int or not 1 <= app_id <= 2**32 - 1:
        raise ValueError("app_id must be a positive uint32 integer")
    files = sorted(
        (path for path in REVIEWS_DATA_DIR.glob("*.csv")
         if path.is_file() and path.stem.isascii() and path.stem.isdigit()
         and str(int(path.stem)) == path.stem),
        key=lambda path: int(path.stem),
    )
    app_ids = [int(path.stem) for path in files]
    index = bisect_left(app_ids, app_id)
    if index < len(files) and app_ids[index] == app_id:
        return files[index]
    return None


def load_reviews(app_id: int) -> list[Review]:
    """Return typed reviews for app_id, converting numeric CSV fields.

    Returns an empty list if the file does not exist or no rows match.
    Raises ValueError if a matching row contains invalid numeric values.
    voted_up is None for older rows where sentiment was not saved.
    """
    cache_file = _find_reviews_file(app_id)
    if cache_file is None:
        return []
    with cache_file.open("r", encoding="utf-8", newline="") as cache:
        return [
            Review(
                appid=int(row["appid"]),
                recommendationid=row["recommendationid"],
                author_id=row["author_id"],
                review=row["review"],
                weighted_vote_score=float(row["weighted_vote_score"]),
                votes_up=int(row["votes_up"]),
                voted_up=_parse_voted_up(row.get("voted_up")),
            )
            for row in csv.DictReader(cache)
            if row["appid"] == str(app_id)
        ]
