"""Build simple per-game vectors from the cached Steam reviews.

STAND-IN until Jan's final game features exist. Each game becomes one row:
the share of its (unique, non-blank) reviews that mention each aspect in
src/aspects.py, i.e. the same numbers as review_analysis/game_aspect_counts.
"""

import numpy as np

from .aspects import ASPECTS
from .csv_io import REVIEWS_DATA_DIR, load_reviews
from .review_parser import ReviewParser


def build_aspect_vectors():
    """Return (appids, aspect_names, shares, standardised).

    shares:       (n_games, n_aspects) fraction of reviews mentioning each aspect
    standardised: shares rescaled per aspect to mean 0, standard deviation 1,
                  so "above 0" means "talked about more than the average game"
    """
    parser = ReviewParser()
    aspect_names = list(ASPECTS)
    vocab = {name: set(words) for name, words in ASPECTS.items()}
    files = sorted((p for p in REVIEWS_DATA_DIR.glob("*.csv") if p.stem.isdigit()),
                   key=lambda p: int(p.stem))

    appids, rows = [], []
    for path in files:
        reviews = {r.recommendationid: r for r in load_reviews(int(path.stem))
                   if r.review.strip()}
        if not reviews:
            continue
        counts = np.zeros(len(aspect_names))
        for review in reviews.values():
            words = set()
            for tokens in parser.tokenize(parser.split_to_sentences(review.review)):
                words.update(tokens)
                words.update(a + " " + b for a, b in zip(tokens, tokens[1:]))
            counts += [bool(words & vocab[name]) for name in aspect_names]
        appids.append(int(path.stem))
        rows.append(counts / len(reviews))

    shares = np.array(rows)
    std = shares.std(axis=0)
    std[std == 0] = 1.0
    standardised = (shares - shares.mean(axis=0)) / std
    return np.array(appids), aspect_names, shares, standardised


GAME_VECTORS_FILE = REVIEWS_DATA_DIR.parent / "game_vectors.csv"


def load_game_vectors(path=GAME_VECTORS_FILE):
    """Load Jan's game vectors: returns (appids, feature_names, vectors).

    The CSV has one row per game: an `appid` column followed by one column
    per feature (currently the 17 aspects, standardised per aspect).
    """
    import pandas as pd

    table = pd.read_csv(path)
    features = [column for column in table.columns if column != "appid"]
    return (table["appid"].to_numpy(), features,
            table[features].to_numpy(dtype=np.float64))