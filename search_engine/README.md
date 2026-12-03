# Search engine (game-to-game recommendation)

A player picks a game and gets similar ones. Each game is described by how often its reviews mention 19 aspects
(combat, story, performance, ...), and similar games are found with our own implementation of HNSW
(Hierarchical Navigable Small World), compared with brute force and a single-layer NSW graph.

**Start with `search_engine.ipynb`** (about 2 minutes). It reproduces all the search-engine results of the
report (Section 3.3 and Figure 3) from the saved game vectors.

```bash
pip install numpy pandas matplotlib scikit-learn jupyter   # hnswlib is optional (reference check only)
jupyter notebook search_engine/search_engine.ipynb
```

## Files

| Folder / file | Content |
|---|---|
| `search_engine.ipynb` | **The notebook to run.** Game vectors, an example query, HNSW vs. brute force on the real games, and the synthetic experiments of Figure 3 |
| `src/` | Shared code: aspect vocabularies (`aspects.py`), Steam Reviews API client, review parsing and CSV I/O, game vectors (`game_vectors.py`), `brute_force.py`, `nsw.py`, `hnsw.py` |
| `data/game_vectors_expanded.csv` | The aspect vector of each of the 4,634 games (used by every notebook) |
| `data/game_vectors.csv` | The same vectors for the top 1,000 games only |
| `data/popular_game_ids.json` | Game list (SteamSpy) used for the review download |
| `data/semantic analysis/`, `data/word_sentiment_report.json` | Intermediate outputs of the aspect discovery (candidate words, sentiment scores) |
| `data/reviews/` | A smaller, earlier review sample (one CSV per game); default review folder of `src/csv_io.py` |
| `notebooks/data/` | `fetch_reviews_extanded.ipynb`: download of the 100 most helpful English reviews per game (Steam Reviews API) |
| `notebooks/review_analysis/` | How the aspects were built: discovery of new aspects, vocabulary expansion, validation, export of the game vectors; `genre_evaluation.ipynb` compares the recommendations with Steam genres |
| `notebooks/similarity_search/` | Step-by-step versions of the search experiments: `brute_force_search`, `nsw_search`, `hnsw_search` |

## Running the other notebooks

The notebooks in `notebooks/` are not needed to check the results. They find the repository root themselves, so they
can be started from any folder.

* **Reviews.** The review-analysis notebooks read the full review download from the repository-root folder
  `data/reviews_extanded/` (outside `search_engine/`). Only the five `reviews_extanded_part_*.zip` archives are in
  git: extract all of them directly into `data/reviews_extanded/` (no subfolder). Together they contain one CSV per
  game and a `progress/` folder with the download metadata. The extracted files are ignored by git. The reviews can
  also be downloaded again with `notebooks/data/fetch_reviews_extanded.ipynb`, which writes to the same folder.
* **Genres.** `genre_evaluation.ipynb` downloads the genres of every game from the Steam store and caches them in
  repository-root `data/steam_genres/` (not in git). The first run takes a long time.
