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
 
| Folder / file | Content |
|---|---|
| `search_engine.ipynb` | **The notebook to run.** Game vectors, an example query, HNSW vs. brute force on the real games, and the synthetic experiments of Figure 3 |
| `src/` | Shared code: aspect vocabularies (`aspects.py`), review download and parsing, game vectors, `brute_force.py`, `nsw.py`, `hnsw.py` |
| `data/game_vectors_expanded.csv` | The aspect vector of each of the 4,634 games (used by every notebook) |
| `notebooks/data/` | Download of the game list (SteamSpy) and of the 100 most helpful English reviews per game (Steam Reviews API) |
| `notebooks/review_analysis/` | How the aspects were built: discovery of new aspects, vocabulary expansion, validation, export of the game vectors; `genre_evaluation.ipynb` compares the recommendations with Steam genres |
| `notebooks/similarity_search/` | Step-by-step versions of the search experiments: `brute_force_search`, `nsw_search`, `hnsw_search` |
 
The notebooks in `notebooks/` are not needed to check the results. The review-analysis notebooks need the
downloaded reviews in repository-root `data/reviews_extanded/`. Extract all five `reviews_extanded_part_*.zip`
archives into that same directory before running review analysis; together they contain the reviews and download metadata.
The original files stay ignored by Git. Reviews can also be downloaded with `notebooks/data/fetch_reviews_extanded.ipynb`. `genre_evaluation.ipynb` downloads the
genres of every game from the Steam store and caches them in repository-root `data/steam_genres/`, which takes a long time on the first run.
 