# Recommending Steam Games from Player Libraries and Reviews

02807 Computational Tools for Data Science, DTU, Fall 2026.

The project has two independent parts. Each one has its own folder, its own `README.md` and **one notebook to run**:

| Part | Folder | Notebook to run | Run time |
|---|---|---|---|
| Player-to-game recommendation (LSH user-user and A-Priori association rules) | `collaborative_filtering/` | `collaborative_filtering/collaborative_filtering.ipynb` | about 5 min |
| Game-to-game search engine (review aspects and HNSW) | `search_engine/` | `search_engine/search_engine.ipynb` | about 2 min |

Both notebooks work with the data already in the repository, so no download is needed. They can be opened from the
repository root or from their own folder.

## Setup

```bash
pip install numpy scipy pandas scikit-learn matplotlib jupyter
pip install hnswlib mlxtend    # optional: reference checks of our HNSW and A-Priori implementations
jupyter notebook
```

## Repository layout

```text
GameRecommender/
├── README.md                         this file
├── data/                             large raw data shared by the repository (only zips are in git)
│   └── reviews_extanded/             reviews_extanded_part_1..5.zip: downloaded Steam reviews
├── collaborative_filtering/          part 1: recommendations from player libraries
│   ├── collaborative_filtering.ipynb     the notebook to run
│   ├── data/                             cleaned played-games matrix and game names
│   ├── data_preparation/                 raw UCSD dataset -> data/
│   ├── similar_items/                    LSH user-user model (+ tuning, evaluation)
│   ├── frequent_itemsets/                A-Priori association rules model (own README and notebook)
│   ├── compare.py, plots.py              comparison of the models and its figures
│   └── reports/, figures/                results and figures
└── search_engine/                    part 2: similar games from review aspects
    ├── search_engine.ipynb               the notebook to run
    ├── src/                              aspects, review parsing, brute force, NSW, HNSW
    ├── data/                             game vectors and aspect-discovery outputs
    └── notebooks/                        step-by-step notebooks (download, review analysis, search)
```