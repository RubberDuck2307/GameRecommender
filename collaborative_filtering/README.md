# Collaborative filtering

Two recommenders built only from the players' libraries (which games each player played), and a script that
compares them on the same players and the same hidden games.

**Start with `collaborative_filtering.ipynb`** (about 5 minutes): how both models work on an example, why their
parameters were chosen, and their comparison on the test players.

| Folder / file | Content |
|---|---|
| `collaborative_filtering.ipynb` | The overview notebook (tuning results read from `reports/`; `RECOMPUTE = True` re-runs them, about 45 minutes) |
| `data/` | The data of both models: cleaned played games (`steam_played.npz`), game names (`steam_games.tsv`), list of the removed and merged items (`cleaning_log.tsv`) |
| `data_preparation/` | `prepare_data.py` (raw dataset → `data/`) and `dataset.py` (file paths, `load_data`, `load_names`), used by both models |
| `similar_items/` | **LSH user-user** (user-based collaborative filtering): the players with the most similar libraries are found with weighted MinHash + LSH, and vote for their games |
| `frequent_itemsets/` | **Association rules** (A-Priori): groups of games often played together give rules `A -> b`, each recommendation comes with its explanation |
| `compare.py` | Comparison of the two models and of the most-popular baseline, on the test players |
| `plots.py` | Figures of the comparison and of the LSH user-user choices (`figures/`, .png and .pdf), made from the result files |

Cleaning (in `data_preparation/prepare_data.py`): only played games (playtime > 0); 74 non-game items (test
servers, betas, SDKs, soundtracks, demos) removed; 15 companion entries (e.g. "... - Multiplayer") merged into
their main game. Both models also share the evaluation protocol of `similar_items/evaluate.py` (hold-out of 20%
of the played games, 5 slices of library size, validation players for the tuning, test players for the final
figures).

## How to run

From the repository root (the cleaned data is in git, so nothing has to be prepared first):

```bash
python collaborative_filtering/compare.py                                  # about 2 minutes
python collaborative_filtering/similar_items/model.py --n-users 0          # recommendations of one player
python collaborative_filtering/frequent_itemsets/model.py                  # rules and explanations of one player
```

Results of `compare.py`: `reports/compare.md` (all metrics per slice, paired differences with 95% confidence
intervals) and `reports/compare.csv`.

To rebuild `data/`, download `australian_users_items.json.gz` (UCSD Steam dataset: "Australian user items"),
put it at the repository root (it is not in git: 78 MB compressed, 553 MB uncompressed) and run

```bash
python collaborative_filtering/data_preparation/prepare_data.py --n-users 0              # cleaned data
python collaborative_filtering/data_preparation/prepare_data.py --n-users 0 --no-clean   # raw data (not in git)
```
