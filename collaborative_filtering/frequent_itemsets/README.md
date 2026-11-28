# Association rules (frequent itemsets) recommender

Player-side recommender: every player's played games form a basket, A-Priori finds the groups of games that are
often played together, and the resulting rules `A -> b` recommend games, each with its own explanation
("because you played X and Y").

The appendix notebook is **`frequent_itemsets.ipynb`**: it runs the whole pipeline and prints every number used in
the report, with a short "Findings" cell under each analysis.

## Files

| File | Content |
|---|---|
| `frequent_itemsets.ipynb` | Full pipeline: data, A-Priori from scratch (checked against `mlxtend`), rules, validation of α and the minimum support, test against the most-popular baseline and the LSH user-user model, overlap, effect of the cleaning |
| `model.py` | `apriori`, `RulesRecommender` (rules → ranked recommendations with explanations) and `PopularRecommender` |
| `evaluate.py` | Evaluation with the shared protocol of the LSH model + NDCG@10, diversity and popularity; also a command-line script |
| `tune.py` | Command-line validation of α and the minimum support |
| `../data/`, `../data_preparation/` | The data shared with the LSH user-user model: played games (playtime > 0), 74 non-game items removed, 15 companion entries merged (`steam_played.npz`, `steam_games.tsv`, `cleaning_log.tsv`) |
| `figures/` | Figures used in the report |
| `reports/` | Result tables written by the notebook and the scripts |

## How to run

Requirements: Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`, `mlxtend`, `jupyter`
(tested with Python 3.13, numpy 2.3, scipy 1.16, pandas 2.3, matplotlib 3.11, mlxtend 0.25).

```bash
pip install numpy scipy pandas matplotlib mlxtend jupyter
jupyter notebook collaborative_filtering/frequent_itemsets/frequent_itemsets.ipynb     # run from the repository root
```

* The cleaned data is included in `../data/`, so the notebook runs without the raw file.
* The evaluation reuses the protocol and the model of the **LSH user-user** folder (`load_data`, `holdout_split`,
  `validation_split`, `SimpleUserUser`); `evaluate.py` loads it from `../similar_items/` (`LSH_DIR`).
* A full run takes about 30 minutes, almost all of it in section 8 (validation of four minimum supports × 12 scores).
* `reports/association_rules.csv` (all rules with appids, ~100 MB) is written by the notebook and is not in the repository.

To rebuild `../data/` from the raw data, put `australian_users_items.json` (UCSD Steam dataset) in the repository root and run

```bash
python collaborative_filtering/data_preparation/prepare_data.py --n-users 0
```

## Main settings

Minimum support 2%, minimum confidence 0.2, minimum lift 1.5, itemsets up to 4 games, ranking score
conf^α · lift^(1−α) with α = 0.8 (chosen on the validation players), 10 recommendations, list completed with the most
popular games when fewer than 10 rules fire.
