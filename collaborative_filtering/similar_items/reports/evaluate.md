# LSH user-user model (buckets without λ): offline evaluation

Generated on 2026-11-29 14:09.

## Setup

- data: C:\Users\kodja\Documents\DTU\computational_tools_for_data_science\GameRecommender\collaborative_filtering\data\steam_played.npz (all players); a game counts as played from 0 min (and > 0)
- players evaluated per slice: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500
- 20% of each evaluated player's played games are hidden (at least 1) and removed from the data before the model is built (seed 0)
- 10 recommendations per player; a hit = a recommended game that was hidden; normalized hit-rate = hits / min(10, number of hidden games)
- LSH: 240 hashes, 120 bands; indexed players: at least 3 games
- index built with w = idf: 62857 indexed players, 4 s; largest bucket 10122, buckets > 5000: 2
- index built with w = count: 62857 indexed players, 5 s; largest bucket 12243, buckets > 5000: 12

## Metrics

For one player: n = 10 recommended games, H = hidden games, h = hits (recommended games that are in H). Each metric is averaged over the players of the slice; ± = 95% confidence interval.

- **normalized hit-rate** = h / min(n, |H|): share of the games that could be found with n recommendations that were found (0 to 1 for every library size; = hit-rate when 1 game is hidden)
- **hit-rate** = 1 if h > 0: share of players with at least one good recommendation
- **precision@10** = h / n: share of the recommendations that are good (at most |H| / n for small libraries)
- **recall@10** = h / |H|: share of the hidden games that are found (at most n / |H| for large libraries)
- **diversity** = number of distinct games recommended to the players of the slice

No reco is split by cause: *no band* = no band matches any indexed player; *big buckets* = the only matching bands fall into buckets larger than max bucket (skipped); *nothing new* = neighbors found, but they played nothing new for the player.

## Slice 2-4 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | no reco | no band | big buckets | nothing new | diversity | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| w = idf, λ = 7.5, k = 150, max bucket = 5000 | 0.468 ± 0.044 | 0.468 ± 0.044 | 0.047 | 0.468 | 0.0% | 0.0% | 0.0% | 0.0% | 303 | 14 |
| w = count, λ = 7.5, k = 150, max bucket = 5000 | 0.460 ± 0.044 | 0.460 ± 0.044 | 0.046 | 0.460 | 0.2% | 0.2% | 0.0% | 0.0% | 185 | 23 |

## Slice 5-9 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | no reco | no band | big buckets | nothing new | diversity | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| w = idf, λ = 7.5, k = 150, max bucket = 5000 | 0.408 ± 0.043 | 0.408 ± 0.043 | 0.041 | 0.408 | 0.0% | 0.0% | 0.0% | 0.0% | 279 | 14 |
| w = count, λ = 7.5, k = 150, max bucket = 5000 | 0.396 ± 0.043 | 0.396 ± 0.043 | 0.040 | 0.396 | 0.0% | 0.0% | 0.0% | 0.0% | 140 | 23 |

## Slice 10-19 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | no reco | no band | big buckets | nothing new | diversity | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| w = idf, λ = 7.5, k = 150, max bucket = 5000 | 0.314 ± 0.027 | 0.592 ± 0.043 | 0.078 | 0.314 | 0.0% | 0.0% | 0.0% | 0.0% | 317 | 14 |
| w = count, λ = 7.5, k = 150, max bucket = 5000 | 0.296 ± 0.026 | 0.568 ± 0.043 | 0.074 | 0.296 | 0.0% | 0.0% | 0.0% | 0.0% | 137 | 23 |

## Slice 20-49 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | no reco | no band | big buckets | nothing new | diversity | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| w = idf, λ = 7.5, k = 150, max bucket = 5000 | 0.276 ± 0.017 | 0.842 ± 0.032 | 0.166 | 0.276 | 0.0% | 0.0% | 0.0% | 0.0% | 364 | 14 |
| w = count, λ = 7.5, k = 150, max bucket = 5000 | 0.266 ± 0.017 | 0.826 ± 0.033 | 0.161 | 0.266 | 0.0% | 0.0% | 0.0% | 0.0% | 165 | 23 |

## Slice 50- played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | no reco | no band | big buckets | nothing new | diversity | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| w = idf, λ = 7.5, k = 150, max bucket = 5000 | 0.310 ± 0.014 | 0.970 ± 0.015 | 0.310 | 0.180 | 0.0% | 0.0% | 0.0% | 0.0% | 493 | 14 |
| w = count, λ = 7.5, k = 150, max bucket = 5000 | 0.309 ± 0.015 | 0.956 ± 0.018 | 0.309 | 0.173 | 0.0% | 0.0% | 0.0% | 0.0% | 187 | 23 |

