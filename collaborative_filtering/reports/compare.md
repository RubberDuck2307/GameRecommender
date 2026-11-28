# Collaborative filtering: comparison of the recommenders

Generated on 2026-11-28 22:27.

## Setup

- data: steam_played.npz (cleaned played games, the same for every method)
- test players per slice: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500 (seed 0); 20% of their played games hidden and removed before the models are built
- 10 recommendations per player; a hit = a recommended game that was hidden
- frequent itemsets (association rules): rules, α = 0.8, min support = 0.02, min confidence 0.2, min lift 1.5, itemsets up to 4 games: 597,758 rules (mined in 54 s)
- similar items (LSH user-user): w = idf, λ = 7.5, k = 200, max bucket = 5000, 240 hashes in 120 bands (built in 6 s)

## Metrics

For one player: n = 10 recommended games, H = hidden games, h = hits. Each metric is averaged over the players of the slice; *mean* = unweighted mean over the slices; ± = 95% confidence interval.

- **normalized hit-rate** = h / min(n, |H|); **hit-rate** = 1 if h > 0
- **precision@10** = h / n; **recall@10** = h / |H|
- **NDCG@10** = Σ_i hit_i / log2(i + 1), divided by its best possible value (hits at the top count more)
- **diversity** = number of distinct games recommended to the players of the slice
- **mean popularity** = mean share of players who played the recommended games (lower = less mainstream)

## Slice 2-4 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.354 ± 0.042 | 0.354 | 0.035 | 0.354 | 0.221 | 0.0% | 13 | 0.408 | 1 |
| frequent itemsets (association rules) | 0.310 ± 0.041 | 0.310 | 0.031 | 0.310 | 0.186 | 0.0% | 97 | 0.296 | 100 |
| similar items (LSH user-user) | 0.466 ± 0.044 | 0.466 | 0.047 | 0.466 | 0.288 | 0.0% | 293 | 0.317 | 17 |

## Slice 5-9 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.288 ± 0.040 | 0.288 | 0.029 | 0.288 | 0.177 | 0.0% | 17 | 0.386 | 1 |
| frequent itemsets (association rules) | 0.302 ± 0.040 | 0.302 | 0.030 | 0.302 | 0.206 | 0.0% | 101 | 0.305 | 100 |
| similar items (LSH user-user) | 0.422 ± 0.043 | 0.422 | 0.042 | 0.422 | 0.269 | 0.0% | 261 | 0.285 | 17 |

## Slice 10-19 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.227 ± 0.024 | 0.460 | 0.056 | 0.227 | 0.182 | 0.0% | 18 | 0.367 | 1 |
| frequent itemsets (association rules) | 0.279 ± 0.025 | 0.546 | 0.069 | 0.279 | 0.226 | 0.0% | 96 | 0.309 | 100 |
| similar items (LSH user-user) | 0.319 ± 0.027 | 0.596 | 0.079 | 0.319 | 0.257 | 0.0% | 285 | 0.258 | 17 |

## Slice 20-49 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.196 ± 0.015 | 0.722 | 0.118 | 0.196 | 0.212 | 0.0% | 25 | 0.339 | 1 |
| frequent itemsets (association rules) | 0.252 ± 0.016 | 0.820 | 0.153 | 0.252 | 0.260 | 0.0% | 97 | 0.291 | 100 |
| similar items (LSH user-user) | 0.277 ± 0.017 | 0.850 | 0.167 | 0.277 | 0.283 | 0.0% | 334 | 0.224 | 17 |

## Slice 50- played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.208 ± 0.012 | 0.878 | 0.208 | 0.119 | 0.253 | 0.0% | 41 | 0.305 | 1 |
| frequent itemsets (association rules) | 0.283 ± 0.014 | 0.946 | 0.283 | 0.165 | 0.325 | 0.0% | 86 | 0.256 | 100 |
| similar items (LSH user-user) | 0.313 ± 0.014 | 0.976 | 0.313 | 0.182 | 0.353 | 0.0% | 463 | 0.160 | 17 |

## Mean over the slices (2500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.255 ± 0.013 | 0.540 | 0.089 | 0.237 | 0.209 | 0.0% | 23 | 0.361 | 1 |
| frequent itemsets (association rules) | 0.285 ± 0.013 | 0.585 | 0.113 | 0.262 | 0.241 | 0.0% | 95 | 0.291 | 100 |
| similar items (LSH user-user) | 0.359 ± 0.014 | 0.662 | 0.130 | 0.333 | 0.290 | 0.0% | 327 | 0.249 | 17 |

## Paired differences (same players)

Difference A - B, player by player, with its 95% confidence interval. If the interval contains 0, the two methods are not significantly different.

### normalized hit-rate

| A - B | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean |
|---|---|---|---|---|---|---|
| similar items (LSH user-user) - frequent itemsets (association rules) | +0.156 [+0.111, +0.201] * | +0.120 [+0.081, +0.159] * | +0.039 [+0.016, +0.062] * | +0.025 [+0.010, +0.040] * | +0.030 [+0.016, +0.044] * | +0.074 [+0.061, +0.087] * |
| similar items (LSH user-user) - most popular | +0.112 [+0.076, +0.148] * | +0.134 [+0.094, +0.174] * | +0.092 [+0.067, +0.117] * | +0.081 [+0.065, +0.097] * | +0.106 [+0.090, +0.121] * | +0.105 [+0.092, +0.118] * |
| frequent itemsets (association rules) - most popular | -0.044 [-0.090, +0.002] | +0.014 [-0.023, +0.051] | +0.053 [+0.034, +0.072] * | +0.056 [+0.044, +0.067] * | +0.076 [+0.065, +0.086] * | +0.031 [+0.018, +0.044] * |

### NDCG@10

| A - B | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean |
|---|---|---|---|---|---|---|
| similar items (LSH user-user) - frequent itemsets (association rules) | +0.101 [+0.073, +0.129] * | +0.063 [+0.038, +0.088] * | +0.031 [+0.012, +0.050] * | +0.023 [+0.007, +0.038] * | +0.028 [+0.011, +0.045] * | +0.049 [+0.040, +0.059] * |
| similar items (LSH user-user) - most popular | +0.067 [+0.041, +0.093] * | +0.092 [+0.066, +0.118] * | +0.075 [+0.053, +0.097] * | +0.070 [+0.053, +0.088] * | +0.100 [+0.081, +0.119] * | +0.081 [+0.071, +0.091] * |
| frequent itemsets (association rules) - most popular | -0.035 [-0.069, +0.000] | +0.029 [-0.001, +0.059] | +0.044 [+0.024, +0.063] * | +0.048 [+0.034, +0.062] * | +0.072 [+0.057, +0.086] * | +0.031 [+0.021, +0.042] * |

\* significant (the 95% confidence interval does not contain 0).
