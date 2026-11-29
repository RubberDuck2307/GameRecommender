# Collaborative filtering: comparison of the recommenders

Generated on 2026-11-29 17:26.

## Setup

- data: steam_played.npz (cleaned played games, the same for every method)
- test players per slice: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500 (seed 0); 20% of their played games hidden and removed before the models are built
- 10 recommendations per player; a hit = a recommended game that was hidden
- frequent itemsets (association rules): rules, α = 0.8, min support = 0.02, min confidence 0.2, min lift 1.5, itemsets up to 4 games: 597,758 rules (mined in 75 s)
- similar items (LSH user-user): w = idf, λ = 7.5, k = 150, max bucket = 5000, 240 hashes in 120 bands (built in 8 s)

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
| frequent itemsets (association rules) | 0.310 ± 0.041 | 0.310 | 0.031 | 0.310 | 0.186 | 0.0% | 97 | 0.296 | 157 |
| similar items (LSH user-user) | 0.468 ± 0.044 | 0.468 | 0.047 | 0.468 | 0.284 | 0.0% | 303 | 0.315 | 83 |

## Slice 5-9 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.288 ± 0.040 | 0.288 | 0.029 | 0.288 | 0.177 | 0.0% | 17 | 0.386 | 1 |
| frequent itemsets (association rules) | 0.302 ± 0.040 | 0.302 | 0.030 | 0.302 | 0.206 | 0.0% | 101 | 0.305 | 157 |
| similar items (LSH user-user) | 0.408 ± 0.043 | 0.408 | 0.041 | 0.408 | 0.264 | 0.0% | 279 | 0.281 | 83 |

## Slice 10-19 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.227 ± 0.024 | 0.460 | 0.056 | 0.227 | 0.182 | 0.0% | 18 | 0.367 | 1 |
| frequent itemsets (association rules) | 0.279 ± 0.025 | 0.546 | 0.069 | 0.279 | 0.226 | 0.0% | 96 | 0.309 | 157 |
| similar items (LSH user-user) | 0.314 ± 0.027 | 0.592 | 0.078 | 0.314 | 0.257 | 0.0% | 317 | 0.254 | 83 |

## Slice 20-49 played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.196 ± 0.015 | 0.722 | 0.118 | 0.196 | 0.212 | 0.0% | 25 | 0.339 | 1 |
| frequent itemsets (association rules) | 0.252 ± 0.016 | 0.820 | 0.153 | 0.252 | 0.260 | 0.0% | 97 | 0.291 | 157 |
| similar items (LSH user-user) | 0.276 ± 0.017 | 0.842 | 0.166 | 0.276 | 0.282 | 0.0% | 364 | 0.220 | 83 |

## Slice 50- played games (500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.208 ± 0.012 | 0.878 | 0.208 | 0.119 | 0.253 | 0.0% | 41 | 0.305 | 1 |
| frequent itemsets (association rules) | 0.283 ± 0.014 | 0.946 | 0.283 | 0.165 | 0.325 | 0.0% | 86 | 0.256 | 157 |
| similar items (LSH user-user) | 0.310 ± 0.014 | 0.970 | 0.310 | 0.180 | 0.349 | 0.0% | 493 | 0.154 | 83 |

## Mean over the slices (2500 players)

| method | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.255 ± 0.013 | 0.540 | 0.089 | 0.237 | 0.209 | 0.0% | 23 | 0.361 | 1 |
| frequent itemsets (association rules) | 0.285 ± 0.013 | 0.585 | 0.113 | 0.262 | 0.241 | 0.0% | 95 | 0.291 | 157 |
| similar items (LSH user-user) | 0.355 ± 0.014 | 0.656 | 0.128 | 0.329 | 0.287 | 0.0% | 351 | 0.245 | 83 |

## Paired differences (same players)

Difference A - B, player by player, with its 95% confidence interval. If the interval contains 0, the two methods are not significantly different.

### normalized hit-rate

| A - B | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean |
|---|---|---|---|---|---|---|
| similar items (LSH user-user) - frequent itemsets (association rules) | +0.158 [+0.112, +0.204] * | +0.106 [+0.067, +0.145] * | +0.035 [+0.012, +0.058] * | +0.024 [+0.009, +0.039] * | +0.027 [+0.013, +0.041] * | +0.070 [+0.057, +0.083] * |
| similar items (LSH user-user) - most popular | +0.114 [+0.078, +0.150] * | +0.120 [+0.080, +0.160] * | +0.088 [+0.063, +0.112] * | +0.080 [+0.064, +0.096] * | +0.103 [+0.087, +0.118] * | +0.101 [+0.088, +0.114] * |
| frequent itemsets (association rules) - most popular | -0.044 [-0.090, +0.002] | +0.014 [-0.023, +0.051] | +0.053 [+0.034, +0.072] * | +0.056 [+0.044, +0.067] * | +0.076 [+0.065, +0.086] * | +0.031 [+0.018, +0.044] * |

### NDCG@10

| A - B | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean |
|---|---|---|---|---|---|---|
| similar items (LSH user-user) - frequent itemsets (association rules) | +0.098 [+0.070, +0.125] * | +0.059 [+0.034, +0.083] * | +0.031 [+0.011, +0.051] * | +0.022 [+0.007, +0.038] * | +0.024 [+0.007, +0.041] * | +0.047 [+0.037, +0.056] * |
| similar items (LSH user-user) - most popular | +0.063 [+0.037, +0.089] * | +0.088 [+0.061, +0.114] * | +0.075 [+0.053, +0.097] * | +0.070 [+0.052, +0.087] * | +0.096 [+0.077, +0.115] * | +0.078 [+0.068, +0.088] * |
| frequent itemsets (association rules) - most popular | -0.035 [-0.069, +0.000] | +0.029 [-0.001, +0.059] | +0.044 [+0.024, +0.063] * | +0.048 [+0.034, +0.062] * | +0.072 [+0.057, +0.086] * | +0.031 [+0.021, +0.042] * |

\* significant (the 95% confidence interval does not contain 0).
