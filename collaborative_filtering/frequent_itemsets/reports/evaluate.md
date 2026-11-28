# Association-rule recommender: offline evaluation

## Setup

- data: steam_played_clean.npz (all players; played games, cleaned by prepare_data_clean.py)
- players evaluated per slice: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500
- 20% of each evaluated player's played games are hidden (at least 1) and removed from the data before the rules are mined; same draws as simple_user_user/evaluate.py (seed 0)
- 10 recommendations per player; a hit = a recommended game that was hidden
- rules: min support 0.02, min confidence 0.2, min lift 1.5, itemsets up to 4 games: 597,758 rules, mined in 19 s

## Metrics

For one player: n = 10 recommended games, H = hidden games, h = hits. Each metric is averaged over the players of the slice; ± = 95% confidence interval; *mean* = unweighted mean over the slices.

- **normalized hit-rate** = h / min(n, |H|)
- **hit-rate** = 1 if h > 0
- **precision@10** = h / n, **recall@10** = h / |H|
- **NDCG@10** = Σ_i hit_i / log2(i + 1) divided by its best possible value (hits at the top count more)
- **diversity** = number of distinct games recommended to the players of the slice
- **mean popularity** = mean share of players who played the recommended games

## Slice 2-4 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.354 ± 0.042 | 0.354 | 0.035 | 0.354 | 0.221 | 0.0% | 13 | 0.408 | 1 |
| rules, α = 0.8, min support = 0.02 | 0.310 ± 0.041 | 0.310 | 0.031 | 0.310 | 0.186 | 0.0% | 97 | 0.296 | 13 |
| rules, α = 1.0, min support = 0.02 | 0.298 ± 0.040 | 0.298 | 0.030 | 0.298 | 0.181 | 0.0% | 71 | 0.301 | 13 |
| rules, α = 0.0, min support = 0.02 | 0.196 ± 0.035 | 0.196 | 0.020 | 0.196 | 0.109 | 0.0% | 206 | 0.188 | 13 |
| rules, interest, min support = 0.02 | 0.304 ± 0.040 | 0.304 | 0.030 | 0.304 | 0.185 | 0.0% | 125 | 0.278 | 13 |
| rules, α = 0.8, min support = 0.02, no fill | 0.236 ± 0.037 | 0.236 | 0.024 | 0.236 | 0.143 | 14.4% | 97 | 0.265 | 12 |
| rules, α = 1.0, min support = 0.02, no fill | 0.224 ± 0.037 | 0.224 | 0.022 | 0.224 | 0.138 | 14.4% | 71 | 0.271 | 12 |
| rules, α = 0.0, min support = 0.02, no fill | 0.122 ± 0.029 | 0.122 | 0.012 | 0.122 | 0.066 | 14.4% | 204 | 0.132 | 12 |
| rules, interest, min support = 0.02, no fill | 0.230 ± 0.037 | 0.230 | 0.023 | 0.230 | 0.142 | 14.4% | 125 | 0.243 | 12 |

## Slice 5-9 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.288 ± 0.040 | 0.288 | 0.029 | 0.288 | 0.177 | 0.0% | 17 | 0.386 | 1 |
| rules, α = 0.8, min support = 0.02 | 0.302 ± 0.040 | 0.302 | 0.030 | 0.302 | 0.206 | 0.0% | 101 | 0.305 | 13 |
| rules, α = 1.0, min support = 0.02 | 0.294 ± 0.040 | 0.294 | 0.029 | 0.294 | 0.197 | 0.0% | 75 | 0.317 | 13 |
| rules, α = 0.0, min support = 0.02 | 0.124 ± 0.029 | 0.124 | 0.012 | 0.124 | 0.062 | 0.0% | 213 | 0.109 | 13 |
| rules, interest, min support = 0.02 | 0.278 ± 0.039 | 0.278 | 0.028 | 0.278 | 0.159 | 0.0% | 118 | 0.261 | 13 |
| rules, α = 0.8, min support = 0.02, no fill | 0.300 ± 0.040 | 0.300 | 0.030 | 0.300 | 0.205 | 0.8% | 101 | 0.303 | 12 |
| rules, α = 1.0, min support = 0.02, no fill | 0.292 ± 0.040 | 0.292 | 0.029 | 0.292 | 0.197 | 0.8% | 75 | 0.316 | 12 |
| rules, α = 0.0, min support = 0.02, no fill | 0.122 ± 0.029 | 0.122 | 0.012 | 0.122 | 0.061 | 0.8% | 211 | 0.106 | 12 |
| rules, interest, min support = 0.02, no fill | 0.276 ± 0.039 | 0.276 | 0.028 | 0.276 | 0.158 | 0.8% | 118 | 0.260 | 12 |

## Slice 10-19 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.227 ± 0.024 | 0.460 | 0.056 | 0.227 | 0.182 | 0.0% | 18 | 0.367 | 1 |
| rules, α = 0.8, min support = 0.02 | 0.279 ± 0.025 | 0.546 | 0.069 | 0.279 | 0.226 | 0.0% | 96 | 0.309 | 13 |
| rules, α = 1.0, min support = 0.02 | 0.269 ± 0.025 | 0.538 | 0.066 | 0.269 | 0.224 | 0.0% | 72 | 0.325 | 13 |
| rules, α = 0.0, min support = 0.02 | 0.122 ± 0.019 | 0.268 | 0.030 | 0.122 | 0.089 | 0.0% | 203 | 0.092 | 13 |
| rules, interest, min support = 0.02 | 0.230 ± 0.024 | 0.468 | 0.057 | 0.230 | 0.167 | 0.0% | 110 | 0.246 | 13 |
| rules, α = 0.8, min support = 0.02, no fill | 0.279 ± 0.025 | 0.546 | 0.069 | 0.279 | 0.226 | 0.0% | 96 | 0.309 | 12 |
| rules, α = 1.0, min support = 0.02, no fill | 0.269 ± 0.025 | 0.538 | 0.066 | 0.269 | 0.224 | 0.0% | 72 | 0.325 | 12 |
| rules, α = 0.0, min support = 0.02, no fill | 0.122 ± 0.019 | 0.268 | 0.030 | 0.122 | 0.089 | 0.0% | 203 | 0.092 | 12 |
| rules, interest, min support = 0.02, no fill | 0.230 ± 0.024 | 0.468 | 0.057 | 0.230 | 0.167 | 0.0% | 110 | 0.246 | 12 |

## Slice 20-49 played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.196 ± 0.015 | 0.722 | 0.118 | 0.196 | 0.212 | 0.0% | 25 | 0.339 | 1 |
| rules, α = 0.8, min support = 0.02 | 0.252 ± 0.016 | 0.820 | 0.153 | 0.252 | 0.260 | 0.0% | 97 | 0.291 | 13 |
| rules, α = 1.0, min support = 0.02 | 0.243 ± 0.016 | 0.806 | 0.146 | 0.243 | 0.260 | 0.0% | 71 | 0.313 | 13 |
| rules, α = 0.0, min support = 0.02 | 0.101 ± 0.011 | 0.490 | 0.062 | 0.101 | 0.097 | 0.0% | 188 | 0.083 | 13 |
| rules, interest, min support = 0.02 | 0.190 ± 0.015 | 0.712 | 0.115 | 0.190 | 0.188 | 0.0% | 107 | 0.223 | 13 |
| rules, α = 0.8, min support = 0.02, no fill | 0.252 ± 0.016 | 0.820 | 0.153 | 0.252 | 0.260 | 0.0% | 97 | 0.291 | 12 |
| rules, α = 1.0, min support = 0.02, no fill | 0.243 ± 0.016 | 0.806 | 0.146 | 0.243 | 0.260 | 0.0% | 71 | 0.313 | 12 |
| rules, α = 0.0, min support = 0.02, no fill | 0.101 ± 0.011 | 0.490 | 0.062 | 0.101 | 0.097 | 0.0% | 188 | 0.083 | 12 |
| rules, interest, min support = 0.02, no fill | 0.190 ± 0.015 | 0.712 | 0.115 | 0.190 | 0.188 | 0.0% | 107 | 0.223 | 12 |

## Slice 50- played games (500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.208 ± 0.012 | 0.878 | 0.208 | 0.119 | 0.253 | 0.0% | 41 | 0.305 | 1 |
| rules, α = 0.8, min support = 0.02 | 0.283 ± 0.014 | 0.946 | 0.283 | 0.165 | 0.325 | 0.0% | 86 | 0.256 | 13 |
| rules, α = 1.0, min support = 0.02 | 0.278 ± 0.014 | 0.934 | 0.278 | 0.160 | 0.330 | 0.0% | 69 | 0.281 | 13 |
| rules, α = 0.0, min support = 0.02 | 0.122 ± 0.010 | 0.690 | 0.122 | 0.070 | 0.137 | 0.0% | 155 | 0.070 | 13 |
| rules, interest, min support = 0.02 | 0.241 ± 0.013 | 0.926 | 0.241 | 0.137 | 0.280 | 0.0% | 87 | 0.193 | 13 |
| rules, α = 0.8, min support = 0.02, no fill | 0.283 ± 0.014 | 0.946 | 0.283 | 0.165 | 0.325 | 0.0% | 86 | 0.256 | 12 |
| rules, α = 1.0, min support = 0.02, no fill | 0.278 ± 0.014 | 0.934 | 0.278 | 0.160 | 0.330 | 0.0% | 69 | 0.281 | 12 |
| rules, α = 0.0, min support = 0.02, no fill | 0.122 ± 0.010 | 0.690 | 0.122 | 0.070 | 0.137 | 0.0% | 155 | 0.070 | 12 |
| rules, interest, min support = 0.02, no fill | 0.241 ± 0.013 | 0.926 | 0.241 | 0.137 | 0.280 | 0.0% | 87 | 0.193 | 12 |

## Mean over the slices (2500 players)

| configuration | normalized hit-rate | hit-rate | precision@10 | recall@10 | NDCG@10 | no reco | diversity | mean popularity | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| most popular | 0.255 | 0.540 | 0.089 | 0.237 | 0.209 | 0.0% | 23 | 0.361 | 1 |
| rules, α = 0.8, min support = 0.02 | 0.285 | 0.585 | 0.113 | 0.262 | 0.241 | 0.0% | 95 | 0.291 | 13 |
| rules, α = 1.0, min support = 0.02 | 0.276 | 0.574 | 0.110 | 0.253 | 0.239 | 0.0% | 72 | 0.307 | 13 |
| rules, α = 0.0, min support = 0.02 | 0.133 | 0.354 | 0.049 | 0.123 | 0.099 | 0.0% | 193 | 0.108 | 13 |
| rules, interest, min support = 0.02 | 0.249 | 0.538 | 0.094 | 0.228 | 0.196 | 0.0% | 109 | 0.240 | 13 |
| rules, α = 0.8, min support = 0.02, no fill | 0.270 | 0.570 | 0.112 | 0.246 | 0.232 | 3.0% | 95 | 0.285 | 12 |
| rules, α = 1.0, min support = 0.02, no fill | 0.261 | 0.559 | 0.108 | 0.238 | 0.230 | 3.0% | 72 | 0.301 | 12 |
| rules, α = 0.0, min support = 0.02, no fill | 0.118 | 0.338 | 0.048 | 0.107 | 0.090 | 3.0% | 192 | 0.096 | 12 |
| rules, interest, min support = 0.02, no fill | 0.234 | 0.522 | 0.093 | 0.213 | 0.187 | 3.0% | 109 | 0.233 | 12 |

