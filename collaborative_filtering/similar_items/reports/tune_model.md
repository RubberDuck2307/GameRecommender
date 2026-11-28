# LSH user-user model: tuning of the model parameters (step 1)

Generated on 2026-11-28 21:23 (5 min).

## Setup

- data: C:\Users\kodja\Documents\DTU\computational_tools_for_data_science\GameRecommender\collaborative_filtering\data\steam_played.npz (all players); a game counts as played from 0 min (and > 0)
- VALIDATION players (seed 1), drawn outside the test split of evaluate.py: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500
- 20% of their played games hidden (at least 1) and removed before the model is built; 10 recommendations; hit = a recommended game that was hidden
- exact neighbors (brute force, no LSH)
- grid: weighting ['count', 'idf'], MIN_GAMES [2, 3, 5, 10], λ [0, 2, 5, 7.5, 10, 15, 20], k [10, 20, 30, 50, 100, 150, 200, 300] (448 configurations)
- current values in model.py: w = idf, MIN_GAMES = 3, λ = 7.5, k = 200

## Metrics

With n = 10 recommendations, |H| hidden games and h hits for a player:

- **normalized hit-rate** = h / min(n, |H|): share of the games that could be found with n recommendations that were found (0 to 1 for every library size; = hit-rate when 1 game is hidden)
- hit-rate = 1 if h > 0 (1 good game or 6 count the same)
- precision@n = h / n (capped at |H| / n for small libraries); recall@n = h / |H| (capped at n / |H| for large libraries)

## Decision rule (fixed in advance)

Highest mean **normalized hit-rate** over the slices (each slice counts equally). ± = 95% confidence interval. Δ = paired difference with the winner on the same players; if its interval contains 0, the difference is not significant and the configuration is listed as equivalent.

## Decision

**Selected: w = idf, MIN_GAMES = 5, λ = 0, k = 300**, mean normalized hit-rate 0.363 ± 0.014 (hit-rate 0.667).
- vs the current values (w = idf, MIN_GAMES = 3, λ = 7.5, k = 200): normalized hit-rate 0.354 -> 0.363, Δ = +0.009 [+0.003, +0.015] (significant).
- 82 other configurations are not significantly worse (see the ranking).

## Ranking (top 20, normalized hit-rate per slice)

| # | configuration | mean normalized hit-rate | Δ vs winner [95% CI] | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | w = idf, MIN_GAMES = 5, λ = 0, k = 300 **[selected]** | 0.363 ± 0.014 | +0.000 [+0.000, +0.000] | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% |
| 2 | w = idf, MIN_GAMES = 3, λ = 2, k = 300 | 0.362 ± 0.014 | -0.001 [-0.006, +0.004] | 0.478 | 0.406 | 0.346 | 0.267 | 0.310 | 0.665 | 0.0% |
| 3 | w = idf, MIN_GAMES = 5, λ = 2, k = 300 | 0.360 ± 0.014 | -0.002 [-0.006, +0.002] | 0.472 | 0.408 | 0.345 | 0.267 | 0.310 | 0.664 | 0.0% |
| 4 | w = idf, MIN_GAMES = 2, λ = 2, k = 300 | 0.360 ± 0.014 | -0.002 [-0.007, +0.003] | 0.478 | 0.400 | 0.346 | 0.267 | 0.310 | 0.664 | 0.0% |
| 5 | w = idf, MIN_GAMES = 10, λ = 0, k = 150 | 0.360 ± 0.014 | -0.002 [-0.008, +0.004] | 0.480 | 0.404 | 0.343 | 0.264 | 0.310 | 0.661 | 0.0% |
| 6 | w = idf, MIN_GAMES = 5, λ = 0, k = 200 | 0.360 ± 0.014 | -0.003 [-0.008, +0.002] | 0.476 | 0.410 | 0.342 | 0.262 | 0.310 | 0.663 | 0.0% |
| 7 | w = idf, MIN_GAMES = 3, λ = 0, k = 300 | 0.360 ± 0.014 | -0.003 [-0.007, +0.002] | 0.480 | 0.398 | 0.346 | 0.266 | 0.310 | 0.664 | 0.0% |
| 8 | w = idf, MIN_GAMES = 5, λ = 5, k = 300 | 0.360 ± 0.014 | -0.003 [-0.008, +0.003] | 0.470 | 0.408 | 0.347 | 0.266 | 0.309 | 0.665 | 0.0% |
| 9 | w = idf, MIN_GAMES = 2, λ = 5, k = 300 | 0.360 ± 0.014 | -0.003 [-0.009, +0.002] | 0.472 | 0.402 | 0.350 | 0.265 | 0.309 | 0.665 | 0.0% |
| 10 | w = idf, MIN_GAMES = 10, λ = 2, k = 300 | 0.360 ± 0.014 | -0.003 [-0.009, +0.003] | 0.470 | 0.406 | 0.343 | 0.268 | 0.311 | 0.663 | 0.0% |
| 11 | w = count, MIN_GAMES = 5, λ = 15, k = 200 | 0.359 ± 0.014 | -0.003 [-0.011, +0.004] | 0.484 | 0.402 | 0.341 | 0.255 | 0.314 | 0.659 | 0.0% |
| 12 | w = count, MIN_GAMES = 3, λ = 20, k = 200 | 0.359 ± 0.014 | -0.004 [-0.011, +0.004] | 0.482 | 0.402 | 0.339 | 0.259 | 0.313 | 0.660 | 0.0% |
| 13 | w = idf, MIN_GAMES = 10, λ = 2, k = 200 | 0.359 ± 0.014 | -0.004 [-0.010, +0.002] | 0.476 | 0.398 | 0.345 | 0.264 | 0.312 | 0.664 | 0.0% |
| 14 | w = idf, MIN_GAMES = 3, λ = 5, k = 300 | 0.359 ± 0.014 | -0.004 [-0.010, +0.002] | 0.472 | 0.402 | 0.347 | 0.265 | 0.309 | 0.664 | 0.0% |
| 15 | w = idf, MIN_GAMES = 10, λ = 5, k = 300 | 0.359 ± 0.014 | -0.004 [-0.010, +0.002] | 0.472 | 0.404 | 0.341 | 0.268 | 0.308 | 0.662 | 0.0% |
| 16 | w = idf, MIN_GAMES = 10, λ = 0, k = 200 | 0.359 ± 0.014 | -0.004 [-0.010, +0.002] | 0.476 | 0.398 | 0.346 | 0.263 | 0.310 | 0.662 | 0.0% |
| 17 | w = count, MIN_GAMES = 3, λ = 10, k = 200 | 0.358 ± 0.014 | -0.004 [-0.012, +0.003] | 0.484 | 0.404 | 0.333 | 0.258 | 0.313 | 0.657 | 0.0% |
| 18 | w = idf, MIN_GAMES = 10, λ = 10, k = 300 | 0.358 ± 0.014 | -0.004 [-0.011, +0.002] | 0.474 | 0.400 | 0.343 | 0.267 | 0.308 | 0.664 | 0.0% |
| 19 | w = idf, MIN_GAMES = 10, λ = 0, k = 300 | 0.358 ± 0.014 | -0.005 [-0.010, +0.001] | 0.468 | 0.402 | 0.345 | 0.265 | 0.310 | 0.663 | 0.0% |
| 20 | w = idf, MIN_GAMES = 10, λ = 2, k = 150 | 0.358 ± 0.014 | -0.005 [-0.011, +0.002] | 0.478 | 0.396 | 0.341 | 0.266 | 0.310 | 0.660 | 0.0% |
| 141 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 200 *[current]* | 0.354 ± 0.014 | -0.009 [-0.015, -0.003] | 0.464 | 0.390 | 0.345 | 0.264 | 0.305 | 0.657 | 0.0% |

## Best configuration per slice

Useful to choose different parameters by library size. Δ = paired difference with the global winner on the players of the slice.

| slice | best configuration | normalized hit-rate | global winner | Δ [95% CI] |
|---|---|---|---|---|
| 2-4 | w = count, MIN_GAMES = 5, λ = 5, k = 150 | 0.494 | 0.486 | +0.008 [-0.013, +0.029] |
| 5-9 | w = idf, MIN_GAMES = 5, λ = 0, k = 200 | 0.410 | 0.400 | +0.010 [-0.005, +0.025] |
| 10-19 | w = idf, MIN_GAMES = 2, λ = 7.5, k = 300 | 0.352 | 0.351 | +0.001 [-0.009, +0.010] |
| 20-49 | w = idf, MIN_GAMES = 10, λ = 2, k = 300 | 0.268 | 0.266 | +0.002 [-0.001, +0.006] |
| 50- | w = count, MIN_GAMES = 2, λ = 7.5, k = 100 | 0.315 | 0.310 | +0.005 [-0.006, +0.016] |

## Sensitivity (one parameter varies, the others at the selected values; normalized hit-rate per slice)

### weighting

| weighting | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| count | 0.354 ± 0.014 | 0.482 | 0.382 | 0.340 | 0.255 | 0.310 | 0.653 | 0.0% | 119 |
| idf **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |

### min_games

| min_games | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.358 ± 0.014 | 0.470 | 0.398 | 0.344 | 0.266 | 0.310 | 0.662 | 0.0% | 227 |
| 3 | 0.360 ± 0.014 | 0.480 | 0.398 | 0.346 | 0.266 | 0.310 | 0.664 | 0.0% | 219 |
| 5 **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |
| 10 | 0.358 ± 0.014 | 0.468 | 0.402 | 0.345 | 0.265 | 0.310 | 0.663 | 0.0% | 211 |

### lam

| lam | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 0 **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |
| 2 | 0.360 ± 0.014 | 0.472 | 0.408 | 0.345 | 0.267 | 0.310 | 0.664 | 0.0% | 221 |
| 5 | 0.360 ± 0.014 | 0.470 | 0.408 | 0.347 | 0.266 | 0.309 | 0.665 | 0.0% | 236 |
| 7.5 | 0.355 ± 0.014 | 0.462 | 0.392 | 0.350 | 0.264 | 0.307 | 0.661 | 0.0% | 247 |
| 10 | 0.357 ± 0.014 | 0.470 | 0.394 | 0.347 | 0.265 | 0.308 | 0.663 | 0.0% | 258 |
| 15 | 0.355 ± 0.014 | 0.472 | 0.382 | 0.348 | 0.266 | 0.309 | 0.657 | 0.0% | 263 |
| 20 | 0.356 ± 0.014 | 0.476 | 0.388 | 0.347 | 0.264 | 0.307 | 0.659 | 0.0% | 266 |

### k

| k | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.232 ± 0.013 | 0.344 | 0.230 | 0.207 | 0.171 | 0.209 | 0.504 | 0.0% | 774 |
| 20 | 0.292 ± 0.014 | 0.396 | 0.312 | 0.275 | 0.224 | 0.253 | 0.587 | 0.0% | 665 |
| 30 | 0.320 ± 0.014 | 0.426 | 0.346 | 0.311 | 0.244 | 0.274 | 0.620 | 0.0% | 470 |
| 50 | 0.340 ± 0.014 | 0.454 | 0.368 | 0.330 | 0.256 | 0.291 | 0.642 | 0.0% | 322 |
| 100 | 0.350 ± 0.014 | 0.456 | 0.394 | 0.331 | 0.263 | 0.308 | 0.652 | 0.0% | 245 |
| 150 | 0.357 ± 0.014 | 0.476 | 0.396 | 0.336 | 0.266 | 0.311 | 0.658 | 0.0% | 233 |
| 200 | 0.360 ± 0.014 | 0.476 | 0.410 | 0.342 | 0.262 | 0.310 | 0.663 | 0.0% | 225 |
| 300 **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |

## Next step

Put the selected values in model.py, then run tune_lsh.py (N_HASHES, BANDS) with them, and measure the final figures on the test split with evaluate.py.
