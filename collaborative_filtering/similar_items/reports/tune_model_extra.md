# LSH user-user model: tuning of the model parameters (step 1)

Generated on 2026-11-28 21:31 (1 min).

## Setup

- data: C:\Users\kodja\Documents\DTU\computational_tools_for_data_science\GameRecommender\collaborative_filtering\data\steam_played.npz (all players); a game counts as played from 0 min (and > 0)
- VALIDATION players (seed 1), drawn outside the test split of evaluate.py: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500
- 20% of their played games hidden (at least 1) and removed before the model is built; 10 recommendations; hit = a recommended game that was hidden
- exact neighbors (brute force, no LSH)
- grid: weighting ['idf'], MIN_GAMES [3, 5], λ [0.0, 2.0, 7.5], k [200, 300, 500, 800] (24 configurations)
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
- 17 other configurations are not significantly worse (see the ranking).

## Ranking (top 20, normalized hit-rate per slice)

| # | configuration | mean normalized hit-rate | Δ vs winner [95% CI] | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | w = idf, MIN_GAMES = 5, λ = 0, k = 300 **[selected]** | 0.363 ± 0.014 | +0.000 [+0.000, +0.000] | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% |
| 2 | w = idf, MIN_GAMES = 3, λ = 0, k = 500 | 0.362 ± 0.014 | -0.001 [-0.006, +0.004] | 0.476 | 0.406 | 0.351 | 0.265 | 0.311 | 0.665 | 0.0% |
| 3 | w = idf, MIN_GAMES = 3, λ = 2, k = 300 | 0.362 ± 0.014 | -0.001 [-0.006, +0.004] | 0.478 | 0.406 | 0.346 | 0.267 | 0.310 | 0.665 | 0.0% |
| 4 | w = idf, MIN_GAMES = 5, λ = 0, k = 500 | 0.361 ± 0.014 | -0.002 [-0.007, +0.002] | 0.482 | 0.400 | 0.344 | 0.265 | 0.311 | 0.664 | 0.0% |
| 5 | w = idf, MIN_GAMES = 5, λ = 2, k = 300 | 0.360 ± 0.014 | -0.002 [-0.006, +0.002] | 0.472 | 0.408 | 0.345 | 0.267 | 0.310 | 0.664 | 0.0% |
| 6 | w = idf, MIN_GAMES = 3, λ = 0, k = 800 | 0.360 ± 0.014 | -0.002 [-0.008, +0.003] | 0.474 | 0.398 | 0.356 | 0.263 | 0.311 | 0.661 | 0.0% |
| 7 | w = idf, MIN_GAMES = 5, λ = 0, k = 200 | 0.360 ± 0.014 | -0.003 [-0.008, +0.002] | 0.476 | 0.410 | 0.342 | 0.262 | 0.310 | 0.663 | 0.0% |
| 8 | w = idf, MIN_GAMES = 3, λ = 0, k = 300 | 0.360 ± 0.014 | -0.003 [-0.007, +0.002] | 0.480 | 0.398 | 0.346 | 0.266 | 0.310 | 0.664 | 0.0% |
| 9 | w = idf, MIN_GAMES = 3, λ = 2, k = 500 | 0.360 ± 0.014 | -0.003 [-0.008, +0.002] | 0.474 | 0.406 | 0.342 | 0.268 | 0.309 | 0.665 | 0.0% |
| 10 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 500 | 0.360 ± 0.014 | -0.003 [-0.009, +0.003] | 0.470 | 0.404 | 0.348 | 0.267 | 0.310 | 0.665 | 0.0% |
| 11 | w = idf, MIN_GAMES = 5, λ = 2, k = 500 | 0.360 ± 0.014 | -0.003 [-0.008, +0.002] | 0.480 | 0.398 | 0.344 | 0.268 | 0.309 | 0.665 | 0.0% |
| 12 | w = idf, MIN_GAMES = 5, λ = 2, k = 800 | 0.360 ± 0.014 | -0.003 [-0.008, +0.002] | 0.472 | 0.400 | 0.352 | 0.260 | 0.314 | 0.662 | 0.0% |
| 13 | w = idf, MIN_GAMES = 5, λ = 7.5, k = 800 | 0.359 ± 0.014 | -0.003 [-0.009, +0.002] | 0.466 | 0.404 | 0.352 | 0.262 | 0.312 | 0.663 | 0.0% |
| 14 | w = idf, MIN_GAMES = 5, λ = 7.5, k = 500 | 0.359 ± 0.014 | -0.004 [-0.010, +0.002] | 0.464 | 0.408 | 0.346 | 0.267 | 0.310 | 0.664 | 0.0% |
| 15 | w = idf, MIN_GAMES = 5, λ = 0, k = 800 | 0.359 ± 0.014 | -0.004 [-0.009, +0.001] | 0.474 | 0.396 | 0.350 | 0.263 | 0.311 | 0.659 | 0.0% |
| 16 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 800 | 0.359 ± 0.014 | -0.004 [-0.010, +0.002] | 0.468 | 0.402 | 0.350 | 0.262 | 0.312 | 0.663 | 0.0% |
| 17 | w = idf, MIN_GAMES = 3, λ = 2, k = 800 | 0.359 ± 0.014 | -0.004 [-0.009, +0.001] | 0.472 | 0.398 | 0.349 | 0.260 | 0.314 | 0.660 | 0.0% |
| 18 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 300 | 0.357 ± 0.014 | -0.005 [-0.011, +0.001] | 0.472 | 0.392 | 0.351 | 0.264 | 0.307 | 0.663 | 0.0% |
| 19 | w = idf, MIN_GAMES = 3, λ = 2, k = 200 | 0.357 ± 0.014 | -0.006 [-0.011, -0.001] | 0.472 | 0.398 | 0.342 | 0.261 | 0.312 | 0.660 | 0.0% |
| 20 | w = idf, MIN_GAMES = 3, λ = 0, k = 200 | 0.356 ± 0.014 | -0.007 [-0.012, -0.001] | 0.462 | 0.402 | 0.344 | 0.263 | 0.310 | 0.658 | 0.0% |
| 24 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 200 *[current]* | 0.354 ± 0.014 | -0.009 [-0.015, -0.003] | 0.464 | 0.390 | 0.345 | 0.264 | 0.305 | 0.657 | 0.0% |

## Best configuration per slice

Useful to choose different parameters by library size. Δ = paired difference with the global winner on the players of the slice.

| slice | best configuration | normalized hit-rate | global winner | Δ [95% CI] |
|---|---|---|---|---|
| 2-4 | w = idf, MIN_GAMES = 5, λ = 0, k = 300 | 0.486 | 0.486 | +0.000 [+0.000, +0.000] |
| 5-9 | w = idf, MIN_GAMES = 5, λ = 0, k = 200 | 0.410 | 0.400 | +0.010 [-0.005, +0.025] |
| 10-19 | w = idf, MIN_GAMES = 3, λ = 0, k = 800 | 0.356 | 0.351 | +0.004 [-0.006, +0.015] |
| 20-49 | w = idf, MIN_GAMES = 3, λ = 2, k = 500 | 0.268 | 0.266 | +0.002 [-0.003, +0.008] |
| 50- | w = idf, MIN_GAMES = 3, λ = 2, k = 800 | 0.314 | 0.310 | +0.004 [-0.002, +0.010] |

## Sensitivity (one parameter varies, the others at the selected values; normalized hit-rate per slice)

### min_games

| min_games | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.360 ± 0.014 | 0.480 | 0.398 | 0.346 | 0.266 | 0.310 | 0.664 | 0.0% | 219 |
| 5 **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |

### lam

| lam | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |
| 2.0 | 0.360 ± 0.014 | 0.472 | 0.408 | 0.345 | 0.267 | 0.310 | 0.664 | 0.0% | 221 |
| 7.5 | 0.355 ± 0.014 | 0.462 | 0.392 | 0.350 | 0.264 | 0.307 | 0.661 | 0.0% | 247 |

### k

| k | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 200 | 0.360 ± 0.014 | 0.476 | 0.410 | 0.342 | 0.262 | 0.310 | 0.663 | 0.0% | 225 |
| 300 **[selected]** | 0.363 ± 0.014 | 0.486 | 0.400 | 0.351 | 0.266 | 0.310 | 0.667 | 0.0% | 214 |
| 500 | 0.361 ± 0.014 | 0.482 | 0.400 | 0.344 | 0.265 | 0.311 | 0.664 | 0.0% | 207 |
| 800 | 0.359 ± 0.014 | 0.474 | 0.396 | 0.350 | 0.263 | 0.311 | 0.659 | 0.0% | 200 |

## Next step

Put the selected values in model.py, then run tune_lsh.py (N_HASHES, BANDS) with them, and measure the final figures on the test split with evaluate.py.
