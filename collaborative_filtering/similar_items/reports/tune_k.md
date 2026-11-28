# LSH user-user model: tuning of the model parameters (step 1)

Generated on 2026-11-28 21:46 (1 min).

## Setup

- data: C:\Users\kodja\Documents\DTU\computational_tools_for_data_science\GameRecommender\collaborative_filtering\data\steam_played.npz (all players); a game counts as played from 0 min (and > 0)
- VALIDATION players (seed 1), drawn outside the test split of evaluate.py: 2-4: 500, 5-9: 500, 10-19: 500, 20-49: 500, 50-: 500
- 20% of their played games hidden (at least 1) and removed before the model is built; 10 recommendations; hit = a recommended game that was hidden
- exact neighbors (brute force, no LSH)
- grid: weighting ['idf'], MIN_GAMES [3], λ [7.5], k [10, 20, 30, 50, 100, 150, 200, 300, 500, 800] (10 configurations)
- current values in model.py: w = idf, MIN_GAMES = 3, λ = 7.5, k = 200

## Metrics

With n = 10 recommendations, |H| hidden games and h hits for a player:

- **normalized hit-rate** = h / min(n, |H|): share of the games that could be found with n recommendations that were found (0 to 1 for every library size; = hit-rate when 1 game is hidden)
- hit-rate = 1 if h > 0 (1 good game or 6 count the same)
- precision@n = h / n (capped at |H| / n for small libraries); recall@n = h / |H| (capped at n / |H| for large libraries)

## Decision rule (fixed in advance)

Highest mean **normalized hit-rate** over the slices (each slice counts equally). ± = 95% confidence interval. Δ = paired difference with the winner on the same players; if its interval contains 0, the difference is not significant and the configuration is listed as equivalent.

## Decision

**Selected: w = idf, MIN_GAMES = 3, λ = 7.5, k = 500**, mean normalized hit-rate 0.360 ± 0.014 (hit-rate 0.665).
- vs the current values (w = idf, MIN_GAMES = 3, λ = 7.5, k = 200): normalized hit-rate 0.354 -> 0.360, Δ = +0.006 [+0.001, +0.012] (significant).
- 3 other configurations are not significantly worse (see the ranking).

## Ranking (top 20, normalized hit-rate per slice)

| # | configuration | mean normalized hit-rate | Δ vs winner [95% CI] | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 500 **[selected]** | 0.360 ± 0.014 | +0.000 [+0.000, +0.000] | 0.470 | 0.404 | 0.348 | 0.267 | 0.310 | 0.665 | 0.0% |
| 2 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 800 | 0.359 ± 0.014 | -0.001 [-0.006, +0.003] | 0.468 | 0.402 | 0.350 | 0.262 | 0.312 | 0.663 | 0.0% |
| 3 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 300 | 0.357 ± 0.014 | -0.003 [-0.007, +0.002] | 0.472 | 0.392 | 0.351 | 0.264 | 0.307 | 0.663 | 0.0% |
| 4 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 150 | 0.356 ± 0.014 | -0.004 [-0.011, +0.002] | 0.482 | 0.390 | 0.339 | 0.260 | 0.308 | 0.656 | 0.0% |
| 5 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 200 *[current]* | 0.354 ± 0.014 | -0.006 [-0.012, -0.001] | 0.464 | 0.390 | 0.345 | 0.264 | 0.305 | 0.657 | 0.0% |
| 6 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 100 | 0.351 ± 0.014 | -0.009 [-0.016, -0.002] | 0.466 | 0.382 | 0.337 | 0.264 | 0.306 | 0.654 | 0.0% |
| 7 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 50 | 0.342 ± 0.014 | -0.018 [-0.026, -0.010] | 0.450 | 0.386 | 0.330 | 0.253 | 0.291 | 0.644 | 0.0% |
| 8 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 30 | 0.316 ± 0.014 | -0.044 [-0.054, -0.034] | 0.408 | 0.346 | 0.318 | 0.242 | 0.267 | 0.615 | 0.0% |
| 9 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 20 | 0.287 ± 0.014 | -0.073 [-0.083, -0.062] | 0.364 | 0.308 | 0.286 | 0.227 | 0.251 | 0.582 | 0.0% |
| 10 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 10 | 0.221 ± 0.012 | -0.139 [-0.151, -0.127] | 0.286 | 0.232 | 0.214 | 0.170 | 0.203 | 0.493 | 0.0% |

## Best configuration per slice

Useful to choose different parameters by library size. Δ = paired difference with the global winner on the players of the slice.

| slice | best configuration | normalized hit-rate | global winner | Δ [95% CI] |
|---|---|---|---|---|
| 2-4 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 150 | 0.482 | 0.470 | +0.012 [-0.009, +0.033] |
| 5-9 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 500 | 0.404 | 0.404 | +0.000 [+0.000, +0.000] |
| 10-19 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 300 | 0.351 | 0.348 | +0.003 [-0.008, +0.013] |
| 20-49 | w = idf, MIN_GAMES = 3, λ = 7.5, k = 500 | 0.267 | 0.267 | +0.000 [+0.000, +0.000] |
| 50- | w = idf, MIN_GAMES = 3, λ = 7.5, k = 800 | 0.312 | 0.310 | +0.001 [-0.003, +0.006] |

## Sensitivity (one parameter varies, the others at the selected values; normalized hit-rate per slice)

### k

| k | mean normalized hit-rate | 2-4 | 5-9 | 10-19 | 20-49 | 50- | mean hit-rate | no reco (2-4) | diversity (2-4) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.221 ± 0.012 | 0.286 | 0.232 | 0.214 | 0.170 | 0.203 | 0.493 | 0.0% | 940 |
| 20 | 0.287 ± 0.014 | 0.364 | 0.308 | 0.286 | 0.227 | 0.251 | 0.582 | 0.0% | 819 |
| 30 | 0.316 ± 0.014 | 0.408 | 0.346 | 0.318 | 0.242 | 0.267 | 0.615 | 0.0% | 619 |
| 50 | 0.342 ± 0.014 | 0.450 | 0.386 | 0.330 | 0.253 | 0.291 | 0.644 | 0.0% | 399 |
| 100 | 0.351 ± 0.014 | 0.466 | 0.382 | 0.337 | 0.264 | 0.306 | 0.654 | 0.0% | 306 |
| 150 | 0.356 ± 0.014 | 0.482 | 0.390 | 0.339 | 0.260 | 0.308 | 0.656 | 0.0% | 273 |
| 200 | 0.354 ± 0.014 | 0.464 | 0.390 | 0.345 | 0.264 | 0.305 | 0.657 | 0.0% | 260 |
| 300 | 0.357 ± 0.014 | 0.472 | 0.392 | 0.351 | 0.264 | 0.307 | 0.663 | 0.0% | 253 |
| 500 **[selected]** | 0.360 ± 0.014 | 0.470 | 0.404 | 0.348 | 0.267 | 0.310 | 0.665 | 0.0% | 237 |
| 800 | 0.359 ± 0.014 | 0.468 | 0.402 | 0.350 | 0.262 | 0.312 | 0.663 | 0.0% | 220 |

## Next step

Put the selected values in model.py, then run tune_lsh.py (N_HASHES, BANDS) with them, and measure the final figures on the test split with evaluate.py.
