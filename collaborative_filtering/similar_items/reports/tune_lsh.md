# LSH user-user model: tuning of the LSH parameters (step 2)

Generated on 2026-11-28 21:43.

## Setup

- data: C:\Users\kodja\Documents\DTU\computational_tools_for_data_science\GameRecommender\collaborative_filtering\data\steam_played.npz (all players); a game counts as played from 0 min (and > 0)
- model (unchanged by these parameters): w = idf, λ = 7.5, k = 200, MIN_GAMES = 3
- queries: 200 VALIDATION players per slice (seed 1, outside the test split), slices 2-4, 5-9, 10-19, 20-49, 50-; 20% of their games hidden
- reference: exact top-200 neighbors by brute force
- production load: 68255 queries (every player with >= 1 played game)
- current values in model.py: N_HASHES = 240, BANDS = 120, MAX_BUCKET = 5000

## Decision rule (fixed in advance)

Among the configurations with recall@k >= 90.0% in every slice, the one with the smallest total time (build + production load x query time). If none reaches it, the highest lowest-slice recall.

## Results

| configuration | threshold | recall@k | min slice | recall 2-4 | recall 5-9 | recall 10-19 | recall 20-49 | recall 50- | sim recall | no neighbor | hit-rate | candidates | build (s) | query (ms) | total (s) | memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact (brute force) **[selected]** | - | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.659 | 46787 | 0.0 | 8.61 | 588 | 0 |
| LSH 60 hashes, 60 bands x 1 rows, max bucket 5000 | 0.02 | 99.3% | 98.8% | 99.0% | 99.8% | 99.7% | 99.1% | 98.8% | 99.9% | 0.0% | 0.658 | 18534 | 1.8 | 15.23 | 1041 | 89 |
| LSH 60 hashes, 30 bands x 2 rows, max bucket 5000 | 0.18 | 46.8% | 34.6% | 58.9% | 53.8% | 48.8% | 38.3% | 34.6% | 87.4% | 0.3% | 0.642 | 1406 | 1.5 | 1.60 | 111 | 46 |
| LSH 60 hashes, 20 bands x 3 rows, max bucket 5000 | 0.37 | 9.0% | 3.6% | 16.8% | 12.0% | 8.5% | 4.1% | 3.6% | 25.3% | 3.0% | 0.503 | 68 | 1.4 | 0.61 | 43 | 31 |
| LSH 120 hashes, 120 bands x 1 rows, max bucket 5000 | 0.01 | 99.9% | 99.8% | 100.0% | 99.8% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.659 | 24205 | 2.8 | 20.34 | 1391 | 178 |
| LSH 120 hashes, 60 bands x 2 rows, max bucket 5000 | 0.13 | 70.6% | 62.9% | 75.1% | 76.0% | 74.2% | 64.9% | 62.9% | 95.1% | 0.0% | 0.649 | 3185 | 2.5 | 3.43 | 237 | 91 |
| LSH 120 hashes, 40 bands x 3 rows, max bucket 5000 | 0.29 | 19.1% | 10.7% | 28.8% | 24.5% | 19.4% | 12.0% | 10.7% | 52.7% | 0.7% | 0.588 | 251 | 2.3 | 0.96 | 68 | 63 |
| LSH 120 hashes, 30 bands x 4 rows, max bucket 5000 | 0.43 | 4.6% | 1.2% | 10.3% | 6.3% | 3.5% | 1.6% | 1.2% | 9.6% | 14.2% | 0.351 | 22 | 2.4 | 0.58 | 42 | 48 |
| LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 *[current]* | 0.09 | 87.3% | 83.9% | 87.1% | 90.4% | 89.5% | 85.8% | 83.9% | 98.5% | 0.0% | 0.658 | 5819 | 5.0 | 6.33 | 437 | 183 |
| LSH 240 hashes, 80 bands x 3 rows, max bucket 5000 | 0.23 | 29.9% | 19.3% | 43.0% | 37.2% | 30.0% | 20.2% | 19.3% | 70.2% | 0.2% | 0.621 | 491 | 4.7 | 1.57 | 112 | 125 |
| LSH 240 hashes, 60 bands x 4 rows, max bucket 5000 | 0.36 | 7.2% | 2.0% | 13.2% | 10.8% | 6.8% | 2.9% | 2.0% | 16.4% | 4.4% | 0.457 | 37 | 4.4 | 1.40 | 100 | 97 |

## Hit-rate per slice (recommendations made with the neighbors found)

| configuration | 2-4 | 5-9 | 10-19 | 20-49 | 50- |
|---|---|---|---|---|---|
| exact (brute force) | 0.385 | 0.445 | 0.635 | 0.870 | 0.960 |
| LSH 60 hashes, 60 bands x 1 rows, max bucket 5000 | 0.385 | 0.445 | 0.635 | 0.870 | 0.955 |
| LSH 60 hashes, 30 bands x 2 rows, max bucket 5000 | 0.370 | 0.410 | 0.610 | 0.860 | 0.960 |
| LSH 60 hashes, 20 bands x 3 rows, max bucket 5000 | 0.315 | 0.285 | 0.465 | 0.655 | 0.795 |
| LSH 120 hashes, 120 bands x 1 rows, max bucket 5000 | 0.385 | 0.445 | 0.635 | 0.870 | 0.960 |
| LSH 120 hashes, 60 bands x 2 rows, max bucket 5000 | 0.395 | 0.410 | 0.630 | 0.865 | 0.945 |
| LSH 120 hashes, 40 bands x 3 rows, max bucket 5000 | 0.345 | 0.335 | 0.565 | 0.800 | 0.895 |
| LSH 120 hashes, 30 bands x 4 rows, max bucket 5000 | 0.290 | 0.215 | 0.295 | 0.385 | 0.570 |
| LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 | 0.375 | 0.440 | 0.635 | 0.885 | 0.955 |
| LSH 240 hashes, 80 bands x 3 rows, max bucket 5000 | 0.365 | 0.425 | 0.575 | 0.815 | 0.925 |
| LSH 240 hashes, 60 bands x 4 rows, max bucket 5000 | 0.310 | 0.270 | 0.415 | 0.540 | 0.750 |

## Decision

**Selected: exact (brute force)** (fastest of the 3 configurations with recall@k >= 90.0% in every slice).

- recall@k 100.0% (lowest slice 100.0%), hit-rate 0.659 vs 0.659 with the exact search, total time 588 s vs 588 s for the exact search.
- vs the current values (LSH 240 hashes, 120 bands x 2 rows, max bucket 5000): lowest-slice recall 83.9% -> 100.0%, total time 437 s -> 588 s.

## Sensitivity to the recall target

| target | selected | lowest-slice recall | total (s) |
|---|---|---|---|
| 50.0% | LSH 120 hashes, 60 bands x 2 rows, max bucket 5000 | 62.9% | 237 |
| 70.0% | LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 | 83.9% | 437 |
| 80.0% | LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 | 83.9% | 437 |
| 90.0% | exact (brute force) | 100.0% | 588 |
| 95.0% | exact (brute force) | 100.0% | 588 |
| 99.0% | exact (brute force) | 100.0% | 588 |
