# LSH user-user model: tuning of the LSH parameters (step 2)

Generated on 2026-11-29 14:09.

## Setup

- data: C:\Users\kodja\Documents\DTU\computational_tools_for_data_science\GameRecommender\collaborative_filtering\data\steam_played.npz (all players); a game counts as played from 0 min (and > 0)
- model (unchanged by these parameters): w = idf, λ = 7.5, k = 150, MIN_GAMES = 3
- queries: 200 VALIDATION players per slice (seed 1, outside the test split), slices 2-4, 5-9, 10-19, 20-49, 50-; 20% of their games hidden
- reference: exact top-150 neighbors by brute force
- production load: 68255 queries (every player with >= 1 played game)
- current values in model.py: N_HASHES = 240, BANDS = 120, MAX_BUCKET = 5000

## Decision rule (fixed in advance)

Among the configurations with recall@k >= 90.0% in every slice, the one with the smallest total time (build + production load x query time). If none reaches it, the highest lowest-slice recall.

## Results

| configuration | threshold | recall@k | min slice | recall 2-4 | recall 5-9 | recall 10-19 | recall 20-49 | recall 50- | sim recall | no neighbor | hit-rate | candidates | build (s) | query (ms) | total (s) | memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact (brute force) **[selected]** | - | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.651 | 46787 | 0.0 | 8.46 | 577 | 0 |
| LSH 60 hashes, 60 bands x 1 rows, max bucket 5000 | 0.02 | 99.4% | 98.9% | 99.2% | 99.9% | 99.8% | 99.3% | 98.9% | 100.0% | 0.0% | 0.652 | 18534 | 1.8 | 15.63 | 1069 | 89 |
| LSH 60 hashes, 30 bands x 2 rows, max bucket 5000 | 0.18 | 49.9% | 36.1% | 64.0% | 57.4% | 51.8% | 40.2% | 36.1% | 89.2% | 0.3% | 0.642 | 1406 | 1.6 | 1.41 | 98 | 46 |
| LSH 60 hashes, 20 bands x 3 rows, max bucket 5000 | 0.37 | 10.5% | 3.9% | 20.3% | 13.9% | 9.8% | 4.6% | 3.9% | 30.5% | 3.0% | 0.504 | 68 | 1.3 | 0.55 | 39 | 31 |
| LSH 120 hashes, 120 bands x 1 rows, max bucket 5000 | 0.01 | 99.9% | 99.8% | 100.0% | 99.8% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.651 | 24205 | 2.7 | 18.63 | 1274 | 178 |
| LSH 120 hashes, 60 bands x 2 rows, max bucket 5000 | 0.13 | 73.4% | 64.6% | 79.1% | 79.1% | 76.8% | 67.3% | 64.6% | 96.0% | 0.0% | 0.648 | 3185 | 2.3 | 2.98 | 206 | 91 |
| LSH 120 hashes, 40 bands x 3 rows, max bucket 5000 | 0.29 | 21.4% | 11.4% | 33.5% | 27.6% | 21.5% | 13.2% | 11.4% | 58.0% | 0.7% | 0.592 | 251 | 2.3 | 0.83 | 59 | 63 |
| LSH 120 hashes, 30 bands x 4 rows, max bucket 5000 | 0.43 | 5.5% | 1.4% | 12.8% | 7.6% | 4.1% | 1.8% | 1.4% | 12.1% | 14.2% | 0.351 | 22 | 2.2 | 0.57 | 41 | 48 |
| LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 *[current]* | 0.09 | 89.1% | 85.3% | 89.4% | 92.1% | 91.1% | 87.5% | 85.3% | 98.8% | 0.0% | 0.650 | 5819 | 4.6 | 5.61 | 388 | 183 |
| LSH 240 hashes, 80 bands x 3 rows, max bucket 5000 | 0.23 | 33.2% | 20.7% | 49.1% | 41.2% | 33.1% | 21.9% | 20.7% | 74.4% | 0.2% | 0.623 | 491 | 4.1 | 1.28 | 92 | 125 |
| LSH 240 hashes, 60 bands x 4 rows, max bucket 5000 | 0.36 | 8.6% | 2.2% | 16.5% | 12.9% | 7.8% | 3.3% | 2.2% | 20.6% | 4.4% | 0.459 | 37 | 3.8 | 0.77 | 56 | 97 |

## Hit-rate per slice (recommendations made with the neighbors found)

| configuration | 2-4 | 5-9 | 10-19 | 20-49 | 50- |
|---|---|---|---|---|---|
| exact (brute force) | 0.385 | 0.430 | 0.620 | 0.880 | 0.940 |
| LSH 60 hashes, 60 bands x 1 rows, max bucket 5000 | 0.385 | 0.430 | 0.625 | 0.875 | 0.945 |
| LSH 60 hashes, 30 bands x 2 rows, max bucket 5000 | 0.365 | 0.400 | 0.615 | 0.870 | 0.960 |
| LSH 60 hashes, 20 bands x 3 rows, max bucket 5000 | 0.315 | 0.290 | 0.465 | 0.655 | 0.795 |
| LSH 120 hashes, 120 bands x 1 rows, max bucket 5000 | 0.385 | 0.430 | 0.620 | 0.880 | 0.940 |
| LSH 120 hashes, 60 bands x 2 rows, max bucket 5000 | 0.385 | 0.440 | 0.610 | 0.855 | 0.950 |
| LSH 120 hashes, 40 bands x 3 rows, max bucket 5000 | 0.350 | 0.345 | 0.570 | 0.800 | 0.895 |
| LSH 120 hashes, 30 bands x 4 rows, max bucket 5000 | 0.290 | 0.215 | 0.295 | 0.385 | 0.570 |
| LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 | 0.385 | 0.425 | 0.620 | 0.875 | 0.945 |
| LSH 240 hashes, 80 bands x 3 rows, max bucket 5000 | 0.365 | 0.430 | 0.590 | 0.815 | 0.915 |
| LSH 240 hashes, 60 bands x 4 rows, max bucket 5000 | 0.310 | 0.280 | 0.415 | 0.540 | 0.750 |

## Decision

**Selected: exact (brute force)** (fastest of the 3 configurations with recall@k >= 90.0% in every slice).

- recall@k 100.0% (lowest slice 100.0%), hit-rate 0.651 vs 0.651 with the exact search, total time 577 s vs 577 s for the exact search.
- vs the current values (LSH 240 hashes, 120 bands x 2 rows, max bucket 5000): lowest-slice recall 85.3% -> 100.0%, total time 388 s -> 577 s.

## Sensitivity to the recall target

| target | selected | lowest-slice recall | total (s) |
|---|---|---|---|
| 50.0% | LSH 120 hashes, 60 bands x 2 rows, max bucket 5000 | 64.6% | 206 |
| 70.0% | LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 | 85.3% | 388 |
| 80.0% | LSH 240 hashes, 120 bands x 2 rows, max bucket 5000 | 85.3% | 388 |
| 90.0% | exact (brute force) | 100.0% | 577 |
| 95.0% | exact (brute force) | 100.0% | 577 |
| 99.0% | exact (brute force) | 100.0% | 577 |
