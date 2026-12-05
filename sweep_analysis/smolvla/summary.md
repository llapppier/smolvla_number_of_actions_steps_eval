# SmolVLA: n_action_steps (execution horizon) sweep

Levels: [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50] · reference: n=10 · repeats used: [0] · episodes per level: 2000

## Success rate per suite (%)

| Suite | 1 | 5 | 10 (ref) | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Spatial | 73.6* | 67.4 | 65.0 | 62.6 | 62.2 | 59.6 | 58.2 | 49.6* | 51.0* | 48.8* | 47.8* |
| Object | 90.2 | 90.2 | 91.4 | 87.8 | 86.0 | 79.6* | 81.0* | 80.2* | 68.8* | 59.0* | 56.8* |
| Goal | 78.4 | 73.4 | 75.4 | 77.4 | 74.4 | 69.4 | 67.0* | 66.8* | 60.4* | 59.8* | 60.2* |
| Long | 45.0 | 46.6 | 47.8 | 46.6 | 44.4 | 38.4* | 37.4* | 38.0* | 34.2* | 30.2* | 30.0* |
| All suites | 71.8 | 69.4 | 69.9 | 68.6 | 66.8 | 61.7* | 60.9* | 58.7* | 53.6* | 49.5* | 48.7* |

\* differs from n=10 (paired McNemar test, Holm-adjusted p < 0.05 over all 50 comparisons). 95% CI half-width: 2.4–4.4 pp per suite, 1.7–2.1 pp for all suites. Episodes per cell: 500 per suite, 2,000 for all suites. Long = LIBERO-10.

## Paired change in success vs n=10 (percentage points)

| Suite | 1 | 5 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Spatial | +8.6* | +2.4 | -2.4 | -2.8 | -5.4 | -6.8 | -15.4* | -14.0* | -16.2* | -17.2* |
| Object | -1.2 | -1.2 | -3.6 | -5.4 | -11.8* | -10.4* | -11.2* | -22.6* | -32.4* | -34.6* |
| Goal | +3.0 | -2.0 | +2.0 | -1.0 | -6.0 | -8.4* | -8.6* | -15.0* | -15.6* | -15.2* |
| Long | -2.8 | -1.2 | -1.2 | -3.4 | -9.4* | -10.4* | -9.8* | -13.6* | -17.6* | -17.8* |
| All suites | +1.9 | -0.5 | -1.3 | -3.1 | -8.1* | -9.0* | -11.2* | -16.3* | -20.4* | -21.2* |

Negative = lower success than at n=10. Episodes matched on task, initial state and seed (500 pairs per suite). \* differs from n=10 (paired McNemar test, Holm-adjusted p < 0.05 over all 50 comparisons). Bootstrap 95% CIs and exact p-values: tables/paired_vs_ref_detail.csv.

## Compute time per control step

| Horizon | Median ms/step | 25th–75th pct | Relative to n=10 |
|---|---|---|---|
| 1 | 442.6 | 303.4–451.7 | 12.0× |
| 5 | 91.0 | 66.8–97.3 | 2.5× |
| 10 | 36.8 | 34.4–39.9 | 1.0× |
| 15 | 34.5 | 29.6–38.9 | 0.9× |
| 20 | 30.1 | 25.4–34.2 | 0.8× |
| 25 | 26.1 | 23.0–29.9 | 0.7× |
| 30 | 24.2 | 21.4–27.9 | 0.7× |
| 35 | 22.7 | 20.2–26.1 | 0.6× |
| 40 | 20.7 | 18.0–24.3 | 0.6× |
| 45 | 20.5 | 18.2–23.7 | 0.6× |
| 50 | 20.2 | 17.5–23.6 | 0.5× |

Episode wall-clock time / control steps, synchronous execution; 2,000 episodes per horizon, measured with 6 evaluation shards running in parallel on one GPU, so compare horizons rather than absolute values.

## The 10 tasks that change most across horizons

| Suite | Task | Best horizon | Success % | Worst horizon | Success % | Range (pp) |
|---|---|---|---|---|---|---|
| Object | 2 | 1 | 98 | 45 | 44 | 54 |
| Object | 5 | 5 | 78 | 45 | 28 | 50 |
| Object | 1 | 10 | 98 | 50 | 52 | 46 |
| Object | 7 | 1 | 94 | 50 | 48 | 46 |
| Goal | 9 | 1 | 68 | 50 | 22 | 46 |
| Long | 1 | 10 | 68 | 45 | 24 | 44 |
| Spatial | 1 | 20 | 90 | 50 | 48 | 42 |
| Spatial | 4 | 1 | 76 | 50 | 34 | 42 |
| Object | 0 | 20 | 94 | 50 | 52 | 42 |
| Object | 3 | 5 | 94 | 50 | 52 | 42 |

Range = success at the best horizon minus success at the worst. With 50 episodes per cell part of every range is noise (the range is biased upward), so use it to rank tasks, not as an effect size. Full list: tables/task_sensitivity.csv.

## Success rate per task (%)

| Suite | Task | 1 | 5 | 10 (ref) | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Spatial | 0 | 72 | 74 | 68 | 70 | 56 | 62 | 66 | 52 | 62 | 42 | 56 |
| Spatial | 1 | 88 | 82 | 88 | 72 | 90 | 80 | 84 | 68 | 66 | 68 | 48 |
| Spatial | 2 | 84 | 84 | 68 | 68 | 76 | 70 | 58 | 56 | 62 | 48 | 44 |
| Spatial | 3 | 70 | 60 | 58 | 66 | 50 | 64 | 44 | 40 | 42 | 50 | 46 |
| Spatial | 4 | 76 | 62 | 42 | 50 | 56 | 52 | 66 | 44 | 46 | 46 | 34 |
| Spatial | 5 | 42 | 42 | 40 | 32 | 26 | 20 | 16 | 14 | 18 | 16 | 16 |
| Spatial | 6 | 78 | 72 | 76 | 66 | 64 | 68 | 70 | 54 | 50 | 50 | 70 |
| Spatial | 7 | 70 | 62 | 74 | 66 | 66 | 62 | 56 | 50 | 46 | 56 | 58 |
| Spatial | 8 | 80 | 66 | 64 | 70 | 70 | 60 | 58 | 58 | 62 | 64 | 48 |
| Spatial | 9 | 76 | 70 | 72 | 66 | 68 | 58 | 64 | 60 | 56 | 48 | 58 |
| Object | 0 | 84 | 86 | 90 | 90 | 94 | 72 | 74 | 74 | 66 | 54 | 52 |
| Object | 1 | 94 | 92 | 98 | 88 | 84 | 78 | 84 | 86 | 64 | 62 | 52 |
| Object | 2 | 98 | 92 | 94 | 94 | 90 | 70 | 84 | 72 | 60 | 44 | 46 |
| Object | 3 | 92 | 94 | 94 | 84 | 80 | 82 | 78 | 74 | 60 | 58 | 52 |
| Object | 4 | 80 | 86 | 88 | 98 | 96 | 90 | 90 | 74 | 74 | 66 | 66 |
| Object | 5 | 68 | 78 | 74 | 60 | 60 | 74 | 70 | 78 | 56 | 28 | 40 |
| Object | 6 | 98 | 98 | 100 | 100 | 96 | 96 | 92 | 100 | 94 | 80 | 64 |
| Object | 7 | 94 | 94 | 86 | 80 | 80 | 60 | 70 | 70 | 52 | 50 | 48 |
| Object | 8 | 96 | 96 | 98 | 98 | 96 | 94 | 90 | 92 | 84 | 76 | 70 |
| Object | 9 | 98 | 86 | 92 | 86 | 84 | 80 | 78 | 82 | 78 | 72 | 78 |
| Goal | 0 | 56 | 60 | 58 | 68 | 56 | 34 | 42 | 52 | 42 | 54 | 50 |
| Goal | 1 | 88 | 90 | 88 | 96 | 94 | 92 | 96 | 92 | 84 | 72 | 74 |
| Goal | 2 | 78 | 80 | 72 | 84 | 70 | 76 | 80 | 70 | 58 | 60 | 58 |
| Goal | 3 | 50 | 40 | 62 | 70 | 68 | 60 | 36 | 36 | 44 | 46 | 44 |
| Goal | 4 | 94 | 92 | 92 | 92 | 94 | 90 | 80 | 76 | 76 | 76 | 82 |
| Goal | 5 | 90 | 78 | 88 | 76 | 82 | 66 | 72 | 76 | 56 | 68 | 68 |
| Goal | 6 | 70 | 66 | 70 | 74 | 66 | 68 | 58 | 54 | 52 | 44 | 42 |
| Goal | 7 | 100 | 98 | 100 | 98 | 96 | 98 | 96 | 96 | 94 | 94 | 92 |
| Goal | 8 | 90 | 80 | 72 | 70 | 84 | 76 | 68 | 84 | 66 | 60 | 70 |
| Goal | 9 | 68 | 50 | 52 | 46 | 34 | 34 | 42 | 32 | 32 | 24 | 22 |
| Long | 0 | 24 | 24 | 26 | 34 | 28 | 30 | 18 | 30 | 18 | 6 | 8 |
| Long | 1 | 54 | 46 | 68 | 56 | 56 | 30 | 28 | 40 | 48 | 24 | 32 |
| Long | 2 | 44 | 66 | 64 | 64 | 70 | 66 | 64 | 52 | 62 | 54 | 52 |
| Long | 3 | 84 | 74 | 68 | 70 | 62 | 64 | 58 | 50 | 52 | 48 | 56 |
| Long | 4 | 6 | 12 | 14 | 0 | 12 | 6 | 4 | 6 | 2 | 0 | 0 |
| Long | 5 | 72 | 76 | 68 | 78 | 68 | 68 | 68 | 56 | 58 | 62 | 52 |
| Long | 6 | 64 | 44 | 42 | 44 | 40 | 36 | 32 | 40 | 30 | 26 | 22 |
| Long | 7 | 32 | 32 | 34 | 32 | 28 | 32 | 28 | 28 | 14 | 18 | 16 |
| Long | 8 | 20 | 32 | 46 | 46 | 34 | 22 | 28 | 32 | 30 | 20 | 32 |
| Long | 9 | 50 | 60 | 48 | 42 | 46 | 30 | 46 | 46 | 28 | 44 | 30 |

50 episodes per cell; 95% Wilson intervals up to ±13 pp. Long = LIBERO-10.
