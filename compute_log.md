# Compute log

| Who | Machine | Run | Time for fit and validation scoring | Seed | Outcome |
|---|---|---|---:|---:|---|
| Bassem (assisted) | Linux x86_64 CPU, 2 BLAS threads, scikit-learn 1.8.0 | Logistic grid, C = 0.01 / 0.1 / 1 | 2.55 / 3.19 / 4.53 s | 0 | All converged. Selected C = 0.01 by validation NLL. |
| Bassem (assisted) | Same | Reproduction after removing pandas dependency, same grid | 2.33 / 3.14 / 4.58 s | 0 | Same validation scores and selection. Exported val/cal/test probabilities. |
