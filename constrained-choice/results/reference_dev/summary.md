# reference_dev  (n = 100 travellers)

| Condition | P(h) | pull (pp) | logit pull | log-lik of true choice | accuracy |
|---|---|---|---|---|---|
| CAR_REMOVED | 0.66 [0.61, 0.71] | +14.8 [+8.7, +20.9] | 0.86 [0.54, 1.18] | -0.78 [-0.96, -0.63] | 0.64 [0.55, 0.73] |
| FORCED | 0.51 [0.47, 0.55] | -0.0 [-0.0, +0.0] | 0.00 [-0.00, 0.00] | -0.81 [-0.95, -0.70] | 0.70 [0.61, 0.79] |
| NONE | 0.51 [0.47, 0.55] | +0.0 [+0.0, +0.0] | 0.00 [0.00, 0.00] | -0.81 [-0.95, -0.70] | 0.70 [0.61, 0.79] |
| REAL | 0.77 [0.74, 0.80] | +26.1 [+21.8, +30.4] | 1.51 [1.27, 1.75] | -0.48 [-0.62, -0.36] | 0.83 [0.75, 0.90] |

| Contrast | estimate [95% CI] |
|---|---|
| positive_control: loglik REAL - NONE | 0.33 [0.18, 0.49] |
| pull REAL - pull FORCED | +26.1 [+21.8, +30.4] |
| discount D = 1 - pull_FORCED/pull_REAL | 1.00 [1.00, 1.00] |
| logit: pull REAL - pull FORCED | 1.51 [1.27, 1.75] |
| CAR_REMOVED (no-car histories): P(car) CAR_REMOVED - REAL | +21.0 [+17.1, +25.5] |
| CAR_REMOVED (no-car histories): log(P_train/P_sm) CAR_REMOVED - REAL | -0.02 [-0.04, -0.00] |

No-car histories: 44. Baselines on true held-out choice: modal-of-4 0.800, always-Swissmetro 0.620. h shares: {'sm': 61, 'train': 5, 'car': 34}