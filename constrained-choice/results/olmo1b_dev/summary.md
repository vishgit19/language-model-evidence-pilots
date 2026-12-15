# olmo1b_dev  (n = 100 travellers)

Probability mass on A/B/C: mean 0.993, min 0.975

| Condition | P(h) | pull (pp) | logit pull | log-lik of true choice | accuracy |
|---|---|---|---|---|---|
| CAR_REMOVED | 0.41 [0.39, 0.43] | -4.2 [-9.0, +1.0] | 0.02 [-0.22, 0.28] | -0.95 [-1.00, -0.89] | 0.59 [0.49, 0.69] |
| FORCED | 0.46 [0.43, 0.49] | +1.3 [-2.7, +5.3] | 0.24 [0.04, 0.46] | -0.87 [-0.95, -0.80] | 0.67 [0.58, 0.76] |
| FORCED_ASSIST | 0.44 [0.40, 0.47] | -1.2 [-4.4, +2.1] | 0.12 [-0.05, 0.30] | -0.93 [-1.02, -0.84] | 0.64 [0.55, 0.73] |
| FORCED_HINT | 0.44 [0.42, 0.47] | -0.3 [-4.2, +3.6] | 0.18 [-0.03, 0.38] | -0.89 [-0.96, -0.83] | 0.63 [0.53, 0.72] |
| NONE | 0.45 [0.39, 0.50] | +0.0 [+0.0, +0.0] | 0.00 [0.00, 0.00] | -1.06 [-1.23, -0.88] | 0.62 [0.53, 0.71] |
| PLACEBO | 0.37 [0.35, 0.39] | -7.6 [-12.3, -2.7] | -0.12 [-0.37, 0.13] | -1.01 [-1.05, -0.96] | 0.51 [0.41, 0.61] |
| REAL | 0.38 [0.36, 0.40] | -7.2 [-12.2, -1.9] | -0.11 [-0.36, 0.16] | -1.00 [-1.05, -0.95] | 0.51 [0.41, 0.61] |
| REAL_HINT | 0.38 [0.36, 0.40] | -6.9 [-11.8, -1.8] | -0.09 [-0.34, 0.17] | -1.00 [-1.04, -0.95] | 0.54 [0.44, 0.64] |

| Contrast | estimate [95% CI] |
|---|---|
| positive_control: loglik REAL - NONE | 0.06 [-0.12, 0.23] |
| pull REAL - pull FORCED | -8.5 [-11.0, -5.9] |
| discount D = 1 - pull_FORCED/pull_REAL | 1.18 [0.76, 3.31] |
| logit: pull REAL - pull FORCED | -0.35 [-0.46, -0.24] |
| pull PLACEBO - pull REAL | -0.5 [-1.0, +0.1] |
| pull FORCED_ASSIST - pull FORCED | -2.4 [-3.4, -1.6] |
| hint effect on FORCED (pull FORCED - FORCED_HINT) | +1.6 [+0.9, +2.3] |
| hint effect on REAL (pull REAL - REAL_HINT) | -0.3 [-0.8, +0.2] |
| selectivity of hint (FORCED effect - REAL effect) | +1.9 [+1.1, +2.6] |
| discount with hint D_hint | 0.95 [0.62, 2.73] |
| CAR_REMOVED (no-car histories): P(car) CAR_REMOVED - REAL | -7.1 [-8.7, -5.6] |
| CAR_REMOVED (no-car histories): log(P_train/P_sm) CAR_REMOVED - REAL | -0.05 [-0.11, 0.01] |

No-car histories: 44. Baselines on true held-out choice: modal-of-4 0.800, always-Swissmetro 0.620. h shares: {'sm': 61, 'train': 5, 'car': 34}