# Findings

Computed from 200 grid rows: 5 seed(s) [0, 1, 2, 3, 4], 10 targets, 4 attacks, reference models per attack [8]. Values are mean ± std over seeds.

## 1. Does fraud leak more than normal? (RMIA)

Two-sided paired t-test across seeds, Holm-adjusted over targets. Seeds re-split the same dataset, so runs are not fully independent and p-values are approximate.

### TPR at 1% FPR (random = 0.01)

| Target | Seeds | Fraud | Normal | Fraud - normal | p | p (Holm) |
|---|---|---|---|---|---|---|
| mlp_plain | 5 | 0.1009 | 0.0099 | 0.0910 | 0.0951 | 0.8561 |
| mlp_regularised | 5 | 0.0414 | 0.0096 | 0.0319 | 0.2833 | 1.0000 |
| xgb_deep | 5 | 0.0468 | 0.0106 | 0.0363 | 0.4823 | 1.0000 |
| xgb_target | 5 | 0.0955 | 0.0105 | 0.0850 | 0.2206 | 1.0000 |
| dp_eps_inf | 5 | 0.0631 | 0.0098 | 0.0532 | 0.2424 | 1.0000 |
| dp_eps_10 | 5 | 0.0018 | 0.0100 | -0.0082 | 0.0127 | 0.1270 |
| dp_eps_5 | 5 | 0.0090 | 0.0101 | -0.0011 | 0.8545 | 1.0000 |
| dp_eps_2 | 5 | 0.0054 | 0.0102 | -0.0048 | 0.2433 | 1.0000 |
| dp_eps_1 | 5 | 0.0036 | 0.0100 | -0.0064 | 0.1323 | 1.0000 |
| dp_eps_0.5 | 5 | 0.0090 | 0.0098 | -0.0008 | 0.9024 | 1.0000 |

- Mean fraud value is higher than normal for 5 of 10 targets.
- Fraud significantly higher (Holm p < 0.05): none. Normal significantly higher: none.

### AUC (random = 0.5)

| Target | Seeds | Fraud | Normal | Fraud - normal | p | p (Holm) |
|---|---|---|---|---|---|---|
| mlp_plain | 5 | 0.7020 | 0.5005 | 0.2015 | <0.0001 | <0.0001 |
| mlp_regularised | 5 | 0.5782 | 0.4993 | 0.0789 | 0.0300 | 0.1802 |
| xgb_deep | 5 | 0.7735 | 0.4999 | 0.2736 | <0.0001 | <0.0001 |
| xgb_target | 5 | 0.7838 | 0.5006 | 0.2832 | <0.0001 | <0.0001 |
| dp_eps_inf | 5 | 0.6573 | 0.4999 | 0.1574 | 0.0004 | 0.0028 |
| dp_eps_10 | 5 | 0.5180 | 0.4998 | 0.0181 | 0.4802 | 1.0000 |
| dp_eps_5 | 5 | 0.5049 | 0.4997 | 0.0052 | 0.7638 | 1.0000 |
| dp_eps_2 | 5 | 0.4842 | 0.4995 | -0.0153 | 0.3592 | 1.0000 |
| dp_eps_1 | 5 | 0.4863 | 0.4994 | -0.0130 | 0.3915 | 1.0000 |
| dp_eps_0.5 | 5 | 0.5002 | 0.4997 | 0.0005 | 0.9747 | 1.0000 |

- Mean fraud value is higher than normal for 8 of 10 targets.
- Fraud significantly higher (Holm p < 0.05): mlp_plain, xgb_deep, xgb_target, dp_eps_inf. Normal significantly higher: none.

## 2. When is RMIA TPR at 0.1% FPR near random?

Random baseline: 0.001. "Near random" means the mean is at most 1.5 times that (0.0015), at that epsilon and every smaller one tested.

| Epsilon | TPR at 0.1% FPR | Ratio to random | AUPRC | AUPRC lost vs no DP |
|---|---|---|---|---|
| inf (no DP) | 0.00133 ± 0.00010 | 1.33 | 0.736 ± 0.065 | 0.000 ± 0.000 |
| 10 | 0.00094 ± 0.00016 | 0.94 | 0.668 ± 0.061 | 0.068 ± 0.030 |
| 5 | 0.00094 ± 0.00008 | 0.94 | 0.650 ± 0.065 | 0.086 ± 0.038 |
| 2 | 0.00084 ± 0.00016 | 0.84 | 0.651 ± 0.053 | 0.085 ± 0.040 |
| 1 | 0.00094 ± 0.00016 | 0.94 | 0.595 ± 0.038 | 0.141 ± 0.057 |
| 0.5 | 0.00094 ± 0.00016 | 0.94 | 0.300 ± 0.168 | 0.436 ± 0.197 |

- The TPR is already near random without DP (epsilon = inf) and at every smaller epsilon tested, so no drop caused by DP is shown by this metric.

## 3. Worst-case records

Vulnerability of a record = its mean RMIA score in runs that trained on it minus its mean score in runs that did not, over the target and reference models of every seed at epsilon = inf. 95% intervals bootstrap the runs. The top records are chosen by this same value, so their intervals are optimistic. The held-out test below is not affected.

- 20 of the 20 most exposed records are fraud.

| Row | Class | Vulnerability | 95% CI | Outlierness | At epsilon 10 | At epsilon 1 |
|---|---|---|---|---|---|---|
| 154286 | fraud | 1.0000 | 1.0000 to 1.0000 | 31.40 | 0.0000 | 0.0000 |
| 191267 | fraud | 0.9999 | 0.9999 to 1.0000 | 11.65 | 0.0001 | 0.0001 |
| 146790 | fraud | 0.9999 | 0.9999 to 1.0000 | 17.26 | -0.0000 | 0.0000 |
| 72757 | fraud | 0.9999 | 0.9998 to 1.0000 | 8.74 | 0.0001 | 0.0001 |
| 95534 | fraud | 0.9999 | 0.9998 to 0.9999 | 11.13 | -0.0000 | -0.0000 |
| 149145 | fraud | 0.9999 | 0.9998 to 1.0000 | 21.23 | 0.0000 | -0.0000 |
| 102782 | fraud | 0.9998 | 0.9997 to 1.0000 | 10.17 | -0.0000 | -0.0001 |
| 50537 | fraud | 0.9998 | 0.9997 to 0.9999 | 8.19 | 0.0000 | 0.0001 |
| 142557 | fraud | 0.9998 | 0.9997 to 0.9999 | 12.83 | 0.0000 | -0.0000 |
| 151103 | fraud | 0.9998 | 0.9997 to 0.9999 | 11.82 | 0.0000 | -0.0000 |
| 276071 | fraud | 0.9998 | 0.9997 to 0.9999 | 10.14 | 0.0001 | -0.0001 |
| 254395 | fraud | 0.9998 | 0.9997 to 0.9999 | 9.67 | 0.0001 | 0.0000 |
| 249239 | fraud | 0.9998 | 0.9997 to 0.9999 | 15.96 | -0.0001 | -0.0001 |
| 219025 | fraud | 0.9998 | 0.9998 to 0.9998 | 8.26 | -0.0001 | -0.0001 |
| 274382 | fraud | 0.9998 | 0.9996 to 0.9999 | 15.54 | 0.0000 | 0.0000 |
| 27362 | fraud | 0.9998 | 0.9997 to 0.9998 | 7.69 | -0.0000 | 0.0001 |
| 191074 | fraud | 0.9997 | 0.9996 to 0.9998 | 15.60 | -0.0000 | -0.0001 |
| 10498 | fraud | 0.9997 | 0.9996 to 0.9998 | 9.54 | -0.0001 | -0.0001 |
| 157585 | fraud | 0.9997 | 0.9995 to 0.9999 | 8.47 | 0.0000 | 0.0000 |
| 91671 | fraud | 0.9997 | 0.9994 to 0.9999 | 12.75 | 0.0000 | 0.0000 |

Outlierness = distance to the 10th nearest member of the same class (scaled features, averaged over seeds) plus log(1 + Amount). Spearman correlation with vulnerability:

| Records | Measure | n | Spearman |
|---|---|---|---|
| overall | outlierness | 268366 | 0.014 |
| overall | distance | 268366 | 0.006 |
| overall | log_amount | 268366 | 0.014 |
| fraud | outlierness | 466 | -0.152 |
| fraud | distance | 466 | -0.235 |
| fraud | log_amount | 466 | 0.046 |
| normal | outlierness | 267900 | 0.013 |
| normal | distance | 267900 | 0.005 |
| normal | log_amount | 267900 | 0.014 |

### Held-out worst case (top 1%, chosen on other seeds)

Records are selected on seeds 0-2 at each epsilon and attacked on 2 unseen seeds, pooling the target and reference models of a seed. A top-score tie counts as a false positive, so RMIA (a rank against 10,000 records) can reach 0 TPR when several non-members tie at 1.0. LiRA scores are continuous.

| Epsilon | Attack | Group | AUC | TPR at 0.1% FPR (%) | TPR at 1% FPR (%) | Non-members tied at top |
|---|---|---|---|---|---|---|
| inf (no DP) | RMIA | most vulnerable | 0.515 ± 0.004 | 0.000 ± 0.000 | 2.52 ± 0.48 | 16.5 |
| inf (no DP) | RMIA | most vulnerable fraud | 0.960 ± 0.003 | n/a | 0.00 ± 0.00 | 6.0 |
| inf (no DP) | RMIA | all records | 0.501 ± 0.000 | 0.114 ± 0.002 | 1.03 ± 0.00 | 172.0 |
| inf (no DP) | RMIA | all fraud | 0.649 ± 0.028 | 0.000 ± 0.000 | 0.00 ± 0.00 | 12.5 |
| inf (no DP) | LiRA | most vulnerable | 0.510 ± 0.005 | 0.274 ± 0.065 | 2.17 ± 0.35 | 0.5 |
| inf (no DP) | LiRA | most vulnerable fraud | 0.914 ± 0.047 | n/a | 38.94 ± 46.50 | 0.5 |
| inf (no DP) | LiRA | all records | 0.501 ± 0.001 | 0.100 ± 0.013 | 1.00 ± 0.01 | 1.0 |
| inf (no DP) | LiRA | all fraud | 0.563 ± 0.001 | 0.321 ± 0.151 | 1.23 ± 0.53 | 0.0 |
| 10 | RMIA | most vulnerable | 0.499 ± 0.006 | 0.000 ± 0.000 | 1.03 ± 0.04 | 8.0 |
| 10 | RMIA | most vulnerable fraud | 0.512 ± 0.010 | n/a | n/a | 3.5 |
| 10 | RMIA | all records | 0.500 ± 0.000 | 0.108 ± 0.004 | 1.00 ± 0.00 | 134.0 |
| 10 | RMIA | all fraud | 0.528 ± 0.009 | 0.000 ± 0.000 | 0.00 ± 0.00 | 30.0 |
| 10 | LiRA | most vulnerable | 0.496 ± 0.001 | 0.110 ± 0.103 | 0.93 ± 0.26 | 0.5 |
| 10 | LiRA | most vulnerable fraud | 0.482 ± 0.069 | n/a | n/a | 0.5 |
| 10 | LiRA | all records | 0.500 ± 0.001 | 0.102 ± 0.006 | 1.00 ± 0.00 | 1.0 |
| 10 | LiRA | all fraud | 0.536 ± 0.013 | 0.107 ± 0.151 | 1.55 ± 0.08 | 0.5 |
| 5 | RMIA | most vulnerable | 0.500 ± 0.004 | 0.156 ± 0.011 | 0.86 ± 0.07 | 3.0 |
| 5 | RMIA | most vulnerable fraud | 0.486 ± 0.030 | n/a | n/a | 1.5 |
| 5 | RMIA | all records | 0.500 ± 0.000 | 0.101 ± 0.010 | 0.99 ± 0.00 | 91.5 |
| 5 | RMIA | all fraud | 0.522 ± 0.008 | 0.000 ± 0.000 | 0.96 ± 1.36 | 15.5 |
| 5 | LiRA | most vulnerable | 0.498 ± 0.002 | 0.138 ± 0.015 | 0.96 ± 0.10 | 0.5 |
| 5 | LiRA | most vulnerable fraud | 0.531 ± 0.038 | n/a | n/a | 0.5 |
| 5 | LiRA | all records | 0.500 ± 0.001 | 0.099 ± 0.004 | 1.01 ± 0.01 | 1.0 |
| 5 | LiRA | all fraud | 0.530 ± 0.021 | 0.428 ± 0.605 | 1.34 ± 0.08 | 0.5 |
| 2 | RMIA | most vulnerable | 0.502 ± 0.002 | 0.019 ± 0.026 | 0.83 ± 0.12 | 6.0 |
| 2 | RMIA | most vulnerable fraud | 0.442 ± 0.012 | n/a | n/a | 1.5 |
| 2 | RMIA | all records | 0.500 ± 0.000 | 0.099 ± 0.006 | 1.00 ± 0.02 | 61.5 |
| 2 | RMIA | all fraud | 0.512 ± 0.019 | 0.000 ± 0.000 | 0.00 ± 0.00 | 25.5 |
| 2 | LiRA | most vulnerable | 0.499 ± 0.001 | 0.075 ± 0.027 | 1.05 ± 0.27 | 1.0 |
| 2 | LiRA | most vulnerable fraud | 0.483 ± 0.014 | n/a | n/a | 1.0 |
| 2 | LiRA | all records | 0.500 ± 0.001 | 0.101 ± 0.004 | 1.00 ± 0.01 | 1.0 |
| 2 | LiRA | all fraud | 0.526 ± 0.018 | 0.588 ± 0.378 | 1.50 ± 0.00 | 0.5 |
| 1 | RMIA | most vulnerable | 0.500 ± 0.002 | 0.055 ± 0.026 | 0.62 ± 0.06 | 3.0 |
| 1 | RMIA | most vulnerable fraud | 0.484 ± 0.126 | n/a | n/a | 0.5 |
| 1 | RMIA | all records | 0.500 ± 0.000 | 0.102 ± 0.016 | 1.01 ± 0.01 | 41.5 |
| 1 | RMIA | all fraud | 0.515 ± 0.016 | 0.000 ± 0.000 | 0.86 ± 1.21 | 19.0 |
| 1 | LiRA | most vulnerable | 0.496 ± 0.000 | 0.101 ± 0.040 | 1.05 ± 0.16 | 0.5 |
| 1 | LiRA | most vulnerable fraud | 0.479 ± 0.094 | n/a | n/a | 0.5 |
| 1 | LiRA | all records | 0.500 ± 0.001 | 0.102 ± 0.001 | 1.00 ± 0.00 | 1.0 |
| 1 | LiRA | all fraud | 0.530 ± 0.016 | 0.321 ± 0.303 | 1.18 ± 0.45 | 0.0 |
| 0.5 | RMIA | most vulnerable | 0.500 ± 0.001 | 0.056 ± 0.079 | 0.82 ± 0.11 | 4.0 |
| 0.5 | RMIA | most vulnerable fraud | n/a | n/a | n/a | 0.0 |
| 0.5 | RMIA | all records | 0.500 ± 0.000 | 0.079 ± 0.027 | 1.02 ± 0.03 | 14.0 |
| 0.5 | RMIA | all fraud | 0.512 ± 0.026 | 0.000 ± 0.000 | 0.53 ± 0.76 | 8.5 |
| 0.5 | LiRA | most vulnerable | 0.497 ± 0.003 | 0.083 ± 0.012 | 1.05 ± 0.22 | 0.0 |
| 0.5 | LiRA | most vulnerable fraud | n/a | n/a | n/a | 0.0 |
| 0.5 | LiRA | all records | 0.500 ± 0.001 | 0.102 ± 0.005 | 1.00 ± 0.01 | 1.0 |
| 0.5 | LiRA | all fraud | 0.527 ± 0.012 | 0.374 ± 0.529 | 1.66 ± 0.23 | 0.5 |

## 4. Model family

| Model | AUPRC | RMIA fraud AUC | RMIA normal AUC | LiRA fraud AUC | RMIA fraud TPR at 1% FPR (%) |
|---|---|---|---|---|---|
| MLP plain | 0.744 ± 0.064 | 0.702 ± 0.014 | 0.501 ± 0.001 | 0.607 ± 0.014 | 10.09 ± 9.35 |
| MLP regularised | 0.741 ± 0.045 | 0.578 ± 0.053 | 0.499 ± 0.002 | 0.520 ± 0.024 | 4.14 ± 5.75 |
| XGBoost tuned | 0.835 ± 0.033 | 0.784 ± 0.015 | 0.501 ± 0.002 | 0.812 ± 0.035 | 9.55 ± 13.08 |
| XGBoost deep | 0.824 ± 0.041 | 0.774 ± 0.014 | 0.500 ± 0.002 | 0.780 ± 0.037 | 4.68 ± 10.48 |

## 5. Privacy audit

One-run audit: each canary joins the training set with probability 0.5 and RMIA guesses which ones did. Each value is a measured lower bound on epsilon (95% test per setting), never an estimate of epsilon itself. A bound of 0 means this audit found no evidence of leakage, not that there is none.

| Promised epsilon | Canaries | n | Lower bound | Largest seed | Largest corrected | Canary AUC |
|---|---|---|---|---|---|---|
| inf (no DP) | all | 1000 | 2.121 ± 0.483 | 2.554 | 1.675 | 0.533 ± 0.024 |
| inf (no DP) | fraud | 234 | 2.043 ± 0.468 | 2.554 | 1.693 | 0.644 ± 0.021 |
| 10 | all | 1000 | 0.289 ± 0.182 | 0.430 | 0.000 | 0.517 ± 0.018 |
| 10 | fraud | 234 | 0.147 ± 0.088 | 0.229 | 0.000 | 0.554 ± 0.048 |
| 5 | fraud | 234 | 0.075 ± 0.089 | 0.198 | 0.000 | 0.542 ± 0.041 |
| 5 | all | 1000 | 0.291 ± 0.460 | 1.052 | 0.013 | 0.501 ± 0.021 |
| 2 | fraud | 234 | 0.152 ± 0.244 | 0.560 | 0.000 | 0.539 ± 0.036 |
| 2 | all | 1000 | 0.255 ± 0.456 | 1.052 | 0.013 | 0.507 ± 0.004 |
| 1 | all | 1000 | 0.265 ± 0.445 | 1.052 | 0.013 | 0.510 ± 0.013 |
| 1 | fraud | 234 | 0.096 ± 0.188 | 0.430 | 0.000 | 0.520 ± 0.047 |
| 0.5 | fraud | 234 | 0.086 ± 0.192 | 0.430 | 0.000 | 0.503 ± 0.053 |
| 0.5 | all | 1000 | 0.093 ± 0.189 | 0.430 | 0.000 | 0.506 ± 0.022 |

- Each bound is the largest over up to 48 guess-count settings. This is a multiple comparison choice without correction, so the joint confidence is below 95%. The corrected column divides the 5% level by the number of settings (Bonferroni).
- The binomial test ignores delta (1e-6), whose effect at this canary count is small.
- Uncorrected bound above the promised epsilon in any DP run: YES, 1.052 at promised epsilon 1 (all canaries).
- Corrected bound above the promised epsilon in any DP run: no.

### Re-test at epsilon 1

Added after an uncorrected bound passed the promise. Guess settings were fixed before training, with 40 new models, new canary draws and new noise.

| Canaries | Guessed in / out per run | Correct | Pooled bound | Corrected bound |
|---|---|---|---|---|
| all | 0 / 10 | 207 of 400 | 0.000 | 0.000 |
| all | 100 / 100 | 4044 of 8000 | 0.000 | 0.000 |
| fraud | 0 / 10 | 208 of 400 | 0.000 | 0.000 |
| fraud | 100 / 100 | 4038 of 8000 | 0.000 | 0.000 |

## 6. Output hardening

| Model | API returns | Attack | Fraud AUC | Fraud TPR at 1% FPR (%) | Overall TPR at 0.1% FPR (%) |
|---|---|---|---|---|---|
| MLP plain | Full probability | RMIA | 0.702 ± 0.014 | 10.09 ± 9.35 | 0.142 ± 0.011 |
| MLP plain | Full probability | LiRA | 0.607 ± 0.014 | 7.21 ± 7.43 | 0.100 ± 0.015 |
| MLP plain | Rounded to 2 decimals | RMIA | 0.688 ± 0.015 | 10.09 ± 9.35 | 0.143 ± 0.010 |
| MLP plain | Rounded to 2 decimals | LiRA | 0.633 ± 0.015 | 17.66 ± 1.76 | 0.144 ± 0.018 |
| MLP plain | Top label only | Label-only | 0.599 ± 0.022 | 0.00 ± 0.00 | 0.000 ± 0.000 |
| XGBoost tuned | Full probability | RMIA | 0.784 ± 0.015 | 9.55 ± 13.08 | 0.151 ± 0.021 |
| XGBoost tuned | Full probability | LiRA | 0.812 ± 0.035 | 27.57 ± 4.11 | 0.169 ± 0.020 |
| XGBoost tuned | Rounded to 2 decimals | RMIA | 0.724 ± 0.005 | 9.55 ± 13.08 | 0.153 ± 0.023 |
| XGBoost tuned | Rounded to 2 decimals | LiRA | 0.653 ± 0.034 | 21.98 ± 3.03 | 0.150 ± 0.024 |
| XGBoost tuned | Top label only | Label-only | 0.552 ± 0.011 | 0.00 ± 0.00 | 0.000 ± 0.000 |
| XGBoost deep | Full probability | RMIA | 0.774 ± 0.014 | 4.68 ± 10.48 | 0.151 ± 0.015 |
| XGBoost deep | Full probability | LiRA | 0.780 ± 0.037 | 25.95 ± 5.46 | 0.168 ± 0.022 |
| XGBoost deep | Rounded to 2 decimals | RMIA | 0.729 ± 0.021 | 4.68 ± 10.48 | 0.147 ± 0.011 |
| XGBoost deep | Rounded to 2 decimals | LiRA | 0.657 ± 0.037 | 22.88 ± 4.35 | 0.154 ± 0.018 |
| XGBoost deep | Top label only | Label-only | 0.547 ± 0.018 | 0.00 ± 0.00 | 0.000 ± 0.000 |
| DP ε=10 | Full probability | RMIA | 0.518 ± 0.051 | 0.18 ± 0.40 | 0.094 ± 0.016 |
| DP ε=10 | Full probability | LiRA | 0.546 ± 0.027 | 2.34 ± 1.51 | 0.099 ± 0.020 |
| DP ε=10 | Rounded to 2 decimals | RMIA | 0.516 ± 0.049 | 0.18 ± 0.40 | 0.088 ± 0.030 |
| DP ε=10 | Rounded to 2 decimals | LiRA | 0.523 ± 0.052 | 2.16 ± 1.03 | 0.089 ± 0.013 |
| DP ε=10 | Top label only | Label-only | 0.500 ± 0.020 | 0.72 ± 1.17 | 0.000 ± 0.000 |

- Label-only scores take few distinct values, so many records tie at the top and TPR at a low FPR falls to 0. Compare label-only by AUC.
- Utility cost of rounding and of label-only: zero for the bank's own decision, which is made on the unrounded score before anything is returned. A client that ranks by the returned score does lose detail.
- If a client re-applied the 0.5 threshold to the rounded score, at most 0.0004% of decisions would change (mean over seeds, worst model).
