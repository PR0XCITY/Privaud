# Findings

Computed from 160 grid rows: 5 seed(s) [0, 1, 2, 3, 4], 8 targets, 4 attacks, reference models per attack [8]. Values are mean ± std over seeds.

## 1. Does fraud leak more than normal? (RMIA)

Two-sided paired t-test across seeds, Holm-adjusted over targets. Seeds re-split the same dataset, so runs are not fully independent and p-values are approximate.

### TPR at 1% FPR (random = 0.01)

| Target | Seeds | Fraud | Normal | Fraud - normal | p | p (Holm) |
|---|---|---|---|---|---|---|
| mlp_plain | 5 | 0.1009 | 0.0099 | 0.0910 | 0.0951 | 0.6659 |
| mlp_regularised | 5 | 0.0414 | 0.0096 | 0.0319 | 0.2833 | 1.0000 |
| dp_eps_inf | 5 | 0.0631 | 0.0098 | 0.0532 | 0.2424 | 1.0000 |
| dp_eps_10 | 5 | 0.0018 | 0.0100 | -0.0082 | 0.0127 | 0.1016 |
| dp_eps_5 | 5 | 0.0090 | 0.0101 | -0.0011 | 0.8545 | 1.0000 |
| dp_eps_2 | 5 | 0.0054 | 0.0102 | -0.0048 | 0.2433 | 1.0000 |
| dp_eps_1 | 5 | 0.0036 | 0.0100 | -0.0064 | 0.1323 | 0.7937 |
| dp_eps_0.5 | 5 | 0.0090 | 0.0098 | -0.0008 | 0.9024 | 1.0000 |

- Mean fraud value is higher than normal for 3 of 8 targets.
- Fraud significantly higher (Holm p < 0.05): none. Normal significantly higher: none.

### AUC (random = 0.5)

| Target | Seeds | Fraud | Normal | Fraud - normal | p | p (Holm) |
|---|---|---|---|---|---|---|
| mlp_plain | 5 | 0.7020 | 0.5005 | 0.2015 | <0.0001 | <0.0001 |
| mlp_regularised | 5 | 0.5782 | 0.4993 | 0.0789 | 0.0300 | 0.1802 |
| dp_eps_inf | 5 | 0.6573 | 0.4999 | 0.1574 | 0.0004 | 0.0028 |
| dp_eps_10 | 5 | 0.5180 | 0.4998 | 0.0181 | 0.4802 | 1.0000 |
| dp_eps_5 | 5 | 0.5049 | 0.4997 | 0.0052 | 0.7638 | 1.0000 |
| dp_eps_2 | 5 | 0.4842 | 0.4995 | -0.0153 | 0.3592 | 1.0000 |
| dp_eps_1 | 5 | 0.4863 | 0.4994 | -0.0130 | 0.3915 | 1.0000 |
| dp_eps_0.5 | 5 | 0.5002 | 0.4997 | 0.0005 | 0.9747 | 1.0000 |

- Mean fraud value is higher than normal for 6 of 8 targets.
- Fraud significantly higher (Holm p < 0.05): mlp_plain, dp_eps_inf. Normal significantly higher: none.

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
