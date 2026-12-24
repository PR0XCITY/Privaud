# Results

Can an attacker tell whether a transaction was used to train a fraud detection model, and does
differentially private training (DP-SGD) prevent it? Ten models, four attacks, five seeds each.
Values are mean ± std over the five seeds unless stated. Attack AUC of 0.5 means random guessing.

## 1. Without DP, fraud records leak and normal records show no leak

![Attack AUC per class](figures/fig_per_class_auc.png)

| Model | AUPRC | Fraud AUC | Normal AUC | p (paired t-test, Holm) |
|---|---|---|---|---|
| XGBoost tuned | 0.835 | 0.784 | 0.501 | <0.0001 |
| XGBoost deep | 0.824 | 0.774 | 0.500 | <0.0001 |
| MLP plain | 0.744 | 0.702 | 0.501 | <0.0001 |
| DP recipe without noise (ε = ∞) | 0.736 | 0.657 | 0.500 | 0.0028 |
| MLP regularised | 0.741 | 0.578 | 0.499 | 0.1802 (not significant) |

At every DP level tested (ε from 10 to 0.5), fraud AUC is between 0.48 and 0.52 and no fraud versus
normal difference is significant.

## 2. A few fraud records carry most of the risk

![Vulnerability and outlierness](figures/fig_vulnerability_outlierness.png)

The most vulnerable 1% of records were chosen on seeds 0 to 2 and attacked on seeds 3 and 4. On the
fraud records among them RMIA reaches an AUC of 0.960 without DP and 0.512 at ε = 10. All 20 most
exposed records are fraud ([list](top_exposed.csv)).

## 3. Stronger privacy costs detection quality

![Privacy and utility](figures/fig_privacy_utility.png)

| ε | AUPRC | AUPRC lost vs no DP |
|---|---|---|
| ∞ (no DP) | 0.736 ± 0.065 | |
| 10 | 0.668 ± 0.061 | 0.068 ± 0.030 |
| 5 | 0.650 ± 0.065 | 0.086 ± 0.038 |
| 2 | 0.651 ± 0.053 | 0.085 ± 0.040 |
| 1 | 0.595 ± 0.038 | 0.141 ± 0.057 |
| 0.5 | 0.300 ± 0.168 | 0.436 ± 0.197 |

## 4. Audit: a measured lower bound on ε

![Privacy audit](figures/fig_privacy_audit.png)

Without DP the lower bound is 2.12 ± 0.48. One of 50 uncorrected bounds on DP runs passed its promise
(1.052 at ε = 1). It rested on 10 guesses and was the best of 48 settings. A re-test with 40 new
models and settings fixed in advance gave 207 of 400 correct and a bound of 0. After correction for
the number of settings, no bound exceeds its promise ([re-test](audit_retest.csv)).

## 5. Returning less detail helps a little

![Output modes](figures/fig_output_modes.png)

Fraud AUC on the plain MLP is 0.702 with full probabilities (RMIA), 0.688 with two decimals (RMIA)
and 0.599 with labels only (label-only attack). On tuned XGBoost it is 0.784, 0.724 and 0.552.

## Limits

- The fraud versus normal gap in TPR at 1% FPR is not significant for any model. With about 123 fraud
  non-members per seed, that metric allows only one false positive and is very noisy
  ([figure](figures/fig_per_class_leakage.png)).
- RMIA and label-only scores tie at the top, which can push TPR at a low FPR to 0. Compare by AUC.
- The feature scaler is fitted without noise, so ε covers the model weights but not the scaler.
- The per-class AUC figure and the audit re-test were added after seeing earlier results.
- The five seeds re-split one dataset, so p-values are approximate.
- No detected leakage under these attacks does not prove that a stronger attack would also fail.

## More

- [Full findings](findings.md), [low-FPR ROC](figures/fig_roc_lowfpr.png), [LaTeX tables](tables)
- Files ending in `_quick` are single-seed pipeline checks, not results.
