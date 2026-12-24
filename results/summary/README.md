# Results

Can an attacker tell whether a transaction was used to train a fraud detection model, and does
differentially private training (DP-SGD) prevent it? Eight models, four attacks, five seeds each.
Values are mean ± std over the five seeds. Attack AUC of 0.5 means random guessing.

## 1. Without DP, fraud records leak and normal records do not

![Attack AUC per class](figures/fig_per_class_auc.png)

| Model | Fraud AUC | Normal AUC | p (paired t-test, Holm) |
|---|---|---|---|
| MLP plain | 0.702 | 0.501 | <0.0001 |
| DP recipe without noise (ε = ∞) | 0.657 | 0.500 | 0.0028 |
| MLP regularised | 0.578 | 0.499 | 0.1802 (not significant) |

At every DP level tested (ε from 10 to 0.5), fraud AUC is between 0.48 and 0.52 and no fraud versus
normal difference is significant.

## 2. Stronger privacy costs detection quality

![Privacy and utility](figures/fig_privacy_utility.png)

| ε | AUPRC | AUPRC lost vs no DP |
|---|---|---|
| ∞ (no DP) | 0.736 ± 0.065 | |
| 10 | 0.668 ± 0.061 | 0.068 ± 0.030 |
| 5 | 0.650 ± 0.065 | 0.086 ± 0.038 |
| 2 | 0.651 ± 0.053 | 0.085 ± 0.040 |
| 1 | 0.595 ± 0.038 | 0.141 ± 0.057 |
| 0.5 | 0.300 ± 0.168 | 0.436 ± 0.197 |

Of the levels tested, ε = 10 loses the least AUPRC, and these attacks no longer detect leakage there.

## 3. Looking at all records together hides the leak

![Attack comparison](figures/fig_attack_comparison.png)

Over all records every attack is close to random, because fraud is a very small share of the data.

## Limits

- The fraud versus normal gap in TPR at 1% FPR is not significant for any model. With about 123 fraud
  non-members per seed, that metric allows only one false positive and is very noisy
  ([figure](figures/fig_per_class_leakage.png)).
- The per-class AUC figure was added after seeing the results.
- The five seeds re-split one dataset, so p-values are approximate.
- No detected leakage under these attacks does not prove that a stronger attack would also fail.

## More

- [Full findings](findings.md), [low-FPR ROC](figures/fig_roc_lowfpr.png), [LaTeX tables](tables)
- Files ending in `_quick` are single-seed pipeline checks, not results.
