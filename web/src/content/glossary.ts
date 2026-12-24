export const GLOSSARY = {
  member: 'A record that was used to train the model.',
  RMIA: 'Robust Membership Inference Attack: it checks if the model is more confident on a record than similar models that never saw it, and ranks that against other records.',
  LiRA: 'Likelihood Ratio Attack: it checks how unusual the model’s confidence is compared with models that never saw the record.',
  AUC: 'The chance that the attack ranks a random member above a random non-member, where 0.5 is guessing and 1 is perfect.',
  'TPR at FPR':
    'The share of members the attack catches while it wrongly accuses only a fixed small share of non-members.',
  AUPRC:
    'A score from 0 to 1 for how well the model finds rare fraud without raising too many false alarms.',
  epsilon:
    'The privacy budget: a limit on how much one record can change the trained model, where smaller means more private.',
  delta: 'A tiny probability that the epsilon limit does not hold.',
  'DP-SGD':
    'A training method that limits the effect of each record and adds random noise, which gives a privacy guarantee.',
  'label-only': 'The attacker sees only the final decision, fraud or normal, and no probability.',
} as const

export type TermKey = keyof typeof GLOSSARY
