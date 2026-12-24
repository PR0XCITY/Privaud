# Threat model

## What the research studies

- **Attacker goal:** learn whether a given transaction was in the training data of a fraud model.
- **Attacker knowledge:** the full record and its class, the type of model, and similar data to train
  reference models on. They have no access to the training set or the model weights.
- **Attacker access:** queries to the model that return a full probability, a rounded probability or
  only a label.
- **Protection studied:** DP-SGD with δ = 1e-6, and returning less output detail.
- **Outside the guarantee:** the feature scaler and the choice of settings are not private. ε covers
  the training of the model weights only.

## The demo

The demo is a static site with no server code, accounts, cookies or user data.

| Asset | What it is | Risk | Handling |
|---|---|---|---|
| Target models (3) | ONNX files for ε = ∞, 10 and 1 | They leak membership by design | Trained on public, anonymised data only |
| Reference models (12) | Four per ε, trained on other rows, with their feature scaling built in | They let anyone run the attack, and their scaling reveals averages of their training rows | Same public data, no private source |
| `records.json` | 200 records with true membership | Shows who was in training | Public anonymised rows, original amounts not shipped |
| `population.json` | 300 rows for ranking | None beyond the public dataset | Checked against a schema |

**Attack in the browser.** The live attack only works on the shipped models and records. It takes no
input from visitors beyond a record choice, sends no requests to other sites and cannot be aimed at
an outside model. The method is published research.

| Threat | Handling |
|---|---|
| Script injection | Strict Content Security Policy, no raw HTML, lint rule against it |
| Changed or broken assets | Every JSON file is checked with zod, non-finite model output is rejected |
| Data sent elsewhere | `connect-src 'self'`, fonts and runtime are bundled, the measurement script fails on outside requests |
| Bad input | Record and dial values are checked against fixed lists |
| Error details shown to visitors | Plain messages only |

## The code

- Models are loaded from safetensors or XGBoost's own format, never from pickle.
- The dataset is checked against a SHA-256 value and is never committed.
- Secrets are scanned on every commit. CI also runs Semgrep, Trivy and `npm audit`.
