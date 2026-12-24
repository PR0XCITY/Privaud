# Privaud

Can someone tell whether a card transaction was used to train a fraud detection model? Privaud
measures that leak separately for fraud and normal records, and what private training (DP-SGD) costs
to close it.

## Main results

| Question | Result |
|---|---|
| Does fraud leak? | RMIA AUC on fraud: 0.784 on tuned XGBoost, 0.702 on a plain neural network. Guessing is 0.5 |
| Do normal records leak? | No leak found: AUC 0.50 on every model |
| Who is worst off? | The most exposed fraud records: AUC 0.960 without privacy, 0.512 at ε = 10 |
| What does privacy cost? | Fraud detection (AUPRC) goes from 0.736 to 0.668 at ε = 10 |
| Does the privacy promise hold? | No bound exceeds it after correcting for multiple tries. One uncorrected bound did, and a 40-model re-test did not reproduce it |
| Is hiding output enough? | No. Two decimals: 0.688. Label only: 0.599. Both on the plain neural network |

Details, figures and limits are in [results/summary](results/summary/README.md).

## How it fits together

```mermaid
flowchart LR
  D[ULB dataset] --> S[Splits per seed]
  S --> T[Target models<br/>MLP, XGBoost, DP-SGD]
  S --> R[Reference models]
  T --> A[Attacks<br/>loss, shadow, LiRA, RMIA, label-only]
  R --> A
  A --> V[Per-record vulnerability]
  A --> O[Output hardening]
  T --> C[Canary audit]
  R --> C
  V --> F[Figures, tables, findings]
  O --> F
  C --> F
  F --> W[Browser demo]
  T -- ONNX --> W
  R -- ONNX --> W
```

## Demo

The demo runs entirely in your browser. It attacks 200 real, anonymised transactions live with five
small ONNX models, explains every number, and includes a game: ten records, you against the attacker.

```
cd web
npm ci
npm run dev
```

## Reproduce

Python 3.11. Put `creditcard.csv` from the
[ULB dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) in `data/raw/`.

```
pip install -r requirements-dev.txt
pip install -e . --no-deps
python scripts/run_grid.py --full
python scripts/run_vulnerability.py --full
python scripts/run_audit.py --full
python scripts/run_audit.py --retest
python scripts/run_output_modes.py --full
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/summarise_findings.py
python scripts/export_demo_assets.py
```

Settings are in `configs/`. Runs resume where they stopped, and `--quick` does a one-seed check.

## Security

See [THREAT_MODEL.md](THREAT_MODEL.md).

## Licence

Code: [MIT](LICENSE). The demo records come from the ULB dataset under its own licence, see
[web/ASSETS.md](web/ASSETS.md).
