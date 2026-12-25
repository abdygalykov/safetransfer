# SafeTransfer — Real-Time Fraud Detection for Mobile P2P Transfers

Machine Learning System Design final project · KBTU · Abenov Altair, Dinmuhamed Abdygalykov

SafeTransfer scores every money transfer or cash-out **before it is executed** and returns a calibrated
fraud probability, a decision (approve / manual review / **Smart Limit** partial approval / block) and the
top-3 reasons behind it (SHAP). It is trained on PaySim (6.36 M simulated mobile-money transactions) and
served as a FastAPI service with a Streamlit analyst dashboard, MLflow tracking and a scheduled batch job.

## Results (test period: steps 378–743, 408,077 transfers, 4,010 fraud)

| Model | PR-AUC | Recall @ 1 % FPR | Stress test recall @ 1 % FPR* |
|---|---|---|---|
| Rule `isFlaggedFraud` (> 200,000) | 0.013 | 0.3 % | – |
| Isolation Forest (unsupervised) | 0.288 | 40.4 % | – |
| Logistic Regression | 0.989 | 98.9 % | 12.3 % |
| LightGBM, monotone, no augmentation | 0.991 | 99.7 % | 16.1 % |
| **LightGBM, monotone + augmentation + calibration (final)** | **0.982** | **99.6 %** | **82.8 %** |

\* Stress test: every test fraud is turned into a partial drain (5–99 % of the balance). In PaySim 97.8 % of
fraud moves *exactly* 100 % of the balance and 0 % of honest transfers do; models trained on raw data learn
that artifact and miss fraud that takes less. Partial-drain augmentation of the training fraud fixes it.

Decision policies on the test period (same model, thresholds tuned by money cost on validation):

| Policy | Fraud money lost | Manual reviews | Honest clients blocked |
|---|---|---|---|
| Approve / block | 10.6 M | 0 | 725 |
| Approve / review / block | 0.99 M | 1,492 | 55 |
| **Smart Limit (request fixed)** | **0.99 M** | 1,492 | 55 |
| Smart Limit, naive (ablation) | 312.4 M | 1,492 | 0 |

The naive Smart Limit recomputes the balance features for every smaller amount, so "balance minus one unit"
stops looking like a drain and 786 fraudulent requests get money. Keeping the request fixed and changing only
the amount released makes Smart Limit safe: it never pays a fraudster. On PaySim it grants no partial
approvals, because the honest clients in the top band are flagged for *what* they ask (≈40 % of the balance at
night), not for the size — see the report for the discussion.

All numbers come from `reports/metrics.json`, written by the pipeline. The report and slides refer to the
release tagged **`v1.0`**.

## Architecture

```
PaySim CSV ──► features (pre-approval only, past steps only) ──► time split train / valid / test
                                                                      │
          partial-drain augmentation ──► LightGBM (monotone in amount, amount ÷ balance, scale_pos_weight)
                                                                      │
                     isotonic calibration (valid) ──► thresholds t_low / t_high by money cost (valid)
                                                                      │
          MLflow: runs + registry safetransfer-fraud-scorer@champion ◄┤
                                                                      ▼
 client ──► FastAPI POST /score ──► features + feature store (SQLite, rebuilt by a scheduled job)
                │                   ──► p ──► approve | review | Smart Limit (binary search a*) | block
                │                   ──► SHAP top-3 reasons
                └──► Streamlit dashboard: review queue, reasons, Smart Limit what-if
```

Decision rule on the calibrated probability `p`:

- `p < t_low` → **approve**
- `t_low ≤ p < t_high` → **manual review**
- `p ≥ t_high` → **Smart Limit**: binary search for the largest `a* ≤ min(A, balance)` with `p(a*) < t_low`,
  keeping the request fixed; if `a* ≥ min_share · A` send `a*` now and hold the rest (bank call-back or 24 h
  cooling-off; the limit is per sender per 24 h), otherwise **block**.

## Repository

```
├── src/safetransfer/
│   ├── config.py          paths, split shares, cost assumptions
│   ├── data.py            loading PaySim, leaky columns, time split
│   ├── features.py        pre-approval features, receiver / sender history (past steps only)
│   ├── augment.py         partial-drain augmentation and stress test
│   ├── models.py          rule, Logistic Regression, Isolation Forest, LightGBM, calibration
│   ├── evaluation.py      PR-AUC, recall at fixed FPR, precision at recall
│   ├── smart_limit.py     decision engine, Smart Limit binary search, cost simulation, threshold tuning
│   ├── explain.py         SHAP global importance and top-3 reasons
│   ├── registry.py        MLflow tracking and model registry
│   ├── service.py         online scorer + feature store used by the API
│   └── plots.py           report figures
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_training_and_evaluation.ipynb
│   └── 03_smart_limit_and_explanations.ipynb
├── scripts/
│   ├── run_pipeline.py          end-to-end training and evaluation
│   ├── build_feature_store.py   batch job: receiver / sender history -> SQLite
│   ├── scheduler.py             runs the batch job on a schedule
│   └── make_synthetic_sample.py small PaySim-like file for smoke tests
├── api/main.py            FastAPI: POST /score, POST /what-if, GET /health
├── dashboard/app.py       Streamlit analyst dashboard
├── tests/test_core.py     unit tests (no look-ahead, Smart Limit search, policy accounting)
├── reports/               metrics.json, review_queue.csv, figures/
├── artifacts/model.joblib trained model bundle (model, thresholds)
├── Dockerfile, Dockerfile.dashboard, docker-compose.yml
└── requirements*.txt
```

## How to run

1. **Data.** Download PaySim from Kaggle (`kaggle datasets download ealaxi/paysim1` or the Download button at
   https://www.kaggle.com/datasets/ealaxi/paysim1) and put `PS_20174392719_1491204439457_log.csv` into `data/raw/`.

2. **Environment.** Tested with **Python 3.13**; `requirements.txt` pins the exact versions the
   notebooks, tests and reported results were produced with:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
   To run notebooks from the command line exactly as they were checked:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_training_and_evaluation.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/03_smart_limit_and_explanations.ipynb
   ```

3. **Notebooks** — run in order, each from start to finish:
   `01_eda.ipynb` → `02_training_and_evaluation.ipynb` (≈ 5 min, trains and registers the model) →
   `03_smart_limit_and_explanations.ipynb`.
   The same pipeline without notebooks: `python scripts/run_pipeline.py`.

4. **Feature store** (batch job, once or on a schedule):
   ```bash
   python scripts/scheduler.py --once      # or: python scripts/scheduler.py --hours 24
   ```

5. **Serve**:
   ```bash
   uvicorn api.main:app --reload           # http://127.0.0.1:8000/docs
   streamlit run dashboard/app.py          # http://localhost:8501
   mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
   ```

6. **Docker** (after steps 1 and 3 have produced `artifacts/` and `reports/`):
   ```bash
   docker compose up --build               # api :8000, dashboard :8501, feature-job (nightly)
   ```

7. **Tests**: `pytest -q`

Example request:

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" \
  -d '{"type":"TRANSFER","amount":181000,"old_balance_orig":181000,"step":411,"name_orig":"C1","name_dest":"C-new"}'
```

```json
{"fraud_probability": 1.0, "decision": "block", "safe_amount": 0.0, "hold_amount": 0.0,
 "reasons": [{"factor": "share_of_balance", "impact": 13.03, "text": "transfer empties the sender's balance exactly"},
             {"factor": "time", "impact": 3.51, "text": "made at 03:00"},
             {"factor": "receiver", "impact": 3.18, "text": "receiver has never received money before"}]}
```

## Limitations

- PaySim is synthetic; the exact-100 % drain makes separation unrealistically easy, so scores on real bank data
  will be lower. The stress test and the augmentation address this artifact but cannot replace real data.
- Almost every PaySim sender appears once, so features on the sender's own history (usual amount, recent
  activity) cannot be built — and those are exactly the signals that would let Smart Limit grant partial
  approvals to honest clients.
- The `day` feature carries part of the signal because honest volume falls in later days while fraud does not.
- Costs (review 500, honest block 2,000, honest hold 300 currency units) are assumptions; the ranking of
  policies holds when they are scaled ×0.25 and ×4 (`cost_sensitivity` in metrics.json).
