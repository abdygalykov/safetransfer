"""Generate a small PaySim-like CSV for smoke tests (NOT for results).

It copies PaySim's schema and its main fraud pattern (an account taken over and
emptied by TRANSFER, then CASH_OUT), so the pipeline can be run end to end
without the real 470 MB file.

    python scripts/make_synthetic_sample.py --rows 300000
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(rows: int, out: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    n_customers = int(rows * 0.9)
    n_mules = 400
    steps = np.sort(rng.choice(np.arange(1, 744), size=rows, p=_step_weights()))
    types = rng.choice(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], size=rows,
                       p=[0.22, 0.35, 0.01, 0.34, 0.08])
    orig = rng.integers(0, n_customers, size=rows)
    balance = np.round(rng.lognormal(10.5, 1.8, size=rows) * (rng.random(rows) > 0.3), 2)
    amount = np.round(np.minimum(rng.lognormal(10.8, 1.2, size=rows), 9_000_000), 2)
    dest_pool = rng.integers(0, n_customers // 3, size=rows)
    dest = np.array([f"C{d}" for d in dest_pool], dtype=object)
    merchant = types == "PAYMENT"
    dest[merchant] = [f"M{d}" for d in rng.integers(0, 50_000, size=merchant.sum())]
    is_fraud = np.zeros(rows, dtype=np.int8)

    n_fraud = max(int(rows * 0.0013 / 2), 20)
    fraud_rows = rng.choice(np.where(types == "TRANSFER")[0], size=n_fraud, replace=False)
    for i in fraud_rows:
        victim_balance = np.round(rng.lognormal(12.5, 1.3), 2)
        balance[i] = victim_balance
        amount[i] = min(victim_balance, 10_000_000)
        mule = rng.integers(0, n_mules)
        dest[i] = f"C9{mule:05d}"
        is_fraud[i] = 1
        j = rng.choice(np.where((types == "CASH_OUT") & (steps == steps[i]))[0]) if ((types == "CASH_OUT") & (steps == steps[i])).any() else None
        if j is not None and not is_fraud[j]:
            balance[j] = amount[i]
            amount[j] = amount[i]
            is_fraud[j] = 1

    new_balance = np.where(types == "CASH_IN", balance + amount, np.maximum(balance - amount, 0))
    new_balance[is_fraud == 1] = 0.0
    df = pd.DataFrame({
        "step": steps,
        "type": types,
        "amount": amount,
        "nameOrig": [f"C{o}" for o in orig],
        "oldbalanceOrg": balance,
        "newbalanceOrig": np.round(new_balance, 2),
        "nameDest": dest,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "isFraud": is_fraud,
        "isFlaggedFraud": ((types == "TRANSFER") & (amount > 200_000) & (is_fraud == 1) & (rng.random(rows) < 0.002)).astype(np.int8),
    })
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows, {df.isFraud.sum()} fraud -> {out}")


def _step_weights() -> np.ndarray:
    s = np.arange(1, 744)
    w = np.where(s < 400, 1.0, 0.08) * (0.6 + 0.4 * np.sin((s % 24) / 24 * np.pi))
    return w / w.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=300_000)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "synthetic_sample.csv")
    args = parser.parse_args()
    main(args.rows, args.out)
