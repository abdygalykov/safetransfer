"""Partial-drain augmentation and stress test.

In PaySim almost every fraudulent transfer moves exactly 100% of the balance,
and no honest transfer does. A model trained on that learns "amount == balance"
as a shortcut: a fraudster who takes 90% would pass, and Smart Limit would find
that "balance minus one unit" looks safe. Real account takeovers do not always
drain to the last unit, so training fraud rows are copied with smaller amounts
(5-99% of the balance), keeping the label. The same transformation applied to
test fraud is the stress test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import add_amount_features

LOW, HIGH = 0.05, 0.99


def partial_drains(df: pd.DataFrame, copies: int = 3, seed: int = 42) -> pd.DataFrame:
    """Copies of the fraud rows (with a positive balance) sending a random
    share of the balance between LOW and HIGH."""
    rng = np.random.default_rng(seed)
    fraud = df[(df["is_fraud"] == 1) & (df["old_balance_orig"] > 0)]
    out = []
    for _ in range(copies):
        c = fraud.copy()
        share = rng.uniform(LOW, HIGH, len(c))
        c["amount"] = np.round(c["old_balance_orig"].to_numpy() * share, 2)
        out.append(add_amount_features(c, copy=False))
    return pd.concat(out, ignore_index=True)


def stress_test_set(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Honest rows unchanged + every fraud row with a positive balance turned
    into one partial drain."""
    honest = df[df["is_fraud"] == 0]
    return pd.concat([honest, partial_drains(df, copies=1, seed=seed)], ignore_index=True)
