import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safetransfer.data import time_split  # noqa: E402
from safetransfer.features import FEATURES, build_features, with_amount  # noqa: E402
from safetransfer.smart_limit import evaluate_policy, safe_amounts  # noqa: E402


def _toy():
    return pd.DataFrame({
        "tx_id": range(6),
        "step": [1, 1, 2, 30, 30, 31],
        "type": ["TRANSFER", "CASH_OUT", "TRANSFER", "TRANSFER", "PAYMENT", "CASH_OUT"],
        "amount": [100.0, 50.0, 500.0, 80.0, 10.0, 70.0],
        "name_orig": ["A", "B", "A", "C", "D", "E"],
        "old_balance_orig": [100.0, 0.0, 900.0, 80.0, 50.0, 200.0],
        "name_dest": ["X", "X", "X", "Y", "M1", "X"],
        "is_fraud": [1, 0, 0, 1, 0, 0],
        "is_flagged_fraud": [0] * 6,
    })


def test_history_uses_only_earlier_steps():
    f = build_features(_toy())
    assert f.loc[0, "dest_prior_inflows"] == 0 and f.loc[1, "dest_prior_inflows"] == 0
    assert f.loc[2, "dest_prior_inflows"] == 2
    assert f.loc[2, "dest_unique_senders_24h"] == 2
    assert f.loc[5, "dest_prior_inflows"] == 3 and f.loc[5, "dest_unique_senders_24h"] == 0
    assert f.loc[2, "orig_first_seen"] == 0 and f.loc[0, "orig_first_seen"] == 1
    assert f.loc[2, "dest_hours_since_last"] == 1


def test_balance_features():
    f = build_features(_toy())
    assert f.loc[0, "drains_balance"] == 1 and f.loc[0, "amount_to_balance"] == 1
    assert f.loc[0, "exceeds_balance"] == 0
    assert np.isnan(f.loc[1, "amount_to_balance"]) and f.loc[1, "zero_balance"] == 1
    big = build_features(_toy().assign(amount=[150.0, 50, 500, 80, 10, 70]))
    assert big.loc[0, "exceeds_balance"] == 1 and big.loc[0, "amount_to_balance"] == 1
    assert list(with_amount(f[FEATURES], np.full(6, 10.0)).columns) == FEATURES


def test_time_split_is_ordered():
    df = pd.DataFrame({"step": np.repeat(np.arange(1, 101), 10), "tx_id": np.arange(1000)})
    s = time_split(df, 0.7, 0.15)
    assert df.loc[s == "train", "step"].max() < df.loc[s == "valid", "step"].min()
    assert df.loc[s == "valid", "step"].max() < df.loc[s == "test", "step"].min()


class ThresholdModel:
    """Fraud probability jumps to 1 once the amount passes 60% of the balance."""

    def predict_proba(self, X):
        p = (X["amount"] > 0.6 * X["old_balance_orig"]).astype(float).to_numpy()
        return np.column_stack([1 - p, p])


def test_binary_search_finds_largest_safe_amount():
    X = build_features(_toy())[FEATURES].iloc[[0, 2]]
    safe = safe_amounts(ThresholdModel(), X, t_low=0.5)
    expected = np.minimum(0.6 * X["old_balance_orig"].to_numpy(), X["amount"].to_numpy())
    assert np.all(safe <= expected) and np.all(safe >= expected - 1)


def test_search_never_exceeds_balance():
    X = build_features(_toy().assign(amount=[5000.0, 50, 500, 80, 10, 70]))[FEATURES].iloc[[0]]

    class AlwaysSafe:
        def predict_proba(self, X):
            return np.column_stack([np.ones(len(X)), np.zeros(len(X))])

    assert safe_amounts(AlwaysSafe(), X, t_low=0.5)[0] == 100


def test_policy_accounting():
    p = np.array([0.01, 0.5, 0.99, 0.99])
    y = np.array([0, 1, 1, 0])
    amount = np.array([100.0, 200.0, 300.0, 400.0])
    three = evaluate_policy(p, y, amount, "three_way", 0.1, 0.9)
    assert three["fraud_loss"] == 0 and three["reviews"] == 1 and three["honest_blocked"] == 1
    smart = evaluate_policy(p, y, amount, "smart_limit", 0.1, 0.9, safe=np.array([0, 0, 30.0, 40.0]))
    assert smart["fraud_loss"] == 30 and smart["honest_blocked"] == 0 and smart["honest_partial"] == 1
