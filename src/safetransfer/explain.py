"""Explanations with SHAP (TreeSHAP on the LightGBM model).

Global importance = mean |SHAP value| per feature. Per transaction, SHAP values
of related features are summed into readable groups (e.g. amount and
log(amount)), and the three groups that push the score up most are the
top-3 reasons.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore", message=".*LightGBM binary classifier.*")

from .features import FEATURES

GROUPS = {
    "amount": ["amount", "log_amount"],
    "share_of_balance": ["amount_to_balance", "drains_balance", "exceeds_balance", "zero_balance", "old_balance_orig"],
    "receiver": ["dest_prior_inflows", "dest_unique_senders_24h", "dest_hours_since_last", "dest_is_new"],
    "type": ["is_transfer"],
    "time": ["hour", "day"],
    "sender": ["orig_first_seen"],
}


def base_model(model):
    """The LightGBM model inside a calibrated wrapper."""
    if hasattr(model, "calibrated_classifiers_"):
        inner = model.calibrated_classifiers_[0].estimator
        return getattr(inner, "estimator", inner)
    return model


def make_explainer(model):
    return shap.TreeExplainer(base_model(model))


def shap_values(explainer, X: pd.DataFrame) -> np.ndarray:
    values = explainer.shap_values(X[FEATURES])
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


def describe(group: str, row: pd.Series) -> str:
    if group == "amount":
        return f"large amount: {row['amount']:,.0f}"
    if group == "share_of_balance":
        if row["zero_balance"] == 1:
            return "sender balance before the transfer is zero"
        if row["drains_balance"] == 1 and row["exceeds_balance"] == 0:
            return "transfer empties the sender's balance exactly"
        if row["exceeds_balance"] == 1:
            return "amount is larger than the recorded balance"
        return f"sends {row['amount_to_balance'] * 100:.0f}% of the balance"
    if group == "receiver":
        if row["dest_is_new"] == 1:
            return "receiver has never received money before"
        return (f"receiver got money from {int(row['dest_unique_senders_24h'])} senders in the last 24 h "
                f"({int(row['dest_prior_inflows'])} in total)")
    if group == "type":
        return "transaction type is TRANSFER" if row["is_transfer"] == 1 else "transaction type is CASH_OUT"
    if group == "time":
        return f"made at {int(row['hour']):02d}:00"
    if group == "sender":
        return "first transaction we see from this sender" if row["orig_first_seen"] == 1 else "known sender"
    return group


def top_reasons(explainer, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
    """For each row: the k feature groups with the largest positive SHAP sum."""
    values = shap_values(explainer, X)
    col = {f: i for i, f in enumerate(FEATURES)}
    grouped = {g: values[:, [col[c] for c in cols]].sum(axis=1) for g, cols in GROUPS.items()}
    out = []
    for i in range(len(X)):
        row = X.iloc[i]
        ranked = sorted(GROUPS, key=lambda g: grouped[g][i], reverse=True)
        out.append([
            {"factor": g, "impact": round(float(grouped[g][i]), 3), "text": describe(g, row)}
            for g in ranked[:k] if grouped[g][i] > 1e-3
        ])
    return out


def global_importance(explainer, X: pd.DataFrame, sample: int = 50_000, random_state: int = 42):
    """Mean |SHAP| per feature on a sample; also returns the sample and values for plots."""
    Xs = X.sample(min(len(X), sample), random_state=random_state)[FEATURES]
    values = shap_values(explainer, Xs)
    imp = (pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(values).mean(axis=0)})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    return imp, Xs, values
