"""Feature engineering. Every feature uses only information available before
the transfer is approved: the transaction itself, the sender's balance before
it, and the history of strictly earlier steps."""

from __future__ import annotations

import numpy as np
import pandas as pd

STEP_RANGE = 1_000  # larger than the last PaySim step (743)

FEATURES = [
    "is_transfer",
    "amount",
    "log_amount",
    "hour",
    "day",
    "old_balance_orig",
    "amount_to_balance",
    "drains_balance",
    "exceeds_balance",
    "zero_balance",
    "orig_first_seen",
    "dest_prior_inflows",
    "dest_unique_senders_24h",
    "dest_hours_since_last",
    "dest_is_new",
]

# Features recomputed when Smart Limit tries a smaller amount.
AMOUNT_FEATURES = ["amount", "log_amount", "amount_to_balance", "drains_balance", "exceeds_balance"]

# +1 = the fraud score may only go up when the feature goes up (LightGBM
# monotone_constraints). amount and amount / balance are constrained, so on the
# Smart Limit search range (0 < a <= balance, where exceeds_balance stays 0)
# the fraud probability never decreases as the amount grows.
MONOTONE = {name: (1 if name in ("amount", "log_amount", "amount_to_balance", "drains_balance") else 0)
            for name in FEATURES}


def _prior_counts(keys_entity: np.ndarray, steps: np.ndarray, window: int | None):
    """For every row: how many rows of the same entity happened in strictly
    earlier steps (optionally only within the last `window` steps), and the
    step of the most recent earlier one (-1 if none)."""
    key = keys_entity.astype(np.int64) * STEP_RANGE + steps.astype(np.int64)
    sorted_keys = np.sort(key)
    before = np.searchsorted(sorted_keys, key, side="left")
    group_start = np.searchsorted(sorted_keys, keys_entity.astype(np.int64) * STEP_RANGE, side="left")
    prior_all = before - group_start
    prior_window = None
    if window is not None:
        lower = np.maximum(key - window, keys_entity.astype(np.int64) * STEP_RANGE)
        prior_window = before - np.searchsorted(sorted_keys, lower, side="left")
    last_idx = before - 1
    has_prev = last_idx >= group_start
    last_step = np.where(has_prev, sorted_keys[np.clip(last_idx, 0, None)] % STEP_RANGE, -1)
    return prior_all, prior_window, last_step


def add_history_features(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Add sender and receiver history features computed on ALL transactions
    (every type), counting only strictly earlier steps."""
    out = df.copy() if copy else df
    steps = out["step"].to_numpy()

    orig_codes, _ = pd.factorize(out["name_orig"])
    prior, _, _ = _prior_counts(orig_codes, steps, None)
    out["orig_first_seen"] = (prior == 0).astype(np.int8)

    dest_codes, _ = pd.factorize(out["name_dest"])
    prior, prior_24h, last_step = _prior_counts(dest_codes, steps, 24)
    out["dest_prior_inflows"] = prior
    # In PaySim no sender pays the same receiver twice, so the number of
    # inflows in the window equals the number of unique senders.
    out["dest_unique_senders_24h"] = prior_24h
    out["dest_hours_since_last"] = np.where(last_step >= 0, steps - last_step, np.nan)
    out["dest_is_new"] = (prior == 0).astype(np.int8)
    return out


def add_amount_features(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Features that depend on the requested amount (recomputed by Smart Limit)."""
    out = df.copy() if copy else df
    amount = out["amount"].to_numpy(dtype=float)
    balance = out["old_balance_orig"].to_numpy(dtype=float)
    out["log_amount"] = np.log1p(amount)
    ratio = np.divide(amount, balance, out=np.full_like(amount, np.nan), where=balance > 0)
    # Share of the balance being sent, capped at 1 (a client cannot send more
    # than they have; PaySim has honest rows where the amount exceeds the
    # recorded balance, which exceeds_balance marks separately).
    out["amount_to_balance"] = np.minimum(ratio, 1.0)
    out["drains_balance"] = ((balance > 0) & (amount >= balance)).astype(np.int8)
    out["exceeds_balance"] = ((balance > 0) & (amount > balance + 0.005)).astype(np.int8)
    return out


def add_basic_features(df: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    out = df.copy() if copy else df
    out["is_transfer"] = (out["type"] == "TRANSFER").astype(np.int8)
    out["hour"] = (out["step"] % 24).astype(np.int8)
    out["day"] = (out["step"] // 24).astype(np.int8)
    out["zero_balance"] = (out["old_balance_orig"] <= 0).astype(np.int8)
    return add_amount_features(out, copy=False)


def build_features(df_all: pd.DataFrame, copy: bool = True) -> pd.DataFrame:
    """Full feature table for all transactions (history needs every type).
    With copy=False the input frame is extended in place (saves memory)."""
    out = add_history_features(df_all, copy=copy)
    return add_basic_features(out, copy=False)


def with_amount(X: pd.DataFrame, amounts: np.ndarray, keep_request: bool = False) -> pd.DataFrame:
    """Copy of feature rows with a different amount.

    keep_request=False: the whole request changes (amount and every
    balance-share feature are recomputed) - "what if the client had asked for a".
    keep_request=True: only the amount actually sent changes; what the client
    asked for (the share of the balance, draining it) stays as evidence -
    "how much of THIS request is safe to send". Smart Limit uses this one.
    """
    Z = X.copy()
    a = np.asarray(amounts, dtype=float)
    if keep_request:
        Z["amount"] = a
        Z["log_amount"] = np.log1p(a)
        return Z
    Z["amount"] = a
    return add_amount_features(Z)[X.columns]
