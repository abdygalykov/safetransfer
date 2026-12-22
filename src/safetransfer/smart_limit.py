"""Decision engine: three-way decisions, Smart Limit, and a money-based
simulation of decision policies.

Decisions on the calibrated fraud probability p:
    p < t_low            -> APPROVE
    t_low <= p < t_high  -> MANUAL REVIEW
    p >= t_high          -> SMART LIMIT: find the largest a* <= A with
                            p(a*) < t_low; if a* is at least the minimum share
                            of A, send a* now and hold the rest until a bank
                            call-back or a 24 h cooling-off; otherwise BLOCK.

During the search the request itself stays fixed (type, time, receiver and the
share of the balance the client asked to send) and only the amount the bank
actually releases changes: the attempt to empty the account remains evidence.
The model is monotone in the amount, so p(a) never decreases as a grows and a*
can be found by binary search on 0 < a <= min(A, balance). In production the
safe amount is a limit per account per 24 h (see service.py), so splitting the
transfer does not bypass it.

`keep_request=False` gives the naive variant that recomputes the balance
share for every candidate amount; it is kept as an ablation because it lets
fraud through ("balance minus one unit" no longer looks like a drain).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .features import with_amount


def search_upper_bound(X: pd.DataFrame) -> np.ndarray:
    """A client cannot send more than the balance: search up to min(A, balance)
    (or up to A when the recorded balance is zero)."""
    amount = X["amount"].to_numpy(dtype=float)
    balance = X["old_balance_orig"].to_numpy(dtype=float)
    return np.where(balance > 0, np.minimum(amount, balance), amount)


def safe_amounts(model, X: pd.DataFrame, t_low: float,
                 steps: int = config.SMART_LIMIT_SEARCH_STEPS, keep_request: bool = True) -> np.ndarray:
    """Binary search, for every row, of the largest amount a* <= upper bound with
    fraud probability below t_low. Rows where even 1 unit is too risky get 0."""
    hi = search_upper_bound(X)
    lo = np.zeros_like(hi)
    kr = keep_request
    tiny_ok = model.predict_proba(with_amount(X, np.minimum(hi, 1.0), kr))[:, 1] < t_low
    top_ok = model.predict_proba(with_amount(X, hi, kr))[:, 1] < t_low
    for _ in range(steps):
        mid = (lo + hi) / 2
        ok = model.predict_proba(with_amount(X, mid, kr))[:, 1] < t_low
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    result = np.where(top_ok, search_upper_bound(X), lo)
    return np.where(tiny_ok, np.floor(result), 0.0)


@dataclass
class Costs:
    review: float = config.COST_REVIEW
    block_honest: float = config.COST_BLOCK_HONEST
    hold_honest: float = config.COST_HOLD_HONEST


def decide(p: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    return np.where(p < t_low, "approve", np.where(p < t_high, "review", "smart_limit"))


def evaluate_policy(p: np.ndarray, y: np.ndarray, amount: np.ndarray, policy: str,
                    t_low: float, t_high: float | None = None,
                    safe: np.ndarray | None = None, costs: Costs = Costs(),
                    min_share: float = config.SMART_LIMIT_MIN_SHARE) -> dict:
    """Simulate one decision policy and return money and customer-impact numbers.

    policy = "binary": block if p >= t_low, else approve.
    policy = "three_way": approve / manual review / block.
    policy = "smart_limit": like three_way, but the top band gets a partial
             approval of a* when a* >= min_share * A, otherwise a block.
    Assumptions: a manual review catches fraud and approves honest clients;
    a held remainder is not lost to fraud (the call-back stops it).
    """
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    n = len(p)
    review = np.zeros(n, bool)
    partial = np.zeros(n, bool)

    if policy == "binary":
        block = p >= t_low
        sent = np.where(block, 0.0, amount)
    else:
        approve = p < t_low
        review = (p >= t_low) & (p < t_high)
        high = p >= t_high
        sent = np.where(approve | (review & ~y), amount, 0.0)
        if policy == "three_way":
            block = high
        elif policy == "smart_limit":
            assert safe is not None
            partial = high & (safe > 0) & (safe >= min_share * amount)
            block = high & ~partial
            sent = np.where(partial, safe, sent)
        else:
            raise ValueError(policy)

    fraud_total = float(amount[y].sum())
    fraud_loss = float(sent[y].sum())
    cost = (fraud_loss
            + costs.review * review.sum()
            + costs.block_honest * (block & ~y).sum()
            + costs.hold_honest * (partial & ~y).sum())
    return {
        "policy": policy,
        "fraud_amount_total": fraud_total,
        "fraud_loss": fraud_loss,
        "fraud_loss_share": fraud_loss / max(fraud_total, 1.0),
        "frauds_total": int(y.sum()),
        "frauds_missed": int((y & (sent == amount) & (amount > 0)).sum()),
        "frauds_partial": int((partial & y).sum()),
        "reviews": int(review.sum()),
        "honest_total": int((~y).sum()),
        "honest_blocked": int((block & ~y).sum()),
        "honest_partial": int((partial & ~y).sum()),
        "honest_money_held": float((amount - sent)[~y & (partial | block)].sum()),
        "honest_money_sent_by_smart_limit": float(sent[~y & partial].sum()),
        "total_cost": float(cost),
    }


def tune_thresholds(p: np.ndarray, y: np.ndarray, amount: np.ndarray,
                    costs: Costs = Costs(), grid: np.ndarray | None = None):
    """Pick thresholds that minimise the money cost on validation data.
    Returns (t_binary, t_low, t_high, binary cost curve, three-way cost grid)."""
    if grid is None:
        grid = np.unique(np.concatenate([
            np.geomspace(1e-4, 0.05, 25), np.linspace(0.05, 0.99, 48)]))
    binary = [(t, evaluate_policy(p, y, amount, "binary", t, costs=costs)["total_cost"]) for t in grid]
    t_binary = min(binary, key=lambda r: r[1])[0]
    rows = []
    for i, lo in enumerate(grid):
        for hi in grid[i:]:
            rows.append((lo, hi, evaluate_policy(p, y, amount, "three_way", lo, hi, costs=costs)["total_cost"]))
    table = pd.DataFrame(rows, columns=["t_low", "t_high", "cost"])
    best = table.loc[table["cost"].idxmin()]
    return (float(t_binary), float(best["t_low"]), float(best["t_high"]),
            pd.DataFrame(binary, columns=["threshold", "cost"]), table)


def tune_min_share(p: np.ndarray, y: np.ndarray, amount: np.ndarray, safe: np.ndarray,
                   t_low: float, t_high: float, costs: Costs = Costs(),
                   options=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)):
    """Choose the minimum share a* must reach to be worth a partial approval."""
    rows = [{"min_share": m, **evaluate_policy(p, y, amount, "smart_limit", t_low, t_high,
                                               safe=safe, costs=costs, min_share=m)} for m in options]
    table = pd.DataFrame(rows)
    return float(table.loc[table["total_cost"].idxmin(), "min_share"]), table
