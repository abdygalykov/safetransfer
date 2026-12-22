"""Online scoring: one transaction in, a decision with reasons out.

History features (how many senders paid the receiver, whether the sender is
new) come from a feature store. It is rebuilt by a scheduled batch job
(scripts/build_feature_store.py via scripts/scheduler.py); live requests also
update an in-memory layer on top of it, so a burst of transfers to one receiver
is seen immediately. The Smart Limit safe amount is a limit per sender per
24 h: partial approvals already given in the window are subtracted from it.
"""

from __future__ import annotations

import os
import sqlite3
from collections import defaultdict, deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .explain import make_explainer, top_reasons
from .features import FEATURES, add_basic_features, with_amount
from .smart_limit import safe_amounts


class FeatureStore:
    def __init__(self, sqlite_path: str | Path | None = None):
        self.path = Path(sqlite_path) if sqlite_path else None
        self.db = None
        self.mtime = None
        self._connect()
        self.live_dest: dict[str, deque] = defaultdict(deque)
        self.live_orig: dict[str, int] = defaultdict(int)
        self.partial_sent: dict[str, deque] = defaultdict(deque)  # sender -> (step, amount)

    def _connect(self) -> None:
        """(Re)open the store when the batch job has rebuilt the file."""
        if self.path is None or not self.path.exists():
            return
        mtime = os.stat(self.path).st_mtime
        if self.db is None or mtime != self.mtime:
            if self.db is not None:
                self.db.close()
            self.db = sqlite3.connect(str(self.path), check_same_thread=False)
            self.mtime = mtime

    def _stored_dest(self, name: str):
        self._connect()
        if self.db is None:
            return 0, [], None
        row = self.db.execute(
            "SELECT prior_inflows, recent_steps, last_step FROM dest_stats WHERE name_dest = ?", (name,)
        ).fetchone()
        if row is None:
            return 0, [], None
        recent = [int(s) for s in row[1].split(",")] if row[1] else []
        return int(row[0]), recent, row[2]

    def _stored_orig(self, name: str) -> int:
        if self.db is None:
            return 0
        row = self.db.execute("SELECT prior_tx FROM orig_stats WHERE name_orig = ?", (name,)).fetchone()
        return int(row[0]) if row else 0

    def history(self, name_orig: str, name_dest: str, step: int) -> dict:
        prior, recent, last = self._stored_dest(name_dest)
        live = [s for s in self.live_dest.get(name_dest, ()) if s < step]
        steps = [s for s in recent + live if s < step]
        all_prior = prior + len(live)
        last_step = max(steps) if steps else last
        seen_before = self._stored_orig(name_orig) + self.live_orig.get(name_orig, 0)
        return {
            "orig_first_seen": int(seen_before == 0),
            "dest_prior_inflows": all_prior,
            "dest_unique_senders_24h": sum(1 for s in steps if step - 24 <= s < step),
            "dest_hours_since_last": float(step - last_step) if last_step is not None and last_step < step else np.nan,
            "dest_is_new": int(all_prior == 0),
        }

    def partial_used(self, name_orig: str, step: int) -> float:
        q = self.partial_sent.get(name_orig, deque())
        while q and q[0][0] < step - 24:
            q.popleft()
        return float(sum(a for _, a in q))

    def record(self, name_orig: str, name_dest: str, step: int, partial_amount: float = 0.0) -> None:
        q = self.live_dest[name_dest]
        q.append(step)
        while q and q[0] < step - 24:
            q.popleft()
        self.live_orig[name_orig] += 1
        if partial_amount > 0:
            self.partial_sent[name_orig].append((step, partial_amount))


class Scorer:
    def __init__(self, model_path: str | Path = config.ARTIFACTS_DIR / "model.joblib",
                 store_path: str | Path | None = config.ARTIFACTS_DIR / "feature_store.sqlite"):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.thresholds = bundle["thresholds"]
        self.trained_on = bundle.get("trained_on")
        self.explainer = make_explainer(self.model)
        self.store = FeatureStore(store_path)

    def features(self, tx: dict) -> pd.DataFrame:
        row = {"type": tx["type"], "amount": float(tx["amount"]),
               "old_balance_orig": float(tx["old_balance_orig"]), "step": int(tx["step"])}
        row.update(self.store.history(tx.get("name_orig", ""), tx.get("name_dest", ""), int(tx["step"])))
        for key in ("dest_prior_inflows", "dest_unique_senders_24h", "dest_hours_since_last"):
            if tx.get(key) is not None:
                row[key] = tx[key]
        if tx.get("dest_prior_inflows") is not None:
            row["dest_is_new"] = int(tx["dest_prior_inflows"] == 0)
        return add_basic_features(pd.DataFrame([row]))[FEATURES]

    def score(self, tx: dict, record: bool = True) -> dict:
        X = self.features(tx)
        p = float(self.model.predict_proba(X)[:, 1][0])
        t_low, t_high = self.thresholds["t_low"], self.thresholds["t_high"]
        min_share = self.thresholds.get("min_share", config.SMART_LIMIT_MIN_SHARE)
        amount = float(tx["amount"])
        sender = tx.get("name_orig", "")
        safe, hold = amount, 0.0
        if p < t_low:
            decision = "approve"
        elif p < t_high:
            decision, safe = "review", 0.0
        else:
            limit = float(safe_amounts(self.model, X, t_low)[0])
            limit = max(limit - self.store.partial_used(sender, int(tx["step"])), 0.0)
            if limit > 0 and limit >= min_share * amount:
                decision, safe, hold = "partial_approve", limit, amount - limit
            else:
                decision, safe = "block", 0.0
        reasons = top_reasons(self.explainer, X)[0] if decision != "approve" else []
        if record and tx.get("name_dest"):
            self.store.record(sender, tx["name_dest"], int(tx["step"]),
                              safe if decision == "partial_approve" else 0.0)
        return {
            "fraud_probability": round(p, 4),
            "decision": decision,
            "safe_amount": round(safe, 2),
            "hold_amount": round(hold, 2),
            "reasons": reasons,
            "thresholds": {"t_low": t_low, "t_high": t_high, "min_share": min_share},
        }

    def risk_curve(self, tx: dict, points: int = 20) -> list[dict]:
        """Fraud probability if the bank released only part of this request."""
        X = self.features(tx)
        amount = float(tx["amount"])
        shares = np.linspace(1 / points, 1, points)
        rows = pd.concat([X] * points, ignore_index=True)
        p = self.model.predict_proba(with_amount(rows, amount * shares, keep_request=True))[:, 1]
        return [{"amount": round(float(amount * s), 2), "fraud_probability": round(float(v), 4)}
                for s, v in zip(shares, p)]
