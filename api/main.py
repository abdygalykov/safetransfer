"""SafeTransfer scoring API.

    uvicorn api.main:app --reload
"""

import os
import sys
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetransfer.service import Scorer  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "model.joblib"))
STORE_PATH = Path(os.getenv("FEATURE_STORE_PATH", ROOT / "artifacts" / "feature_store.sqlite"))

if not MODEL_PATH.exists():
    raise RuntimeError(f"{MODEL_PATH} not found. Run `python scripts/run_pipeline.py` first.")

scorer = Scorer(MODEL_PATH, STORE_PATH)

app = FastAPI(
    title="SafeTransfer API",
    description="Fraud scoring for mobile P2P transfers and cash-outs, with Smart Limit partial approval.",
    version="1.0.0",
)


class Transaction(BaseModel):
    type: Literal["TRANSFER", "CASH_OUT"] = Field(..., examples=["TRANSFER"])
    amount: float = Field(..., gt=0, examples=[181000.0], description="Requested amount")
    old_balance_orig: float = Field(..., ge=0, examples=[181000.0], description="Sender balance before the transfer")
    step: int = Field(..., ge=0, examples=[400], description="Hour of the simulation (PaySim step)")
    name_orig: str = Field("", examples=["C1305486145"], description="Sender account id")
    name_dest: str = Field("", examples=["C553264065"], description="Receiver account id")
    dest_prior_inflows: Optional[int] = Field(None, ge=0, description="Override: receiver's earlier inflows")
    dest_unique_senders_24h: Optional[int] = Field(None, ge=0, description="Override: unique senders to the receiver in the last 24 h")
    dest_hours_since_last: Optional[float] = Field(None, ge=0, description="Override: hours since receiver's last inflow")


class Reason(BaseModel):
    factor: str
    impact: float
    text: str


class Score(BaseModel):
    fraud_probability: float
    decision: Literal["approve", "review", "partial_approve", "block"]
    safe_amount: float
    hold_amount: float
    reasons: list[Reason]
    thresholds: dict


@app.get("/health")
def health():
    return {"status": "ok", "model_trained_on": scorer.trained_on,
            "feature_store": scorer.store.db is not None}


@app.post("/score", response_model=Score)
def score(tx: Transaction):
    try:
        return scorer.score(tx.model_dump())
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}")


@app.post("/what-if")
def what_if(tx: Transaction):
    """Fraud probability for 20 smaller amounts of the same transfer."""
    return scorer.risk_curve(tx.model_dump())
