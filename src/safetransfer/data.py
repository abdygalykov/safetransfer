"""Loading PaySim and splitting it by time."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

COLUMNS = {
    "step": "step",
    "type": "type",
    "amount": "amount",
    "nameOrig": "name_orig",
    "oldbalanceOrg": "old_balance_orig",
    "newbalanceOrig": "new_balance_orig",
    "nameDest": "name_dest",
    "oldbalanceDest": "old_balance_dest",
    "newbalanceDest": "new_balance_dest",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
}

DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "object",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "object",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

# Columns that are only known after the transfer is executed. They leak the
# label in PaySim (fraudulent transfers are cancelled), so they are never used
# as model inputs.
LEAKY_COLUMNS = ["new_balance_orig", "old_balance_dest", "new_balance_dest"]


def load_paysim(path: str | Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Read the PaySim CSV (plain or zipped) and return it with snake_case columns.

    The row order of the file is kept as `tx_id`, which is used to order
    transactions that share the same hourly step.
    """
    path = Path(path) if path else config.RAW_CSV
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            csv_name = next(n for n in zf.namelist() if n.endswith(".csv"))
            with zf.open(csv_name) as fh:
                df = pd.read_csv(fh, dtype=DTYPES, nrows=nrows)
    else:
        df = pd.read_csv(path, dtype=DTYPES, nrows=nrows)
    df = df.rename(columns=COLUMNS)
    df.insert(0, "tx_id", np.arange(len(df), dtype=np.int64))
    return df


def scored_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the transaction types the model scores (TRANSFER, CASH_OUT)."""
    return df[df["type"].isin(config.SCORED_TYPES)].copy()


def time_split(df: pd.DataFrame, train_share: float = config.TRAIN_SHARE,
               valid_share: float = config.VALID_SHARE) -> pd.Series:
    """Label every row train / valid / test by time.

    Cut points are whole steps, chosen so that roughly `train_share` of the rows
    fall into train and `valid_share` into validation. No row of a later step is
    ever in an earlier split.
    """
    order = df.sort_values(["step", "tx_id"])
    cum_share = np.arange(1, len(order) + 1) / len(order)
    steps = order["step"].to_numpy()
    train_end = steps[np.searchsorted(cum_share, train_share)]
    valid_end = steps[np.searchsorted(cum_share, train_share + valid_share)]
    split = np.where(df["step"] <= train_end, "train",
                     np.where(df["step"] <= valid_end, "valid", "test"))
    return pd.Series(split, index=df.index, name="split")
