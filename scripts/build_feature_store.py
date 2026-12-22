"""Batch job: rebuild the feature store the API reads history features from.

It aggregates all transactions up to the last step in the file: for every
receiver, how many transfers it got, the steps of the ones in the last 24 h and
the last step; for every sender, how many transactions it made. In production
this runs on a schedule (e.g. nightly) on the bank's transaction log.

    python scripts/build_feature_store.py
    python scripts/build_feature_store.py --data data/raw/synthetic_sample.csv
"""

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetransfer import config  # noqa: E402
from safetransfer.data import load_paysim  # noqa: E402


def main(data_path: Path, out: Path) -> None:
    df = load_paysim(data_path)
    last = int(df["step"].max())
    dest = df.groupby("name_dest")["step"].agg(prior_inflows="size", last_step="max")
    recent = (df[df["step"] > last - 24].groupby("name_dest")["step"]
              .agg(lambda s: ",".join(map(str, sorted(s)))).rename("recent_steps"))
    dest = dest.join(recent).fillna({"recent_steps": ""}).reset_index()
    orig = df.groupby("name_orig").size().rename("prior_tx").reset_index()

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    with sqlite3.connect(out) as conn:
        dest.to_sql("dest_stats", conn, index=False)
        orig.to_sql("orig_stats", conn, index=False)
        conn.execute("CREATE UNIQUE INDEX ix_dest ON dest_stats(name_dest)")
        conn.execute("CREATE UNIQUE INDEX ix_orig ON orig_stats(name_orig)")
    print(f"feature store: {len(dest):,} receivers, {len(orig):,} senders, up to step {last} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.RAW_CSV)
    parser.add_argument("--out", type=Path, default=config.ARTIFACTS_DIR / "feature_store.sqlite")
    args = parser.parse_args()
    main(args.data, args.out)
