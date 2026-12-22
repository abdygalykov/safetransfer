"""Scheduled batch job: rebuild the feature store on a fixed interval.

    python scripts/scheduler.py                 # every 24 hours (nightly)
    python scripts/scheduler.py --hours 1       # every hour
    python scripts/scheduler.py --once          # run once and exit
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import schedule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_feature_store import main as build_store  # noqa: E402
from safetransfer import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("feature-job")


def job(data: Path, out: Path) -> None:
    try:
        log.info("rebuilding feature store from %s", data)
        build_store(data, out)
        log.info("feature store ready: %s", out)
    except Exception:
        log.exception("feature store rebuild failed, will retry on the next run")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--data", type=Path, default=config.RAW_CSV)
    parser.add_argument("--out", type=Path, default=config.ARTIFACTS_DIR / "feature_store.sqlite")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    job(args.data, args.out)
    if args.once:
        return
    schedule.every(args.hours).hours.do(job, data=args.data, out=args.out)
    log.info("scheduler started: every %.1f h", args.hours)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
