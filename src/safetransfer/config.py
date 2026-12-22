"""Project-wide settings: paths, data split, model and cost parameters."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "PS_20174392719_1491204439457_log.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42

# Fraud in PaySim only happens in these two transaction types.
SCORED_TYPES = ("TRANSFER", "CASH_OUT")

# Time-based split by share of scored transactions (ordered by step).
TRAIN_SHARE = 0.70
VALID_SHARE = 0.15

# Business cost model, in PaySim currency units (CU).
# Missed fraud costs the full approved amount; the other costs are assumptions
# and are varied in a sensitivity analysis.
COST_REVIEW = 500.0          # analyst time for one manual review
COST_BLOCK_HONEST = 2_000.0  # an honest client whose transfer is blocked
COST_HOLD_HONEST = 300.0     # an honest client who gets a partial approval + hold

# Smart Limit: default minimum share of the request worth a partial approval
# (the pipeline tunes it on validation).
SMART_LIMIT_MIN_SHARE = 0.1
SMART_LIMIT_SEARCH_STEPS = 30  # binary-search iterations (precision about 1e-9 of the amount)
