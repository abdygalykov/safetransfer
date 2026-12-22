"""End-to-end pipeline: data -> features -> models -> evaluation -> Smart Limit.

    python scripts/run_pipeline.py                      # real PaySim in data/raw/
    python scripts/run_pipeline.py --data data/raw/synthetic_sample.csv --quick --no-mlflow

Writes artifacts/model.joblib, reports/metrics.json, reports/review_queue.csv,
reports/figures/*.png and (unless --no-mlflow) MLflow runs in mlflow.db with the
final model registered as safetransfer-fraud-scorer@champion.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetransfer import config, plots  # noqa: E402
from safetransfer.augment import partial_drains, stress_test_set  # noqa: E402
from safetransfer.data import load_paysim, time_split  # noqa: E402
from safetransfer.evaluation import summarize  # noqa: E402
from safetransfer.explain import global_importance, make_explainer, top_reasons  # noqa: E402
from safetransfer.features import FEATURES, MONOTONE, build_features, with_amount  # noqa: E402
from safetransfer.models import (LGBM_PARAMS, IsolationForestScorer, calibrate,  # noqa: E402
                                 make_lgbm, make_logreg, rule_baseline)
from safetransfer.smart_limit import (Costs, evaluate_policy, safe_amounts,  # noqa: E402
                                      tune_min_share, tune_thresholds)

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
warnings.filterwarnings("ignore", message=".*LightGBM binary classifier.*")
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer.*")
T0 = time.time()
FINAL = "LightGBM, monotone + calibrated (final)"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def eda_stats(df: pd.DataFrame, scored: pd.DataFrame) -> dict:
    fraud = scored[scored["is_fraud"] == 1]
    honest = scored[scored["is_fraud"] == 0]
    by_type = df.groupby("type", observed=True)["is_fraud"].agg(["size", "sum"])
    orig_counts = df["name_orig"].value_counts()
    dest_counts = df["name_dest"].value_counts()
    exact = lambda d: float((np.abs(d["amount"] - d["old_balance_orig"]) < 0.01).mean())  # noqa: E731
    return {
        "rows": int(len(df)),
        "fraud": int(df["is_fraud"].sum()),
        "fraud_rate": float(df["is_fraud"].mean()),
        "steps": int(df["step"].max()),
        "by_type": {str(t): {"rows": int(r["size"]), "fraud": int(r["sum"])} for t, r in by_type.iterrows()},
        "scored_rows": int(len(scored)),
        "scored_fraud_rate": float(scored["is_fraud"].mean()),
        "fraud_amount_equals_balance": exact(fraud),
        "honest_amount_equals_balance": exact(honest),
        "honest_zero_balance": float((honest["old_balance_orig"] <= 0).mean()),
        "honest_amount_exceeds_balance": float(honest["exceeds_balance"].mean()),
        "fraud_amount_mean": float(fraud["amount"].mean()),
        "honest_amount_mean": float(honest["amount"].mean()),
        "fraud_amount_total": float(fraud["amount"].sum()),
        "senders_seen_once_share": float((orig_counts == 1).mean()),
        "receivers_seen_once_share": float((dest_counts == 1).mean()),
        "flagged_fraud_rule_hits": int(df["is_flagged_fraud"].sum()),
    }


def main(data_path: Path, quick: bool, use_mlflow: bool) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"data_file": data_path.name}

    log(f"loading {data_path}")
    df = load_paysim(data_path)
    log(f"{len(df):,} rows; building features")
    build_features(df, copy=False)
    scored = df[df["type"].isin(config.SCORED_TYPES)].copy()
    metrics["eda"] = eda_stats(df, scored)
    plots.fraud_by_type(df, config.FIGURES_DIR / "01_fraud_by_type.png")
    plots.share_of_balance(scored, config.FIGURES_DIR / "02_share_of_balance.png")
    del df

    scored["split"] = time_split(scored)
    plots.volume_over_time(scored, scored["split"], config.FIGURES_DIR / "03_volume_over_time.png")
    parts = {name: scored[scored["split"] == name] for name in ("train", "valid", "test")}
    metrics["split"] = {
        name: {"rows": int(len(p)), "fraud": int(p["is_fraud"].sum()),
               "fraud_rate": float(p["is_fraud"].mean()),
               "steps": [int(p["step"].min()), int(p["step"].max())]}
        for name, p in parts.items()
    }
    X = {k: v[FEATURES] for k, v in parts.items()}
    y = {k: v["is_fraud"] for k, v in parts.items()}
    log(f"split: {json.dumps(metrics['split'])}")

    aug = partial_drains(parts["train"])
    X_aug = pd.concat([X["train"], aug[FEATURES]], ignore_index=True)
    y_aug = pd.concat([y["train"], aug["is_fraud"]], ignore_index=True)
    metrics["augmentation"] = {"partial_drain_rows": int(len(aug)), "share_range": [0.05, 0.99]}
    log(f"augmentation: {len(aug):,} partial-drain fraud copies added to train")

    spw = float((y_aug == 0).sum() / max((y_aug == 1).sum(), 1))
    overrides = {"n_estimators": 80} if quick else {}
    log("training Logistic Regression")
    logreg = make_logreg().fit(X["train"], y["train"])
    log("training Isolation Forest")
    iforest = IsolationForestScorer().fit(X["train"])
    log(f"training LightGBM, monotone, augmented train (scale_pos_weight={spw:.0f})")
    lgbm = make_lgbm(spw, monotone=True, **overrides).fit(X_aug, y_aug)
    log("ablation: LightGBM without constraints (augmented train)")
    lgbm_free = make_lgbm(spw, monotone=False, **overrides).fit(X_aug, y_aug)
    spw_raw = float((y["train"] == 0).sum() / max((y["train"] == 1).sum(), 1))
    log("ablation: LightGBM, monotone, raw train without augmentation")
    lgbm_raw = make_lgbm(spw_raw, monotone=True, **overrides).fit(X["train"], y["train"])
    log("isotonic calibration on validation")
    model = calibrate(lgbm, X["valid"], y["valid"])

    scores_test = {
        "Rule: isFlaggedFraud": rule_baseline(parts["test"]),
        "Isolation Forest": iforest.predict_proba(X["test"])[:, 1],
        "Logistic Regression": logreg.predict_proba(X["test"])[:, 1],
        "LightGBM, no constraints": lgbm_free.predict_proba(X["test"])[:, 1],
        FINAL: model.predict_proba(X["test"])[:, 1],
    }
    metrics["models_test"] = {name: summarize(y["test"], s) for name, s in scores_test.items()}
    metrics["models_valid"] = {
        "Logistic Regression": summarize(y["valid"], logreg.predict_proba(X["valid"])[:, 1]),
        "LightGBM, monotone": summarize(y["valid"], lgbm.predict_proba(X["valid"])[:, 1]),
    }
    metrics["models_test"]["LightGBM, monotone, no augmentation"] = summarize(
        y["test"], lgbm_raw.predict_proba(X["test"])[:, 1])
    for name, m in metrics["models_test"].items():
        log(f"{name:42s} PR-AUC {m['pr_auc']:.4f}  recall@1%FPR {m['recall_at_fpr_1pct']:.3f}")

    log("stress test: test fraud turned into partial drains")
    stress = stress_test_set(parts["test"])
    stress_scores = {
        "Logistic Regression": logreg.predict_proba(stress[FEATURES])[:, 1],
        "LightGBM, monotone, no augmentation": lgbm_raw.predict_proba(stress[FEATURES])[:, 1],
        FINAL: model.predict_proba(stress[FEATURES])[:, 1],
    }
    metrics["stress_test"] = {k: summarize(stress["is_fraud"], v) for k, v in stress_scores.items()}
    for name, m in metrics["stress_test"].items():
        log(f"stress {name:35s} PR-AUC {m['pr_auc']:.4f}  recall@1%FPR {m['recall_at_fpr_1pct']:.3f}")
    plots.stress_test(metrics["models_test"], metrics["stress_test"], config.FIGURES_DIR / "11_stress_test.png")
    plots.pr_curves(y["test"].to_numpy(), {k: v for k, v in scores_test.items() if not k.startswith("Rule")},
                    config.FIGURES_DIR / "04_pr_curves.png", metrics["models_test"], final=FINAL)
    plots.calibration(y["test"].to_numpy(), lgbm.predict_proba(X["test"])[:, 1], scores_test[FINAL],
                      config.FIGURES_DIR / "05_calibration.png")

    log("tuning t_low / t_high by money cost on validation")
    costs = Costs()
    p_valid = model.predict_proba(X["valid"])[:, 1]
    amount_valid = parts["valid"]["amount"].to_numpy()
    t_binary, t_low, t_high, cost_curve, _ = tune_thresholds(p_valid, y["valid"].to_numpy(), amount_valid, costs)
    log("tuning the Smart Limit minimum share on validation")
    high_valid = p_valid >= t_high
    safe_valid = np.zeros(len(p_valid))
    if high_valid.any():
        safe_valid[high_valid] = safe_amounts(model, X["valid"][high_valid], t_low)
    min_share, min_share_table = tune_min_share(p_valid, y["valid"].to_numpy(), amount_valid, safe_valid,
                                                t_low, t_high, costs)
    metrics["thresholds"] = {"binary": t_binary, "t_low": t_low, "t_high": t_high, "min_share": min_share}
    metrics["min_share_grid_valid"] = min_share_table[["min_share", "total_cost", "fraud_loss",
                                                       "honest_blocked", "honest_partial"]].to_dict(orient="records")
    plots.cost_curve(cost_curve, t_binary, config.FIGURES_DIR / "06_cost_curve.png")
    log(f"thresholds: {metrics['thresholds']}")

    log("decision policies on the test period")
    p_test = scores_test[FINAL]
    y_test = y["test"].to_numpy()
    amount_test = parts["test"]["amount"].to_numpy()
    high = p_test >= t_high
    safe = np.zeros(len(p_test))
    if high.any():
        safe[high] = safe_amounts(model, X["test"][high], t_low)
    policies = [
        evaluate_policy(p_test, y_test, amount_test, "binary", t_binary, costs=costs),
        evaluate_policy(p_test, y_test, amount_test, "three_way", t_low, t_high, costs=costs),
        evaluate_policy(p_test, y_test, amount_test, "smart_limit", t_low, t_high, safe=safe,
                        costs=costs, min_share=min_share),
    ]
    metrics["policies_test"] = policies
    safe_naive = np.zeros(len(p_test))
    if high.any():
        safe_naive[high] = safe_amounts(model, X["test"][high], t_low, keep_request=False)
    metrics["smart_limit_naive_test"] = {**evaluate_policy(p_test, y_test, amount_test, "smart_limit", t_low, t_high,
                                                           safe=safe_naive, costs=costs, min_share=min_share),
                                         "policy": "smart_limit_naive"}
    share = np.where(amount_test > 0, safe / np.maximum(amount_test, 1e-9), 0)
    share_naive = np.where(amount_test > 0, safe_naive / np.maximum(amount_test, 1e-9), 0)
    hf = high & (y_test == 1)
    plots.safe_share(share[hf], share_naive[hf], config.FIGURES_DIR / "08_safe_share.png")
    floor = np.ones(len(p_test))
    if high.any():
        floor[high] = model.predict_proba(with_amount(X["test"][high], np.ones(high.sum()), keep_request=True))[:, 1]
    metrics["smart_limit_test_detail"] = {
        "high_band_rows": int(high.sum()),
        "high_band_honest": int((high & (y_test == 0)).sum()),
        "high_band_floor_below_t_low": int((high & (floor < t_low)).sum()),
        "naive_fraud_partial": metrics["smart_limit_naive_test"]["frauds_partial"],
        "naive_fraud_share_median": float(np.median((safe_naive / np.maximum(amount_test, 1))[high & (y_test == 1)]))
        if (high & (y_test == 1)).any() else None,
    }
    log(f"naive Smart Limit (request recomputed) fraud loss {metrics['smart_limit_naive_test']['fraud_loss']:,.0f}")
    for p in policies:
        log(f"{p['policy']:12s} fraud loss {p['fraud_loss']:,.0f}  reviews {p['reviews']}  "
            f"honest blocked {p['honest_blocked']}  honest partial {p['honest_partial']}  cost {p['total_cost']:,.0f}")
    plots.policy_comparison(policies + [metrics["smart_limit_naive_test"]], config.FIGURES_DIR / "07_policy_comparison.png")
    share = np.where(amount_test > 0, safe / np.maximum(amount_test, 1e-9), 0)
    metrics["smart_limit_test"] = {
        "high_band": int(high.sum()),
        "high_band_fraud": int((high & (y_test == 1)).sum()),
        "safe_share_fraud_median": float(np.median(share[high & (y_test == 1)])) if (high & (y_test == 1)).any() else None,
        "safe_share_honest_median": float(np.median(share[high & (y_test == 0)])) if (high & (y_test == 0)).any() else None,
    }

    log("sensitivity of the policy comparison to the cost assumptions")
    sens = []
    for factor in (0.25, 1.0, 4.0):
        c = Costs(review=costs.review * factor, block_honest=costs.block_honest * factor,
                  hold_honest=costs.hold_honest * factor)
        row = {"cost_factor": factor}
        for pol in ("binary", "three_way", "smart_limit"):
            t = t_binary if pol == "binary" else t_low
            row[pol] = evaluate_policy(p_test, y_test, amount_test, pol, t, t_high, safe=safe,
                                       costs=c, min_share=min_share)["total_cost"]
        sens.append(row)
    metrics["cost_sensitivity"] = sens

    log("SHAP explanations")
    explainer = make_explainer(model)
    imp, X_sample, shap_sample = global_importance(explainer, X["test"], sample=20_000 if quick else 50_000)
    metrics["shap_importance"] = imp.to_dict(orient="records")
    plots.shap_importance(imp, config.FIGURES_DIR / "09_shap_importance.png")
    plots.shap_beeswarm(shap_sample, X_sample, config.FIGURES_DIR / "10_shap_beeswarm.png")

    flagged = np.where(p_test >= t_low)[0]
    queue = parts["test"].iloc[flagged][["tx_id", "step", "type", "amount", "old_balance_orig",
                                         "name_orig", "name_dest", "is_fraud"]].copy()
    queue["fraud_probability"] = p_test[flagged]
    queue["decision"] = np.where(p_test[flagged] < t_high, "review",
                                 np.where((safe[flagged] > 0) & (safe[flagged] >= min_share * amount_test[flagged]),
                                          "partial_approve", "block"))
    queue["safe_amount"] = np.where(queue["decision"] == "partial_approve", safe[flagged], 0.0)
    queue = queue.sort_values("fraud_probability", ascending=False)
    sample = pd.concat([queue[queue["decision"] == d].head(70) for d in ("review", "partial_approve", "block")])
    reasons = top_reasons(explainer, parts["test"].loc[sample.index, FEATURES])
    sample["reasons"] = [" | ".join(r["text"] for r in rs) for rs in reasons]
    sample.drop(columns=["is_fraud"]).to_csv(config.REPORTS_DIR / "review_queue.csv", index=False)
    metrics["decision_counts_test"] = queue["decision"].value_counts().to_dict()
    ex_idx = parts["test"].index[high & (y_test == 1)][:3]
    metrics["example_reasons"] = [
        {"amount": float(parts["test"].loc[i, "amount"]), "balance": float(parts["test"].loc[i, "old_balance_orig"]),
         "p": float(p_test[parts["test"].index.get_loc(i)]),
         "safe_amount": float(safe[parts["test"].index.get_loc(i)]), "reasons": rs}
        for i, rs in zip(ex_idx, top_reasons(explainer, parts["test"].loc[ex_idx, FEATURES]))
    ]

    bundle_path = config.ARTIFACTS_DIR / "model.joblib"
    joblib.dump({
        "model": model,
        "features": FEATURES,
        "monotone": MONOTONE,
        "thresholds": metrics["thresholds"],
        "costs": costs.__dict__,
        "trained_on": data_path.name,
    }, bundle_path)

    if use_mlflow:
        log("logging to MLflow and registering the model")
        from safetransfer import registry
        base = {"train_rows": len(X["train"]), "features": len(FEATURES)}
        registry.log_model_run("logistic-regression", {**base, "class_weight": "balanced"},
                               metrics["models_test"]["Logistic Regression"])
        registry.log_model_run("isolation-forest", {**base, "n_estimators": 200},
                               metrics["models_test"]["Isolation Forest"])
        registry.log_model_run("lightgbm-no-constraints", {**base, **LGBM_PARAMS, "scale_pos_weight": spw},
                               metrics["models_test"]["LightGBM, no constraints"])
        final_metrics = {**metrics["models_test"][FINAL],
                         **{f"{p['policy']}_total_cost": p["total_cost"] for p in policies},
                         **{f"{p['policy']}_fraud_loss": p["fraud_loss"] for p in policies}}
        version = registry.register_final(
            bundle_path, {**base, **LGBM_PARAMS, "scale_pos_weight": spw, "monotone": "amount,log_amount,amount_to_balance,drains_balance",
                          **metrics["thresholds"]},
            final_metrics, config.FIGURES_DIR, X["valid"].head(5))
        metrics["registry"] = {"name": "safetransfer-fraud-scorer", "version": version, "alias": "champion"}

    with open(config.REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    log("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.RAW_CSV)
    parser.add_argument("--quick", action="store_true", help="fewer boosting rounds, for smoke tests")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    main(args.data, args.quick, not args.no_mlflow)
