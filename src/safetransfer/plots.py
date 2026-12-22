"""Static figures for the report and slides (PNG, white background)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fraud_by_type(df: pd.DataFrame, path: Path):
    g = df.groupby("type", observed=True).agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum")).sort_values("n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].barh(g.index.astype(str), g["n"] / 1e6, color=SERIES[0], height=0.6)
    axes[0].set_title("Transactions by type (millions)")
    for i, v in enumerate(g["n"] / 1e6):
        axes[0].text(v, i, f" {v:.2f}", va="center", color=TEXT, fontsize=9)
    axes[1].barh(g.index.astype(str), g["fraud"], color=SERIES[1], height=0.6)
    axes[1].set_title("Fraud cases by type")
    for i, v in enumerate(g["fraud"]):
        axes[1].text(v, i, f" {int(v):,}", va="center", color=TEXT, fontsize=9)
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.18)
    fig.suptitle("Fraud happens only in TRANSFER and CASH_OUT", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def share_of_balance(scored: pd.DataFrame, path: Path):
    amount = scored["amount"].to_numpy()
    bal = scored["old_balance_orig"].to_numpy()
    exact = np.abs(amount - bal) < 0.01
    bucket = np.select(
        [bal <= 0, exact, amount > bal, amount / np.maximum(bal, 1e-9) < 0.5],
        ["Zero balance", "Exactly 100%", "More than balance", "Under 50%"], "50–99%")
    order = ["Zero balance", "Under 50%", "50–99%", "Exactly 100%", "More than balance"]
    tab = (pd.crosstab(bucket, scored["is_fraud"].to_numpy(), normalize="columns") * 100).reindex(order).fillna(0)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - 0.2, tab[0], width=0.38, color=SERIES[0], label="Honest")
    ax.bar(x + 0.2, tab[1], width=0.38, color=SERIES[1], label="Fraud")
    for i in range(len(order)):
        ax.text(x[i] - 0.2, tab[0].iloc[i], f"{tab[0].iloc[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        ax.text(x[i] + 0.2, tab[1].iloc[i], f"{tab[1].iloc[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, order)
    ax.set_ylabel("% of transactions in the class")
    ax.set_ylim(0, 112)
    ax.set_title("Amount as a share of the sender's balance: fraud sends exactly 100%")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    _save(fig, path)


def volume_over_time(scored: pd.DataFrame, split: pd.Series, path: Path):
    per_step = scored.groupby("step").agg(n=("is_fraud", "size"), fraud=("is_fraud", "sum"))
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    axes[0].plot(per_step.index, per_step["n"], color=SERIES[0], linewidth=1.2)
    axes[0].set_title("TRANSFER + CASH_OUT per hour")
    axes[1].plot(per_step.index, per_step["fraud"], color=SERIES[1], linewidth=1.2)
    axes[1].set_title("Fraud cases per hour")
    axes[1].set_xlabel("Step (hour of the 30-day simulation)")
    bounds = scored.assign(split=split).groupby("split")["step"].agg(["min", "max"])
    for ax in axes:
        for name in ("valid", "test"):
            if name in bounds.index:
                ax.axvline(bounds.loc[name, "min"] - 0.5, color=MUTED, linestyle="--", linewidth=1)
    ymax = axes[0].get_ylim()[1]
    for name in ("train", "valid", "test"):
        if name in bounds.index:
            mid = (bounds.loc[name, "min"] + bounds.loc[name, "max"]) / 2
            axes[0].text(mid, ymax * 0.92, name, ha="center", color=MUTED, fontsize=9)
    fig.tight_layout()
    _save(fig, path)


def pr_curves(y: np.ndarray, scores: dict, path: Path, metrics: dict, final: str = ""):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for (name, s), color in zip(scores.items(), SERIES):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, label=f"{name} (PR-AUC {metrics[name]['pr_auc']:.3f})",
                linewidth=2.6 if name == final else 1.4)
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision–recall on the test period")
    ax.legend(loc="lower left", fontsize=8.5)
    _save(fig, path)


def cost_curve(cost_table: pd.DataFrame, t_best: float, path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(cost_table["threshold"], cost_table["cost"] / 1e6, color=SERIES[0])
    best = cost_table.loc[cost_table["threshold"].sub(t_best).abs().idxmin()]
    ax.scatter([best["threshold"]], [best["cost"] / 1e6], color=SERIES[1], s=40, zorder=3)
    ax.annotate(f"minimum at p = {t_best:.2f}", (best["threshold"], best["cost"] / 1e6),
                xytext=(12, 12), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xlabel("Block threshold on fraud probability")
    ax.set_ylabel("Total cost, million CU")
    ax.set_title("Threshold chosen by money cost (validation)")
    _save(fig, path)


def calibration(y: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray, path: Path):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    bins = np.quantile(p_cal[p_cal > 0], np.linspace(0, 1, 11)) if (p_cal > 0).sum() > 50 else np.linspace(0, 1, 11)
    for name, p, color in [("raw score", p_raw, SERIES[0]), ("calibrated", p_cal, SERIES[1])]:
        idx = np.digitize(p, np.unique(bins)[1:-1])
        df = pd.DataFrame({"p": p, "y": y, "b": idx}).groupby("b").mean()
        ax.plot(df["p"], df["y"], marker="o", markersize=5, color=color, label=name)
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted fraud probability")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Calibration (test period)")
    ax.legend(loc="upper left")
    _save(fig, path)


def policy_comparison(policies: list[dict], path: Path):
    names = {"binary": "Approve /\nblock", "three_way": "Approve /\nreview / block",
             "smart_limit": "Smart Limit\n(request fixed)", "smart_limit_naive": "Smart Limit\nnaive (ablation)"}
    labels = [names[p["policy"]] for p in policies]
    colors = [SERIES[0], SERIES[0], SERIES[1], "#bdbdbd"][:len(policies)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    data = [
        ([p["fraud_loss"] / 1e6 for p in policies], "Fraud money lost, million CU", "{:,.1f}", True),
        ([p["honest_blocked"] for p in policies], "Honest clients blocked", "{:,.0f}", False),
        ([p["reviews"] for p in policies], "Manual reviews", "{:,.0f}", False),
    ]
    for ax, (vals, title, fmt, log) in zip(axes, data):
        ax.bar(range(len(vals)), [max(v, 1e-3) for v in vals], color=colors, width=0.62)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(range(len(vals)), labels, fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
        for i, v in enumerate(vals):
            ax.text(i, max(v, 1e-3), fmt.format(v), ha="center", va="bottom", color=TEXT, fontsize=8.5)
        ax.margins(y=0.18)
    fig.suptitle("Decision policies on the test period (same model and thresholds; fraud loss on a log scale)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def shap_importance(imp: pd.DataFrame, path: Path):
    imp = imp.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.barh(imp["feature"], imp["mean_abs_shap"], color=SERIES[0], height=0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What the model relies on (SHAP, test period)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def shap_beeswarm(values: np.ndarray, X: pd.DataFrame, path: Path, max_display: int = 12):
    import shap
    plt.figure()
    shap.summary_plot(values, X, max_display=max_display, show=False, plot_size=(7, 4.8))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP values per transaction (test sample)", loc="left", fontweight="bold")
    _save(fig, path)


def safe_share(fixed: np.ndarray, naive: np.ndarray, path: Path):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(0, 1, 21)
    for label, vals, color in [("Naive: request recomputed", naive, "#9e9e9e"),
                               ("Request fixed (used)", fixed, SERIES[1])]:
        if len(vals):
            w = np.ones(len(vals)) / len(vals) * 100
            ax.hist(vals, bins=bins, weights=w, histtype="step", color=color, linewidth=2,
                    label=f"{label}: median {np.median(vals):.0%}")
    ax.set_xlabel("Safe amount a* ÷ requested amount, fraud in the high-risk band")
    ax.set_ylabel("% of fraud cases")
    ax.set_ylim(0, 105)
    ax.set_title("How much of a fraudulent request Smart Limit would release")
    ax.legend(loc="upper center", fontsize=9)
    _save(fig, path)


def stress_test(normal: dict, stress: dict, path: Path):
    names = list(stress)
    short = {"Logistic Regression": "Logistic\nRegression",
             "LightGBM, monotone, no augmentation": "LightGBM\nno augmentation"}
    labels = [short.get(n, "LightGBM + partial-drain\naugmentation (final)") for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    a = [normal[n]["recall_at_fpr_1pct"] * 100 for n in names]
    b = [stress[n]["recall_at_fpr_1pct"] * 100 for n in names]
    ax.bar(x - 0.18, a, width=0.34, color=SERIES[0], label="Test period as is (exact drains)")
    ax.bar(x + 0.18, b, width=0.34, color=SERIES[1], label="Stress test: partial drains 5–99%")
    for i in range(len(names)):
        ax.text(x[i] - 0.18, a[i], f"{a[i]:.0f}%", ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.text(x[i] + 0.18, b[i], f"{b[i]:.0f}%", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Recall at 1% false-positive rate")
    ax.set_ylim(0, 125)
    ax.set_title("Does the model still catch fraud that is not a 100% drain?")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    _save(fig, path)
