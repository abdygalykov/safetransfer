"""Analyst dashboard for SafeTransfer.

    streamlit run dashboard/app.py
"""

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bank.ledger import ROOT, read_payment, session

API_URL = os.getenv("API_URL", "http://localhost:8000")
BANK_DB = Path(os.getenv("BANK_DB", ROOT / "artifacts/bank.sqlite"))

DECISIONS = {
    "approve": ("Approve", "The transfer goes through."),
    "review": ("Manual review", "An analyst checks the transfer before it is sent."),
    "partial_approve": ("Smart Limit: partial approval", "The safe part is sent now, the rest is held "
                        "until a bank call-back or a 24 h cooling-off."),
    "block": ("Block", "Not even a small part is safe: the transfer is stopped and sent to the anti-fraud team."),
}



def bank_queue():
    """Transfers scored by the model on the bank site that are held or blocked."""
    with session(BANK_DB) as db:
        rows = db.execute("SELECT * FROM payments WHERE source='model' "
                          "AND status IN ('review','partial','block') ORDER BY created DESC")
        payments = [read_payment(r) for r in rows]
    return pd.DataFrame([{
        "tx_id": p["id"], "step": p["step"], "type": p["kind"], "amount": p["amount"] / 100,
        "old_balance_orig": p["before"] / 100, "name_dest": p["recipient"],
        "decision": "partial_approve" if p["status"] == "partial" else p["status"],
        "fraud_probability": p["probability"], "safe_amount": p["sent"] / 100,
        "reasons": " | ".join(r["text"] for r in p["reasons"]),
    } for p in payments], columns=["tx_id", "step", "type", "amount", "old_balance_orig", "name_dest",
                                   "decision", "fraud_probability", "safe_amount", "reasons"])


st.set_page_config(page_title="SafeTransfer", layout="wide")
st.title("SafeTransfer — fraud check for P2P transfers")
st.caption("Fraud probability, decision, Smart Limit and SHAP reasons from the SafeTransfer API.")

with st.sidebar:
    st.header("Service")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success("API is running")
        st.write(f"Model trained on: `{health.get('model_trained_on')}`")
        st.write(f"Feature store loaded: {health.get('feature_store')}")
    except requests.RequestException:
        st.error(f"API is not reachable at {API_URL}")

queue_tab, check_tab = st.tabs(["Review queue", "Check a transfer"])

with queue_tab:
    st.subheader("Transactions waiting for an analyst (from the bank)")
    if BANK_DB.exists():
        st.button("Refresh")
        queue = bank_queue()
        choice = st.radio("Decision", ["review", "partial_approve", "block"], horizontal=True,
                          format_func=lambda d: DECISIONS[d][0])
        view = queue[queue["decision"] == choice]
        st.write(f"{len(view)} transactions")
        st.dataframe(
            view[["tx_id", "step", "type", "amount", "old_balance_orig", "name_dest",
                  "fraud_probability", "safe_amount", "reasons"]],
            hide_index=True, width="stretch",
            column_config={
                "fraud_probability": st.column_config.ProgressColumn("Fraud probability", min_value=0, max_value=1),
                "amount": st.column_config.NumberColumn("Amount", format="%,.0f"),
                "old_balance_orig": st.column_config.NumberColumn("Balance before", format="%,.0f"),
                "safe_amount": st.column_config.NumberColumn("Safe amount", format="%,.0f"),
                "reasons": st.column_config.TextColumn("Top-3 reasons (SHAP)", width="large"),
            },
        )
    else:
        st.info("No bank database yet. Start the bank and make a transfer.")

with check_tab:
    left, right = st.columns([1, 1.3])
    with left:
        with st.form("tx"):
            tx_type = st.selectbox("Type", ["TRANSFER", "CASH_OUT"])
            amount = st.number_input("Amount", min_value=1.0, value=181_000.0, step=10_000.0)
            balance = st.number_input("Sender balance before", min_value=0.0, value=181_000.0, step=10_000.0)
            step = st.number_input("Step (hour of the 30-day simulation)", min_value=0, max_value=743, value=411)
            name_dest = st.text_input("Receiver id", "C-new-receiver")
            with st.expander("Receiver history (optional override)"):
                use_override = st.checkbox("Use these values instead of the feature store")
                inflows = st.number_input("Earlier inflows", min_value=0, value=12)
                senders_24h = st.number_input("Unique senders in last 24 h", min_value=0, value=5)
            submitted = st.form_submit_button("Score", type="primary")

    if submitted:
        tx = {"type": tx_type, "amount": amount, "old_balance_orig": balance, "step": int(step),
              "name_orig": "dashboard-user", "name_dest": name_dest}
        if use_override:
            tx.update({"dest_prior_inflows": int(inflows), "dest_unique_senders_24h": int(senders_24h)})
        try:
            result = requests.post(f"{API_URL}/score", json=tx, timeout=10).json()
            curve = requests.post(f"{API_URL}/what-if", json=tx, timeout=10).json()
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

        with right:
            title, meaning = DECISIONS[result["decision"]]
            st.subheader(title)
            st.write(meaning)
            c1, c2, c3 = st.columns(3)
            c1.metric("Fraud probability", f"{result['fraud_probability']:.1%}")
            c2.metric("Send now", f"{result['safe_amount']:,.0f}")
            c3.metric("Hold", f"{result['hold_amount']:,.0f}")
            if result["reasons"]:
                st.markdown("**Top reasons (SHAP)**")
                for r in result["reasons"]:
                    st.write(f"- {r['text']} (+{r['impact']:.2f} log-odds)")
            st.markdown("**Smart Limit what-if: risk if the bank released only part of this request**")
            st.line_chart(pd.DataFrame(curve).set_index("amount")["fraud_probability"])
            t = result["thresholds"]
            st.caption(f"Approve below t_low = {t['t_low']:.4f}; Smart Limit / block from t_high = {t['t_high']:.2f}.")
            with st.expander("Raw API response"):
                st.json(result)
