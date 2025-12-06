import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# ---------- CONFIG ----------
API_URL = "http://localhost:8000"
LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "predictions.csv"

st.set_page_config(
    page_title="FraudGuard AI – Admin",
    layout="wide",
)

# ---------- HEADER ----------
with st.container():
    col_logo, col_title, col_btn = st.columns([1, 6, 1])
    with col_title:
        st.markdown(
            "<h1 style='margin-bottom:0'>💳 FraudGuard AI</h1>"
            "<p style='color:#9ca3af'>Real‑time credit card fraud detection dashboard</p>",
            unsafe_allow_html=True,
        )
    with col_btn:
        st.button("Export Report")

st.markdown("---")

# ---------- LOAD LOG DATA ----------
expected_cols = [
    "ts_utc",
    "transaction_id",
    "card_id",
    "amount",
    "time",
    "probability",
    "decision",
]

if LOG_PATH.exists():
    df = pd.read_csv(LOG_PATH)
    # Ensure all expected columns exist
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None
    df = df[expected_cols]
else:
    df = pd.DataFrame(columns=expected_cols)


# ---------- KPI CARDS ----------
total_tx = len(df)
block_tx = int((df["decision"] == "BLOCK").sum()) if not df.empty else 0
review_tx = int((df["decision"] == "REVIEW").sum()) if not df.empty else 0
allow_rate = float((df["decision"] == "ALLOW").mean()) if total_tx > 0 else 0.0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Transactions", f"{total_tx:,}")
with col2:
    st.metric("Blocked", f"{block_tx:,}")
with col3:
    st.metric("In Review", f"{review_tx:,}")
with col4:
    st.metric("Allow Rate", f"{allow_rate * 100:.1f}%")

st.markdown("")

# ---------- MAIN LAYOUT ----------
left, right = st.columns([1.25, 2.25])

# ===== LEFT: SEND TEST TRANSACTION =====
with left:
    st.markdown("### Send Test Transaction")

    with st.form("score_form"):
        transaction_id = st.text_input("Transaction ID", "txn_demo_1")
        card_id = st.text_input("Card ID", "card_demo_1")
        amount = st.number_input("Amount", min_value=0.0, value=1400.0, step=10.0)
        time_value = st.number_input(
            "Time (seconds since start)",
            min_value=0.0,
            value=100000.0,
            step=1000.0,
        )
        merchant_id = st.text_input("Merchant ID", "merchant_abc")

        submitted = st.form_submit_button("Score Transaction")

    if submitted:
        payload = {
            "transaction_id": transaction_id,
            "card_id": card_id,
            "amount": amount,
            "time": time_value,
            "merchant_id": merchant_id,
        }
        try:
            resp = requests.post(f"{API_URL}/v1/predict", json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                st.success(
                    f"Decision: {data['decision']} | "
                    f"Fraud probability: {data['fraud_probability']:.4f}"
                )
                st.json(data)
            else:
                st.error(f"API error {resp.status_code}: {resp.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")

# ===== RIGHT: SCORE DISTRIBUTION + RECENT TABLE =====
with right:
    st.markdown("### System Activity")

    if not df.empty:
        fig = px.histogram(
            df,
            x="probability",
            color="decision",
            nbins=30,
            range_x=[0, 1],
            title="Fraud Score Distribution",
            color_discrete_map={
                "ALLOW": "#22c55e",
                "CHALLENGE": "#eab308",
                "REVIEW": "#f97316",
                "BLOCK": "#ef4444",
            },
        )
        fig.update_layout(
            margin=dict(l=0, r=0, t=40, b=0),
            plot_bgcolor="#020617",
            paper_bgcolor="#020617",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No transactions logged yet. Score some transactions to see charts.")

    st.markdown("### Recent scored transactions")
    if not df.empty:
        st.dataframe(df.tail(15), use_container_width=True, height=260)
    else:
        st.caption("Waiting for first predictions...")

st.markdown("---")

# ---------- HIGH‑RISK REVIEW QUEUE ----------
st.markdown("### High‑risk review queue (BLOCK / REVIEW)")
if not df.empty:
    high_risk = df[df["decision"].isin(["BLOCK", "REVIEW"])]
    if not high_risk.empty:
        st.dataframe(high_risk.tail(20), use_container_width=True, height=260)
    else:
        st.caption("No high‑risk transactions yet.")
else:
    st.caption("No data available.")
