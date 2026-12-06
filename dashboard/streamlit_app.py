import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.decision.optimizer import simulate_policy

st.set_page_config(page_title="Churn & Uplift Decision Engine", layout="wide")
st.title("Customer Churn & Causal Uplift Decision Engine")
st.caption("Module 1: Calibrated Churn Risk & Authentic SHAP (Telco) | Modules 2–3: Causal Uplift & Campaign ROI Simulation (Criteo A/B)")

tab1, tab2 = st.tabs(["1. Customer Churn Risk & SHAP", "2. Campaign Budget & ROI Simulator"])

with tab1:
    preds_path = ROOT / "models" / "churn_test_preds.parquet"
    shap_path = ROOT / "models" / "churn_test_shap.parquet"

    if not preds_path.exists() or not shap_path.exists():
        st.info("Run `python src/churn/train.py` to generate `churn_test_preds.parquet` and `churn_test_shap.parquet`.")
    else:
        churn_df = pd.read_parquet(preds_path)
        shap_df = pd.read_parquet(shap_path)

        idx = st.slider("Select Test Customer Index", 0, len(churn_df) - 1, int(churn_df["pred_prob"].idxmax()))
        churn_prob = float(churn_df.loc[idx, "pred_prob"])

        sv_row = shap_df.iloc[idx]
        top_features = sv_row.abs().sort_values(ascending=False).head(3).index.tolist()
        reasons_df = pd.DataFrame([
            {
                "feature": f,
                "shap_impact": round(float(sv_row[f]), 4),
                "direction": "increases churn risk" if sv_row[f] > 0 else "reduces churn risk",
            }
            for f in top_features
        ])

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Calibrated Churn Risk", f"{churn_prob:.1%}")
            key_cols = [c for c in ["Contract", "tenure", "MonthlyCharges", "TotalCharges", "InternetService", "OnlineSecurity", "TechSupport", "PaymentMethod"] if c in churn_df.columns]
            st.write("**Key Customer Profile:**")
            st.dataframe(churn_df.loc[[idx], key_cols].T.rename(columns={idx: "Value"}))

        with col2:
            st.subheader("Top 3 SHAP Churn Drivers (Trained LightGBM)")
            fig, ax = plt.subplots(figsize=(6.5, 3))
            colors = ["#dc2626" if v > 0 else "#16a34a" for v in reasons_df["shap_impact"]]
            ax.barh(reasons_df["feature"], reasons_df["shap_impact"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP Impact (log-odds; Red = Increases Risk, Green = Reduces Risk)")
            ax.invert_yaxis()
            st.pyplot(fig)

with tab2:
    uplift_path = ROOT / "models" / "uplift_test_preds.parquet"
    if not uplift_path.exists():
        st.info("Run `python src/uplift/train.py` to generate `uplift_test_preds.parquet`.")
    else:
        uplift_df = pd.read_parquet(uplift_path)
        st.caption("Campaign-targeting ROI simulation on 100k holdout users from the Criteo Uplift A/B benchmark (separate dataset from Telco Churn).")
        c1, c2, c3 = st.columns(3)
        budget = c1.slider("Campaign Budget (USD)", 1000, 25000, 10000, step=1000)
        offer_cost = c2.slider("Offer / Impression Cost per User (USD)", 0.10, 2.00, 0.50, step=0.10)
        value_per_visit = c3.slider("Assumed Value per Incremental Visit (USD)", 10, 100, 40, step=5)

        policies = [
            ("Random Targeting", None, False),
            ("Response-Propensity", "propensity_prob", False),
            ("S-Learner Uplift", "s_uplift", True),
            ("T-Learner Uplift", "t_uplift", True),
            ("X-Learner Uplift", "x_uplift", True),
        ]
        summary = pd.DataFrame({
            name: simulate_policy(
                uplift_df, col, budget=budget, offer_cost=offer_cost,
                value_per_visit=value_per_visit, apply_profit_threshold=use_thresh
            )
            for name, col, use_thresh in policies
        }).T

        st.dataframe(summary)

        fig, ax = plt.subplots(figsize=(8, 3.8))
        bars = ax.bar(summary.index, summary["net_profit"], color=["#9ca3af", "#475569", "#2563eb", "#ea580c", "#16a34a"])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Simulated Net Profit (USD)")
        ax.set_title(f"Net Profit Under USD {budget:,} Budget (Assumed USD {value_per_visit}/Visit)")
        for bar, val in zip(bars, summary["net_profit"]):
            label = f"-${abs(val):,.0f}" if val < 0 else f"${val:,.0f}"
            va = "bottom" if val >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, val, label, ha="center", va=va, fontweight="bold", fontsize=9)
        plt.xticks(rotation=10)
        st.pyplot(fig)