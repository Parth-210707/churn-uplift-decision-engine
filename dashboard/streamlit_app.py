import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Allow importing from src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.churn.explain import explain_customer
from src.decision.optimizer import simulate_policy

st.set_page_config(page_title="Churn & Uplift Decision Engine", layout="wide")
st.title("Customer Churn & Causal Uplift Decision Engine")
st.caption("Calibrated Churn Risk (SHAP) + Causal Uplift Targeting (S/T/X-Learner) + Budget ROI Simulator")

tab1, tab2 = st.tabs(["1. Customer Churn Risk & SHAP", "2. Retention Budget & ROI Simulator"])

# --- TAB 1: CHURN + SHAP ---
with tab1:
    preds_path = ROOT / "models" / "churn_test_preds.parquet"
    artifacts_path = ROOT / "models" / "churn_artifacts.joblib"

    if not preds_path.exists() or not artifacts_path.exists():
        st.info("Run `python src/churn/train.py` (or copy saved models into `models/`) to inspect live customer predictions.")
    else:
        churn_df = pd.read_parquet(preds_path)
        feature_cols = [c for c in churn_df.columns if c not in ("actual_churn", "pred_prob")]

        idx = st.slider("Select Test Customer Index", 0, len(churn_df) - 1, int(churn_df["pred_prob"].idxmax()))
        row = churn_df.loc[[idx], feature_cols]
        result = explain_customer(row, artifacts_path=str(artifacts_path), top_k=3)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Calibrated Churn Risk", f"{result['churn_probability']:.1%}")
            st.write("**Customer Snapshot:**")
            st.dataframe(row.T.rename(columns={idx: "Value"}).head(8), use_container_width=True)

        with col2:
            st.subheader("Top 3 SHAP Churn Drivers")
            reasons_df = pd.DataFrame(result["top_reasons"])
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ["#dc2626" if v > 0 else "#16a34a" for v in reasons_df["shap_impact"]]
            ax.barh(reasons_df["feature"], reasons_df["shap_impact"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP Impact (Red = Increases Risk, Green = Reduces Risk)")
            ax.invert_yaxis()
            st.pyplot(fig)

# --- TAB 2: UPLIFT ROI SIMULATOR ---
with tab2:
    uplift_path = ROOT / "models" / "uplift_test_preds.parquet"
    if not uplift_path.exists():
        st.info("Run `python src/uplift/train.py` (or copy `uplift_test_preds.parquet` into `models/`) to run the live ROI simulator.")
    else:
        uplift_df = pd.read_parquet(uplift_path)
        c1, c2, c3 = st.columns(3)
        budget = c1.slider("Campaign Budget ($)", 1000, 25000, 10000, step=1000)
        offer_cost = c2.slider("Offer Cost per User ($)", 0.10, 2.00, 0.50, step=0.10)
        value_per_visit = c3.slider("Value per Incremental Visit ($)", 10, 100, 40, step=5)

        policies = {
            "Random Targeting": None,
            "S-Learner Uplift": "s_uplift",
            "T-Learner Uplift": "t_uplift",
            "X-Learner Uplift": "x_uplift",
        }
        summary = pd.DataFrame({
            name: simulate_policy(uplift_df, col, budget=budget, offer_cost=offer_cost, value_per_visit=value_per_visit)
            for name, col in policies.items()
        }).T

        st.dataframe(summary, use_container_width=True)

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(summary.index, summary["net_profit"], color=["#9ca3af", "#2563eb", "#ea580c", "#16a34a"])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Net Profit ($)")
        ax.set_title(f"Simulated Net Profit Under ${budget:,} Budget")
        st.pyplot(fig)