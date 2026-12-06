import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.decision.optimizer import simulate_policy

st.set_page_config(page_title="Churn & Uplift Decision Engine", layout="wide")
st.title("Customer Churn & Causal Uplift Decision Engine")
st.caption("Calibrated Churn Risk (SHAP) + Causal Uplift Targeting (S/T/X-Learner) + Budget ROI Simulator")


@st.cache_resource
def load_shap_explainer(preds_path: str):
    df = pd.read_parquet(preds_path)
    feature_cols = [c for c in df.columns if c not in ("actual_churn", "pred_prob")]
    X = df[feature_cols]
    y = df["actual_churn"]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    X_trans = prep.fit_transform(X)
    clf = LGBMClassifier(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42, verbose=-1)
    clf.fit(X_trans, y)
    explainer = shap.TreeExplainer(clf)
    feature_names = [f.replace("num__", "").replace("cat__", "") for f in prep.get_feature_names_out()]
    return df, feature_cols, prep, explainer, feature_names


def get_top_reasons(row: pd.DataFrame, prep, explainer, feature_names, top_k: int = 3):
    X_trans = prep.transform(row)
    sv = explainer.shap_values(X_trans)
    if isinstance(sv, list):
        sv = np.asarray(sv[1])
    else:
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    sv_row = sv[0]
    top_idx = np.argsort(np.abs(sv_row))[::-1][:top_k]
    return pd.DataFrame([
        {
            "feature": feature_names[i],
            "shap_impact": round(float(sv_row[i]), 4),
            "direction": "increases churn risk" if sv_row[i] > 0 else "reduces churn risk",
        }
        for i in top_idx
    ])


tab1, tab2 = st.tabs(["1. Customer Churn Risk & SHAP", "2. Retention Budget & ROI Simulator"])

with tab1:
    preds_path = ROOT / "models" / "churn_test_preds.parquet"
    if not preds_path.exists():
        st.info("Upload `models/churn_test_preds.parquet` to inspect live customer predictions.")
    else:
        churn_df, feature_cols, prep, explainer, feature_names = load_shap_explainer(str(preds_path))
        idx = st.slider("Select Test Customer Index", 0, len(churn_df) - 1, int(churn_df["pred_prob"].idxmax()))
        row = churn_df.loc[[idx], feature_cols]
        churn_prob = float(churn_df.loc[idx, "pred_prob"])
        reasons_df = get_top_reasons(row, prep, explainer, feature_names, top_k=3)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Calibrated Churn Risk", f"{churn_prob:.1%}")
            st.write("**Customer Snapshot:**")
            st.dataframe(row.T.rename(columns={idx: "Value"}).head(8))

        with col2:
            st.subheader("Top 3 SHAP Churn Drivers")
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ["#dc2626" if v > 0 else "#16a34a" for v in reasons_df["shap_impact"]]
            ax.barh(reasons_df["feature"], reasons_df["shap_impact"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP Impact (Red = Increases Risk, Green = Reduces Risk)")
            ax.invert_yaxis()
            st.pyplot(fig)

with tab2:
    uplift_path = ROOT / "models" / "uplift_test_preds.parquet"
    if not uplift_path.exists():
        st.info("Upload `models/uplift_test_preds.parquet` to run the live ROI simulator.")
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

        st.dataframe(summary)

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(summary.index, summary["net_profit"], color=["#9ca3af", "#2563eb", "#ea580c", "#16a34a"])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Net Profit ($)")
        ax.set_title(f"Simulated Net Profit Under ${budget:,} Budget")
        st.pyplot(fig)