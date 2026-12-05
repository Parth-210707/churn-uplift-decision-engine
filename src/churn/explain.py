import joblib
import numpy as np
import pandas as pd
import shap


def _extract_positive_shap(shap_values: np.ndarray | list) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def explain_customer(customer_df: pd.DataFrame, artifacts_path: str = "models/churn_artifacts.joblib", top_k: int = 3) -> dict:
    artifacts = joblib.load(artifacts_path)
    cal_pipe = artifacts["calibrated_pipeline"]
    lgb_pipe = artifacts["lgb_pipeline"]

    prep = lgb_pipe.named_steps["prep"]
    clf = lgb_pipe.named_steps["clf"]

    churn_prob = float(cal_pipe.predict_proba(customer_df)[0, 1])
    X_trans = prep.transform(customer_df)
    feature_names = prep.get_feature_names_out()

    explainer = shap.TreeExplainer(clf)
    sv = _extract_positive_shap(explainer.shap_values(X_trans))[0]

    top_idx = np.argsort(np.abs(sv))[::-1][:top_k]
    reasons = []
    for idx in top_idx:
        clean_name = feature_names[idx].replace("num__", "").replace("cat__", "")
        impact = float(sv[idx])
        reasons.append({
            "feature": clean_name,
            "shap_impact": round(impact, 4),
            "direction": "increases churn risk" if impact > 0 else "reduces churn risk",
        })

    return {"churn_probability": round(churn_prob, 4), "top_reasons": reasons}


def run_global_and_error_analysis():
    artifacts = joblib.load("models/churn_artifacts.joblib")
    lgb_pipe = artifacts["lgb_pipeline"]
    feature_cols = artifacts["feature_columns"]

    preds_df = pd.read_parquet("models/churn_test_preds.parquet")
    X_test = preds_df[feature_cols]

    prep = lgb_pipe.named_steps["prep"]
    clf = lgb_pipe.named_steps["clf"]
    X_trans = prep.transform(X_test)
    feature_names = [f.replace("num__", "").replace("cat__", "") for f in prep.get_feature_names_out()]

    explainer = shap.TreeExplainer(clf)
    sv = _extract_positive_shap(explainer.shap_values(X_trans))

    # 1. Global top 8 drivers
    global_imp = pd.Series(np.abs(sv).mean(axis=0), index=feature_names).sort_values(ascending=False).head(8)
    print("\n=== Top 8 Global Churn Drivers (Mean |SHAP|) ===")
    print(global_imp.round(4).to_string())

    # 2. Example explanation for highest-risk customer
    highest_idx = preds_df["pred_prob"].idxmax()
    sample_exp = explain_customer(X_test.loc[[highest_idx]])
    print("\n=== Sample High-Risk Customer Explanation ===")
    print(f"Predicted Churn Probability: {sample_exp['churn_probability']:.2%}")
    for r in sample_exp["top_reasons"]:
        print(f"  - {r['feature']}: {r['direction']} (SHAP: {r['shap_impact']:+.4f})")

    # 3. Error Analysis: Most confident mistakes
    fp = preds_df[(preds_df["actual_churn"] == 0) & (preds_df["pred_prob"] >= 0.70)]
    fn = preds_df[(preds_df["actual_churn"] == 1) & (preds_df["pred_prob"] <= 0.20)]
    print(f"\n=== Error Analysis Summary ===")
    print(f"High-confidence False Positives (prob >= 70%, stayed): {len(fp)}")
    print(f"High-confidence False Negatives (prob <= 20%, churned): {len(fn)}")


if __name__ == "__main__":
    run_global_and_error_analysis()