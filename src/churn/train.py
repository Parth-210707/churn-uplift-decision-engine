from pathlib import Path
import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def evaluate_probs(y_true: pd.Series, probs: np.ndarray) -> dict:
    return {
        "roc_auc": round(roc_auc_score(y_true, probs), 4),
        "pr_auc": round(average_precision_score(y_true, probs), 4),
        "brier_score": round(brier_score_loss(y_true, probs), 4),
    }


def train_churn_models():
    cfg = load_config()
    seed = cfg["project"]["random_seed"]

    df = pd.read_parquet(cfg["data"]["telco_processed_path"])
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=seed, stratify=y
    )

    mlflow.set_experiment("module1_churn_risk")
    results = {}

    # 1. Baseline: Logistic Regression
    lr_pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
    with mlflow.start_run(run_name="baseline_logistic_regression"):
        lr_pipe.fit(X_train, y_train)
        lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
        results["LogisticRegression"] = evaluate_probs(y_test, lr_probs)
        mlflow.log_metrics(results["LogisticRegression"])

    # 2. Main Model: LightGBM (used for SHAP TreeExplainer too)
    lgb_params = cfg["churn_model"]
    lgb_pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", LGBMClassifier(
            n_estimators=lgb_params["n_estimators"],
            learning_rate=lgb_params["learning_rate"],
            max_depth=lgb_params["max_depth"],
            random_state=seed,
            verbose=-1,
        )),
    ])
    with mlflow.start_run(run_name="lightgbm_uncalibrated"):
        lgb_pipe.fit(X_train, y_train)
        lgb_probs = lgb_pipe.predict_proba(X_test)[:, 1]
        results["LightGBM"] = evaluate_probs(y_test, lgb_probs)
        mlflow.log_params(lgb_params)
        mlflow.log_metrics(results["LightGBM"])

    # 3. Calibrated LightGBM (reliable probabilities for ROI decisions)
    cal_pipe = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("clf", CalibratedClassifierCV(
            estimator=LGBMClassifier(
                n_estimators=lgb_params["n_estimators"],
                learning_rate=lgb_params["learning_rate"],
                max_depth=lgb_params["max_depth"],
                random_state=seed,
                verbose=-1,
            ),
            cv=5,
            method="sigmoid",
        )),
    ])
    with mlflow.start_run(run_name="lightgbm_calibrated"):
        cal_pipe.fit(X_train, y_train)
        cal_probs = cal_pipe.predict_proba(X_test)[:, 1]
        results["LightGBM_Calibrated"] = evaluate_probs(y_test, cal_probs)
        mlflow.log_metrics(results["LightGBM_Calibrated"])

    # Print comparison table
    summary = pd.DataFrame(results).T
    print("\n=== Module 1: Churn Model Comparison ===")
    print(summary.to_string())

    # Save artifacts for SHAP + API
    Path("models").mkdir(exist_ok=True)
    joblib.dump(
        {"calibrated_pipeline": cal_pipe, "lgb_pipeline": lgb_pipe, "feature_columns": X.columns.tolist()},
        "models/churn_artifacts.joblib",
    )
    X_test.assign(actual_churn=y_test.values, pred_prob=cal_probs).to_parquet("models/churn_test_preds.parquet", index=False)
    print("\nSaved models/churn_artifacts.joblib and models/churn_test_preds.parquet")


if __name__ == "__main__":
    train_churn_models()