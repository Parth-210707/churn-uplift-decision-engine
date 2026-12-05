from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import train_test_split


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def compute_qini_curve(y_true: np.ndarray, treatment: np.ndarray, uplift_scores: np.ndarray):
    """Compute cumulative incremental gain (Qini curve) and normalized Qini coefficient."""
    order = np.argsort(-uplift_scores)
    y_sorted = y_true[order]
    t_sorted = treatment[order]

    cum_t = np.cumsum(t_sorted)
    cum_c = np.cumsum(1 - t_sorted)
    cum_y_t = np.cumsum(y_sorted * t_sorted)
    cum_y_c = np.cumsum(y_sorted * (1 - t_sorted))

    # Avoid division by zero at the very start
    ratio = np.where(cum_c > 0, cum_t / np.maximum(cum_c, 1), 0.0)
    qini_y = cum_y_t - cum_y_c * ratio

    x = np.arange(1, len(y_true) + 1) / len(y_true)
    random_y = x * qini_y[-1]

    # Normalized Qini coefficient (area above random targeting)
    qini_area = np.trapezoid(qini_y - random_y, x)
    return x, qini_y, random_y, float(qini_area)


def top_k_uplift(y_true: np.ndarray, treatment: np.ndarray, uplift_scores: np.ndarray, frac: float = 0.20) -> float:
    """True observed uplift (treated rate - control rate) in the top-k% predicted segment."""
    k = int(len(y_true) * frac)
    top_idx = np.argsort(-uplift_scores)[:k]
    y_top, t_top = y_true[top_idx], treatment[top_idx]
    return float(y_top[t_top == 1].mean() - y_top[t_top == 0].mean())


def train_uplift_models():
    cfg = load_config()
    seed = cfg["project"]["random_seed"]

    df = pd.read_parquet(cfg["data"]["criteo_processed_path"])
    feature_cols = [f"f{i}" for i in range(12)]
    X = df[feature_cols].values
    t = df["treatment"].values
    y = df["visit"].values  # 4.7% visit rate gives clean, reliable uplift curves

    strat = df["treatment"].astype(str) + "_" + df["visit"].astype(str)
    X_train, X_test, t_train, t_test, y_train, y_test = train_test_split(
        X, y, t, test_size=cfg["data"]["test_size"], random_state=seed, stratify=strat
    )
    # Note: train_test_split returned (X_train, X_test, y_train, y_test, t_train, t_test)
    # Fix order cleanly:
    X_train, X_test, t_train, t_test, y_train, y_test = train_test_split(
        X, t, y, test_size=cfg["data"]["test_size"], random_state=seed, stratify=strat
    )

    base_clf_params = dict(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=seed, n_jobs=-1, verbose=-1)
    base_reg_params = dict(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=seed, n_jobs=-1, verbose=-1)

    mlflow.set_experiment("module2_causal_uplift")
    curves = {}
    metrics_rows = {}

    # 1. S-Learner (single model with treatment as a feature)
    s_model = LGBMClassifier(**base_clf_params)
    s_model.fit(np.column_stack([X_train, t_train]), y_train)
    s_uplift = (
        s_model.predict_proba(np.column_stack([X_test, np.ones(len(X_test))]))[:, 1]
        - s_model.predict_proba(np.column_stack([X_test, np.zeros(len(X_test))]))[:, 1]
    )

    # 2. T-Learner (separate models for treated and control)
    mu1 = LGBMClassifier(**base_clf_params).fit(X_train[t_train == 1], y_train[t_train == 1])
    mu0 = LGBMClassifier(**base_clf_params).fit(X_train[t_train == 0], y_train[t_train == 0])
    t_uplift = mu1.predict_proba(X_test)[:, 1] - mu0.predict_proba(X_test)[:, 1]

    # 3. X-Learner (best for imbalanced 85%/15% treatment splits like Criteo)
    d1 = y_train[t_train == 1] - mu0.predict_proba(X_train[t_train == 1])[:, 1]
    d0 = mu1.predict_proba(X_train[t_train == 0])[:, 1] - y_train[t_train == 0]
    tau1 = LGBMRegressor(**base_reg_params).fit(X_train[t_train == 1], d1)
    tau0 = LGBMRegressor(**base_reg_params).fit(X_train[t_train == 0], d0)
    propensity = float(t_train.mean())
    x_uplift = propensity * tau0.predict(X_test) + (1.0 - propensity) * tau1.predict(X_test)

    overall_ate = float(y_test[t_test == 1].mean() - y_test[t_test == 0].mean())

    for name, preds in [("S-Learner", s_uplift), ("T-Learner", t_uplift), ("X-Learner", x_uplift)]:
        x_axis, qini_y, rand_y, qini_area = compute_qini_curve(y_test, t_test, preds)
        top20 = top_k_uplift(y_test, t_test, preds, frac=0.20)
        curves[name] = (x_axis, qini_y, rand_y)
        metrics_rows[name] = {
            "qini_area": round(qini_area, 2),
            "top20_uplift": round(top20, 4),
            "lift_vs_random": round(top20 / max(overall_ate, 1e-6), 2),
        }
        with mlflow.start_run(run_name=f"uplift_{name.lower()}"):
            mlflow.log_metrics(metrics_rows[name])

    summary = pd.DataFrame(metrics_rows).T
    print(f"\nOverall Average Treatment Effect (Random Targeting): {overall_ate:.4f}")
    print("\n=== Module 2: Causal Uplift Model Comparison ===")
    print(summary.to_string())

    # Plot & save Qini curve
    Path("models").mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    for name, (x_axis, qini_y, _) in curves.items():
        plt.plot(x_axis * 100, qini_y, label=f"{name} (Qini: {metrics_rows[name]['qini_area']:.1f})", linewidth=2)
    plt.plot(x_axis * 100, rand_y, "--", color="gray", label="Random Targeting")
    plt.xlabel("Percentage of Users Targeted (%)")
    plt.ylabel("Cumulative Incremental Visits")
    plt.title("Qini Curve: Causal Uplift Learners vs. Random Targeting")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/qini_curve.png", dpi=150)
    plt.close()

    # Save best uplift artifacts & test predictions for Module 3 ROI Optimizer
    joblib.dump({"tau0": tau0, "tau1": tau1, "propensity": propensity, "feature_cols": feature_cols}, "models/uplift_artifacts.joblib")
    pd.DataFrame({
        "treatment": t_test,
        "visit": y_test,
        "s_uplift": s_uplift,
        "t_uplift": t_uplift,
        "x_uplift": x_uplift,
    }).to_parquet("models/uplift_test_preds.parquet", index=False)
    print("\nSaved models/qini_curve.png, models/uplift_artifacts.joblib, and models/uplift_test_preds.parquet")


if __name__ == "__main__":
    train_uplift_models()