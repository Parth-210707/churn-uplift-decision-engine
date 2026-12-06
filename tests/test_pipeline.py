import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from src.decision.optimizer import simulate_policy
from src.uplift.train import compute_qini_curve


def test_qini_curve_beats_random_on_clean_signal():
    rng = np.random.default_rng(42)
    n = 2000
    t = rng.binomial(1, 0.5, size=n)
    true_uplift = rng.uniform(-0.05, 0.25, size=n)
    base_prob = 0.10
    probs = np.clip(base_prob + t * true_uplift, 0.0, 1.0)
    y = rng.binomial(1, probs)

    _, _, _, qini_area = compute_qini_curve(y, t, true_uplift)
    assert qini_area > 0


def test_optimizer_respects_budget_and_profit_threshold():
    df = pd.DataFrame({
        "treatment": [1, 0, 1, 0, 1, 0] * 20,
        "visit": [1, 0, 1, 0, 0, 0] * 20,
        "t_uplift": [0.20, 0.20, 0.10, 0.10, 0.001, 0.001] * 20,
    })
    res = simulate_policy(df, score_col="t_uplift", budget=20.0, offer_cost=1.0, value_per_visit=40.0)
    assert res["targeted_users"] <= 20
    assert res["spend"] <= 20.0
    assert res["net_profit"] > 0


def test_fastapi_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"