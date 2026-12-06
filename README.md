# Customer Churn & Causal Uplift Decision Engine
<p>
  <a href="https://churn-uplift-decision-engine-uff9jtckymk63cbpbbexnc.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo" />
  </a>
  <a href="https://github.com/Parth-210707/churn-uplift-decision-engine/actions">
    <img src="https://github.com/Parth-210707/churn-uplift-decision-engine/actions/workflows/ci.yml/badge.svg" alt="CI Pipeline" />
  </a>
</p>

An end-to-end Machine Learning and Causal Inference decision system that answers three business questions:
1. **Who is likely to churn, and why?** (Calibrated LightGBM + per-customer Top-3 SHAP drivers)
2. **Who is actually worth targeting with a retention offer?** (S-Learner, T-Learner, and X-Learner Causal Uplift + Qini evaluation)
3. **How do we maximize net profit under a fixed retention budget?** (Budget-constrained ROI optimizer + interactive Streamlit app + FastAPI service)

## System Architecture

```mermaid
flowchart LR
    A[Telco Churn Data] --> B[Module 1: Calibrated LightGBM + SHAP]
    C[Criteo Uplift 500k A/B Data] --> D[Module 2: S / T / X-Learner Uplift]
    B --> E[Risk Score + Top-3 Drivers]
    D --> F[Module 3: Budget & ROI Optimizer]
    E --> G[FastAPI & Streamlit Dashboard]
    F --> G
```

## Key Results

### Module 1: Calibrated Churn Risk (Telco Customer Churn — 7,043 rows)
| Model | ROC-AUC | PR-AUC | Brier Score (Lower is Better) |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Baseline) | **0.8419** | 0.6334 | **0.1381** |
| LightGBM (Uncalibrated) | 0.8325 | 0.6399 | 0.1415 |
| **LightGBM (Sigmoid Calibrated)** | 0.8369 | **0.6416** | 0.1401 |

* **Top Global SHAP Drivers:** `Contract_Month-to-month` (`0.8309`), `tenure` (`0.6184`), `MonthlyCharges` (`0.3157`).
* **Error Analysis:** 28 high-confidence False Positives (≥70% prob, stayed) and 73 high-confidence False Negatives (≤20% prob, churned), highlighting unobserved external factors such as sudden competitor promotions.

### Module 2: Causal Uplift Modeling (Criteo Uplift — 500k Stratified Sample)
Observational churn data lacks randomized treatment/control assignments, so causal treatment effects are modeled on the Criteo Uplift A/B benchmark (`85.0%` treated, `1.09%` random ATE).

| Uplift Learner | Qini Area | Top-20% Uplift | Lift vs. Random |
| :--- | :---: | :---: | :---: |
| **S-Learner (LightGBM)** | **292.60** | 0.0340 | 3.14x |
| **T-Learner (LightGBM)** | 289.64 | **0.0376** | **3.46x** |
| **X-Learner (LightGBM)** | 260.72 | 0.0356 | 3.28x |

[assets/qini_curve.png]

### Module 3: Budget-Constrained Retention ROI (`$10,000` Budget, `$0.50`/User, `$40`/Visit)
| Targeting Policy | Targeted Users | Campaign Spend | Incremental Visits | Net Profit | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Targeting | 20,000 | $10,000 | 176.8 | -$2,926 | -29.3% |
| **S-Learner Uplift** | 10,760 | **$5,380** | 714.7 | +$23,208 | **+431.4%** |
| **T-Learner Uplift** | 14,073 | $7,036.50 | **765.8** | **+$23,595** | +335.3% |
| **X-Learner Uplift** | 11,489 | $5,744.50 | 643.1 | +$19,981 | +347.8% |

[assets/roi_comparison.png]

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (or run on Google Colab)
python src/churn/train.py
python src/uplift/train.py
python src/decision/optimizer.py

# 3. Launch API or interactive dashboard
uvicorn api.app:app --reload
streamlit run dashboard/streamlit_app.py

# 4. Run tests
pytest -v
```