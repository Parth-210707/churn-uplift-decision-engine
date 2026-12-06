# Customer Churn & Causal Uplift Decision Engine

<p>
  <a href="https://churn-uplift-decision-engine-uff9jtckymk63cbpbbexnc.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo" />
  </a>
  <a href="https://github.com/Parth-210707/churn-uplift-decision-engine/actions">
    <img src="https://github.com/Parth-210707/churn-uplift-decision-engine/actions/workflows/ci.yml/badge.svg" alt="CI Pipeline" />
  </a>
</p>

An end-to-end Machine Learning and Causal Inference portfolio project organized into two complementary workflows:
1. **Churn Risk & Explainability (Telco Churn):** Predicts calibrated churn probabilities and precomputes authentic per-customer Top-3 SHAP drivers (log-odds).
2. **Causal Uplift & Campaign ROI Simulation (Criteo A/B Benchmark):** Compares **S-Learner, T-Learner, and X-Learner** against **Response-Propensity (Standard ML)** and **Random Targeting** under a fixed campaign budget. *(Because Telco Churn lacks randomized treatment/control labels, Modules 2–3 are evaluated on the Criteo Uplift A/B benchmark as a campaign-targeting simulation.)*

## System Architecture

```mermaid
flowchart LR
    A[Telco Churn Data] --> B[Module 1: Calibrated LightGBM + SHAP]
    C[Criteo Uplift 500k A/B Data] --> D[Module 2: Response-Propensity vs S/T/X-Learner]
    B --> E[Risk Score + Top-3 Log-Odds Drivers]
    D --> F[Module 3: Budget & ROI Simulator]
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

* **Top Global SHAP Drivers (Mean |log-odds|):** `Contract_Month-to-month` (`0.8309`), `tenure` (`0.6184`), `MonthlyCharges` (`0.3157`).
* **Error Analysis:** 28 high-confidence False Positives (≥70% prob, stayed) and 73 high-confidence False Negatives (≤20% prob, churned).

### Module 2: Causal Uplift vs. Response-Propensity (Criteo 500k Stratified Sample)
Random targeting Average Treatment Effect (ATE): `0.0109`. Uncertainty is reported via 95% bootstrap confidence intervals (100 resamples on the 100k holdout test set).

| Model | Qini Area | Top-20% Uplift | 95% Bootstrap CI | Lift vs. Random |
| :--- | :---: | :---: | :---: | :---: |
| Response-Propensity (Standard ML) | **298.97** | 0.0382 | `[0.0198, 0.0542]` | 3.52x |
| S-Learner (LightGBM) | 292.60 | 0.0340 | `[0.0223, 0.0460]` | 3.14x |
| T-Learner (LightGBM) | 289.64 | 0.0376 | `[0.0248, 0.0523]` | 3.46x |
| X-Learner (LightGBM) | 260.72 | 0.0356 | `[0.0224, 0.0481]` | 3.28x |

*Note: Overlapping 95% CIs show that raw Qini differences between Response-Propensity, S-Learner, and T-Learner are statistically close; the decisive business advantage appears in Module 3 when applying a profit threshold.*

<p><img src="assets/qini_curve.png" alt="Qini Curve" width="750" /></p>

### Module 3: Budget-Constrained Campaign ROI Simulation
Assumptions: `$10,000` budget cap, `$0.50` cost per targeted user, and an **assumed `$40` business value per incremental visit** (adjustable interactively in the Streamlit app).

| Targeting Policy | Targeted Users | Campaign Spend | Incremental Visits | Net Profit | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Targeting | 20,000 | $10,000 | 176.8 | -$2,926 | -29.3% |
| Response-Propensity (Standard ML) | 20,000 | $10,000 | 763.9 | +$20,558 | +205.6% |
| **S-Learner Uplift** | 10,760 | **$5,380** | 714.7 | +$23,208 | **+431.4%** |
| **T-Learner Uplift** | 14,073 | $7,036.50 | **765.8** | **+$23,595** | +335.3% |
| X-Learner Uplift | 11,489 | $5,744.50 | 643.1 | +$19,981 | +347.8% |

Because Response-Propensity ranks by overall visit likelihood rather than incremental treatment effect, it spends the full `$10,000` budget—including on users who would visit anyway. Uplift learners filter out negative-ROI users, beating standard ML on **both net profit (`+$23,595` vs `+$20,558`) and ROI (`+431.4%` vs `+205.6%`)** while cutting spend by 30–46%.

<p><img src="assets/roi_comparison.png" alt="ROI Comparison" width="750" /></p>

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare data & train models (recommended on Google Colab)
python src/churn/train.py
python src/uplift/train.py
python src/decision/optimizer.py

# 3. Launch dashboard or FastAPI service (run train scripts first for API endpoints)
streamlit run dashboard/streamlit_app.py
uvicorn api.app:app --reload

# 4. Run tests
python -m pytest -v
```

## Datasets & Attribution
* **Telco Customer Churn:** IBM sample telecom churn dataset (7,043 records).
* **Criteo Uplift Prediction Dataset:** Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018), *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018 (used under Criteo AI Lab's public research license for non-commercial portfolio evaluation).