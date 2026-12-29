# FraudGuard ML — Credit Card Fraud Detection Workbench

An interactive academic Machine Learning workbench for **Real-Time Credit Card Fraud Detection using Classification, Anomaly Detection, and Risk Scoring**, built with React, TypeScript, Vite, Tailwind CSS, and Recharts. It runs real classical ML algorithms directly in your browser and also includes a complete downloadable **Python & Streamlit** project blueprint for local execution on Windows with VS Code.

> **Disclaimer:** This is an academic engineering prototype intended for education, demos, and portfolio showcases. It is **not** production banking software and does not claim to detect every fraudulent transaction. Always validate decision thresholds against real business costs, regulatory compliance (e.g., PCI-DSS), latency requirements, and concept drift.

---

## Features

- **Overview Dashboard**: Live KPIs (Total Analyzed, High Risk / Fraudulent, Low Risk / Legitimate, Flagged Fraud Percentage), risk score distribution histogram, active model metrics snapshot, and recent scored transactions ledger.
- **Live Transaction Predictor**: Interactive input form for `Time`, `Amount`, and top predictive PCA components (`V1, V2, V3, V4, V7, V10, V11, V12, V14, V17`), quick test scenarios (including an invalid-input test), real-time 0–100 risk score gauge, feature deviation z-score chart, and a transparent 9-step inference pipeline trace.
- **Model Training & Evaluation Lab**:
  - Train and compare **5 algorithms live** in the browser with zero test-set data leakage:
    1. **Logistic Regression** (L2-regularized gradient descent)
    2. **Decision Tree** (CART Gini impurity)
    3. **Random Forest** (bagged trees with feature subsampling)
    4. **Gradient Boosting (XGBoost-style)** (sequential log-loss boosting)
    5. **Isolation Forest** (unsupervised anomaly detection)
  - Stratified train/test split with **training-only `StandardScaler`** and configurable imbalance handling (**SMOTE**, **Balanced Class Weighting**, or **None**).
  - Supports **uploading a real Kaggle `creditcard.csv`** subset directly in the browser to train and evaluate on real data.
  - Fraud-specific metrics: **Accuracy, Precision, Recall, F1-Score, PR-AUC, ROC-AUC, False Positive Rate, Confusion Matrix**, interactive ROC and Precision-Recall curves, and feature importance charts.
- **Transaction History Ledger**: Searchable, risk-tier-filterable (`All`, `Low`, `Medium`, `High`) history persisted locally in `localStorage`, with row inspection and CSV export.
- **Risk Policy & Business-Cost Calibration**: Adjust supervised vs. anomaly detector weights, configure Low/Medium/High score boundaries, and simulate total error cost (`FP × friction cost + FN × chargeback cost`) across thresholds on the held-out test set.
- **Project Blueprint (Python & Streamlit)**: Step-by-step system architecture diagram, Kaggle dataset guide, folder structure, complete executable Python files (`config.py`, `data_preprocessing.py`, `train_models.py`, `risk_scoring.py`, `predict.py`, `dashboard/app.py`, `tests/test_pipeline.py`, `requirements.txt`), one-click **ZIP download**, Windows VS Code setup commands, ethics/limitations, optional extensions, and interview talking points.

---

## Hybrid Risk Scoring Formula

```text
RiskScore = round(100 × (w_supervised × P_fraud + w_anomaly × S_anomaly))
```

Default configuration (configurable inside **Risk Policy**):
- `w_supervised = 0.70`, `w_anomaly = 0.30`
- **Low Risk (`0–34`)**: Legitimate — approve automatically
- **Medium Risk (`35–69`)**: Suspicious — step-up verification / manual review
- **High Risk (`70–100`)**: Fraudulent — flag / block transaction

---

## Why Accuracy Alone Fails for Fraud Detection

In the Kaggle European Credit Card Fraud Detection dataset (`284,807` transactions, `492` frauds = **0.172%**), a naive model that predicts "Legitimate" for every transaction reaches **99.83% accuracy** while catching **0% of frauds**. This workbench selects the best supervised model using **Precision-Recall AUC (PR-AUC)** and reports Recall, Precision, F1-Score, ROC-AUC, False Positive Rate, and the full Confusion Matrix.

---

## Recommended Dataset (for Local Python Runs)

- **Kaggle Credit Card Fraud Detection** (MLG-ULB / European Cardholders, Sept 2013)
- `284,807` total transactions (`284,315` legitimate, `492` fraudulent)
- Features: `Time`, `Amount`, PCA-anonymized `V1`–`V28`
- Target: `Class` (`0` = legitimate, `1` = fraudulent)

By default, the live browser demo uses a deterministic synthetic European-style PCA dataset so you can test every feature immediately. You can upload a CSV containing `Time`, `Amount`, `Class`, and `V1, V2, V3, V4, V7, V10, V11, V12, V14, V17` in the **Model Lab** tab.

---

## Running the Web Workbench Locally

### Prerequisites
- Node.js 18+

### Commands
```bash
npm install
npm run dev
```

Build for production:
```bash
npm run build
npm run lint
```

---

## Running the Included Python & Streamlit Project Locally (Windows + VS Code)

Open the **Project Blueprint** tab inside the app and click **Download Python Project (.zip)**, then place Kaggle's `creditcard.csv` in `data/raw/creditcard.csv` and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train_models
pytest -v
streamlit run dashboard/app.py
```

---

## Project Structure

```text
├── index.html                     # App metadata and font loading
├── metadata.json                  # Project title and description
├── package.json                   # Frontend dependencies and scripts
├── README.md                      # Project documentation
└── src/
    ├── App.tsx                    # App shell, navigation, ML state & localStorage sync
    ├── index.css                  # Tailwind v4 theme and base typography
    ├── main.tsx                   # React entry point
    ├── ml/
    │   ├── types.ts               # Shared dataset, model, metric & scoring types
    │   ├── dataset.ts             # Synthetic generator, CSV parser, scaler, SMOTE
    │   ├── models.ts              # 5 real ML algorithms & evaluation metrics
    │   └── riskScoring.ts         # Validation, hybrid scoring, trace & cost curve
    ├── data/
    │   └── pythonProject.ts       # Complete downloadable Python & Streamlit project files
    └── components/
        ├── OverviewView.tsx       # KPIs, distribution histogram & recent ledger
        ├── PredictorView.tsx      # Real-time predictor, gauge & 9-step pipeline trace
        ├── ModelLabView.tsx       # Live training controls, CSV upload & curves
        ├── HistoryView.tsx        # Searchable/filterable ledger & CSV export
        ├── RiskPolicyView.tsx     # Threshold sliders & business-cost curve
        └── BlueprintView.tsx      # Architecture, Python files, ZIP export & prep guide
```

---

## 5 Strong Technical Interview Talking Points

1. **Why accuracy is misleading** on extreme imbalance (`0.172%` fraud → 99.83% accuracy with 0% recall).
2. **How data leakage is prevented** by fitting `StandardScaler` and `SMOTE` strictly on `X_train` after stratified splitting.
3. **Why combine supervised models with Isolation Forest** to catch both known fraud signatures and novel unseen anomalies.
4. **Why PR-AUC beats ROC-AUC** for imbalanced fraud problems where false positives carry operational review costs.
5. **How business-cost matrices guide threshold selection** between customer decline friction (FP) and chargeback loss (FN).

---

## License

Academic & educational use (Apache-2.0).
