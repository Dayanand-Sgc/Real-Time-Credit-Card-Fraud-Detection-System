export interface ProjectFileEntry {
  path: string;
  title: string;
  purpose: string;
  language: 'python' | 'text' | 'markdown';
  code: string;
}

export const FOLDER_STRUCTURE_TREE = `credit_card_fraud_detection/
├── data/
│   └── raw/
│       └── creditcard.csv              # Download from Kaggle (ignored by git)
├── notebooks/
│   └── 01_eda_exploration.ipynb        # Exploratory data analysis & plots
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, constants, configurable thresholds
│   ├── data_preprocessing.py           # Cleaning, split, leak-free scaler, SMOTE
│   ├── train_models.py                 # LogReg, Tree, RF, XGBoost, Isolation Forest
│   ├── risk_scoring.py                 # 0-100 risk score & business-cost tiers
│   └── predict.py                      # Real-time 9-step prediction pipeline
├── models/                             # Saved joblib artifacts & metrics JSON
│   ├── best_model.joblib
│   ├── isolation_forest.joblib
│   ├── scaler.joblib
│   └── evaluation_summary.json
├── dashboard/
│   └── app.py                          # Interactive Streamlit dashboard
├── tests/
│   └── test_pipeline.py                # pytest unit, validation & edge-case tests
├── docs/
│   └── project_report_notes.md         # Viva / presentation notes
├── requirements.txt
├── .gitignore
└── README.md                           # Portfolio README, resume bullets, Q&A`;

export const PYTHON_PROJECT_FILES: ProjectFileEntry[] = [
  {
    path: 'requirements.txt',
    title: 'Dependencies',
    purpose: 'Exact Python packages needed for ML training, evaluation, anomaly detection, visualization, Streamlit dashboard, and testing.',
    language: 'text',
    code: `numpy>=1.26.0
pandas>=2.1.0
scikit-learn>=1.4.0
xgboost>=2.0.0
imbalanced-learn>=0.12.0
joblib>=1.3.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.18.0
streamlit>=1.31.0
pytest>=8.0.0
`,
  },
  {
    path: '.gitignore',
    title: 'Git Ignore Rules',
    purpose: 'Prevents committing large raw Kaggle CSV datasets, virtual environments, caches, and local history logs to GitHub.',
    language: 'text',
    code: `.venv/
venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
data/raw/*.csv
models/*.joblib
data/prediction_history.csv
.pytest_cache/
.env
`,
  },
  {
    path: 'src/__init__.py',
    title: 'Source Package Marker',
    purpose: 'Marks src/ as an importable Python package so scripts, dashboard, and tests share consistent modules.',
    language: 'python',
    code: `"""Real-Time Credit Card Fraud Detection academic ML package."""
`,
  },
  {
    path: 'src/config.py',
    title: 'Central Configuration',
    purpose: 'Stores file paths, feature columns, imbalance strategy, and configurable risk-scoring thresholds so training and inference stay identical.',
    language: 'python',
    code: `"""Central configuration shared across training, inference, and dashboard."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"
HISTORY_PATH = BASE_DIR / "data" / "prediction_history.csv"

TARGET_COL = "Class"
FEATURE_COLS = [
    "Time",
    "Amount",
    *[f"V{i}" for i in range(1, 29)],
]

# Reproducibility and split configuration
RANDOM_STATE = 42
TEST_SIZE = 0.25

# Risk scoring weights (must sum to 1.0)
# NOTE: Tune weights and thresholds against real business costs
# (false positive customer friction vs. false negative fraud chargebacks).
SUPERVISED_WEIGHT = 0.70
ANOMALY_WEIGHT = 0.30

# Configurable risk tier boundaries (0-100 scale)
LOW_RISK_MAX = 34
MEDIUM_RISK_MAX = 69

# Saved model artifact paths
SCALER_FILE = MODELS_DIR / "scaler.joblib"
BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
ISO_FOREST_FILE = MODELS_DIR / "isolation_forest.joblib"
ISO_BOUNDS_FILE = MODELS_DIR / "iso_bounds.joblib"
SUMMARY_FILE = MODELS_DIR / "evaluation_summary.json"
`,
  },
  {
    path: 'src/data_preprocessing.py',
    title: 'Leak-Free Data Preprocessing',
    purpose: 'Loads creditcard.csv, checks missing values & duplicates, performs stratified split, fits StandardScaler strictly on X_train, and applies SMOTE only to training data.',
    language: 'python',
    code: `"""Data loading, cleaning, leak-free scaling, and training-only SMOTE."""
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PATH, FEATURE_COLS, RANDOM_STATE, TARGET_COL, TEST_SIZE


def load_and_clean_data(csv_path=DATA_PATH) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load dataset, validate required columns, drop duplicates, and impute nulls."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Download creditcard.csv from Kaggle and place it in data/raw/creditcard.csv."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    initial_rows = len(df)
    missing_values = int(df[FEATURE_COLS + [TARGET_COL]].isna().sum().sum())

    # Remove exact duplicate records before splitting
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(df)

    # Drop rows without valid target label and median-impute numeric features if any null exists
    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    for col in FEATURE_COLS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_found": missing_values,
        "final_rows": len(df),
        "fraud_count": int((df[TARGET_COL] == 1).sum()),
        "legit_count": int((df[TARGET_COL] == 0).sum()),
    }
    return df, stats


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    apply_smote: bool = True,
) -> Dict[str, object]:
    """Perform stratified split, leak-free scaling, and optional training-only SMOTE."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()

    # Stratified split keeps identical fraud % in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # CRITICAL: Fit StandardScaler strictly on X_train to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Keep unresampled scaled training data for Isolation Forest (unsupervised)
    X_train_resampled = X_train_scaled
    y_train_resampled = y_train.to_numpy()

    if apply_smote:
        # sampling_strategy=0.2 keeps SMOTE realistic and fast on 284k rows
        smote = SMOTE(sampling_strategy=0.2, random_state=random_state)
        X_train_resampled, y_train_resampled = smote.fit_resample(
            X_train_scaled, y_train.to_numpy()
        )

    return {
        "scaler": scaler,
        "X_train_raw_scaled": X_train_scaled,
        "y_train_raw": y_train.to_numpy(),
        "X_train_model": X_train_resampled,
        "y_train_model": y_train_resampled,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test.to_numpy(),
        "feature_names": FEATURE_COLS,
    }
`,
  },
  {
    path: 'src/train_models.py',
    title: 'Model Training & Evaluation',
    purpose: 'Trains Logistic Regression, Decision Tree, Random Forest, XGBoost, and Isolation Forest; computes fraud metrics (Precision, Recall, F1, PR-AUC, ROC-AUC, FPR, Confusion Matrix) and saves best artifacts.',
    language: 'python',
    code: `"""Train, evaluate, compare, and persist credit card fraud ML models."""
import json
import time
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_FILE,
    ISO_BOUNDS_FILE,
    ISO_FOREST_FILE,
    MODELS_DIR,
    RANDOM_STATE,
    SCALER_FILE,
    SUMMARY_FILE,
)
from src.data_preprocessing import load_and_clean_data, split_and_scale


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute fraud-specific evaluation metrics for an imbalanced binary problem."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and cleaning dataset...")
    df, stats = load_and_clean_data()
    print(f"   Rows: {stats['final_rows']:,} | Fraud: {stats['fraud_count']:,} | Duplicates removed: {stats['duplicates_removed']:,}")

    print("2. Splitting, scaling (train-only), and applying SMOTE (train-only)...")
    data = split_and_scale(df, apply_smote=True)

    X_train = data["X_train_model"]
    y_train = data["y_train_model"]
    X_test = data["X_test_scaled"]
    y_test = data["y_test"]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Any] = {}
    trained_models: Dict[str, Any] = {}

    for name, model in models.items():
        print(f"3. Training {name}...")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - start, 2)

        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_prob, threshold=0.5)
        metrics["train_seconds"] = elapsed
        results[name] = metrics
        trained_models[name] = model
        print(
            f"   PR-AUC: {metrics['pr_auc']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | Precision: {metrics['precision']:.4f}"
        )

    # Unsupervised Isolation Forest fitted on unresampled training data
    print("4. Training Isolation Forest (anomaly detection)...")
    iso_start = time.perf_counter()
    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.002,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso_forest.fit(data["X_train_raw_scaled"])
    iso_elapsed = round(time.perf_counter() - iso_start, 2)

    # Invert decision_function so HIGHER score = MORE anomalous
    train_raw_anom = -iso_forest.decision_function(data["X_train_raw_scaled"])
    test_raw_anom = -iso_forest.decision_function(X_test)
    iso_lo = float(np.percentile(train_raw_anom, 10))
    iso_hi = float(np.percentile(train_raw_anom, 99.8))
    iso_norm_test = np.clip((test_raw_anom - iso_lo) / max(iso_hi - iso_lo, 1e-6), 0.0, 1.0)

    iso_metrics = evaluate_predictions(y_test, iso_norm_test, threshold=0.6)
    iso_metrics["train_seconds"] = iso_elapsed
    results["Isolation Forest"] = iso_metrics

    # Select best supervised model by PR-AUC (best metric for imbalanced fraud data)
    supervised_names = list(models.keys())
    best_name = max(supervised_names, key=lambda n: results[n]["pr_auc"])
    best_model = trained_models[best_name]

    # Save artifacts for consistent real-time inference
    joblib.dump(data["scaler"], SCALER_FILE)
    joblib.dump(best_model, BEST_MODEL_FILE)
    joblib.dump(iso_forest, ISO_FOREST_FILE)
    joblib.dump({"lo": iso_lo, "hi": iso_hi}, ISO_BOUNDS_FILE)

    summary = {
        "dataset_stats": stats,
        "best_model_name": best_name,
        "selection_metric": "pr_auc",
        "metrics": results,
    }
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"5. Done! Best model saved: {best_name} -> {BEST_MODEL_FILE}")


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'src/risk_scoring.py',
    title: 'Risk Scoring Formula',
    purpose: 'Combines supervised probability and Isolation Forest anomaly score into a 0-100 risk score with configurable Low/Medium/High thresholds.',
    language: 'python',
    code: `"""Combined supervised + anomaly risk scoring engine (0-100 scale)."""
from dataclasses import dataclass

from src.config import (
    ANOMALY_WEIGHT,
    LOW_RISK_MAX,
    MEDIUM_RISK_MAX,
    SUPERVISED_WEIGHT,
)


@dataclass(frozen=True)
class RiskPolicy:
    supervised_weight: float = SUPERVISED_WEIGHT
    anomaly_weight: float = ANOMALY_WEIGHT
    low_max: int = LOW_RISK_MAX
    medium_max: int = MEDIUM_RISK_MAX

    def validate(self) -> None:
        if abs((self.supervised_weight + self.anomaly_weight) - 1.0) > 1e-4:
            raise ValueError("Risk weights must sum to 1.0.")
        if not (0 <= self.low_max < self.medium_max <= 100):
            raise ValueError("Thresholds must satisfy 0 <= low_max < medium_max <= 100.")


def compute_risk_score(
    fraud_probability: float,
    anomaly_score: float,
    policy: RiskPolicy = RiskPolicy(),
) -> dict:
    """Convert model signals into a 0-100 score and Low/Medium/High category."""
    policy.validate()

    p_clamped = max(0.0, min(1.0, float(fraud_probability)))
    a_clamped = max(0.0, min(1.0, float(anomaly_score)))

    combined = (policy.supervised_weight * p_clamped) + (policy.anomaly_weight * a_clamped)
    score = int(round(combined * 100))

    if score <= policy.low_max:
        risk_tier = "Low"
        prediction = "Legitimate"
    elif score <= policy.medium_max:
        risk_tier = "Medium"
        prediction = "Suspicious"
    else:
        risk_tier = "High"
        prediction = "Fraudulent"

    return {
        "risk_score": score,
        "risk_tier": risk_tier,
        "prediction": prediction,
        "supervised_probability": round(p_clamped, 4),
        "anomaly_score": round(a_clamped, 4),
    }
`,
  },
  {
    path: 'src/predict.py',
    title: 'Real-Time Prediction Pipeline',
    purpose: 'Validates transaction input, applies the exact training StandardScaler, scores with both models, logs prediction history to CSV, and handles missing artifacts cleanly.',
    language: 'python',
    code: `"""Real-time single transaction prediction pipeline with strict validation."""
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_FILE,
    FEATURE_COLS,
    HISTORY_PATH,
    ISO_BOUNDS_FILE,
    ISO_FOREST_FILE,
    SCALER_FILE,
)
from src.risk_scoring import RiskPolicy, compute_risk_score


class FraudPredictor:
    """Loads persisted artifacts once and scores incoming transactions consistently."""

    def __init__(self) -> None:
        required = [SCALER_FILE, BEST_MODEL_FILE, ISO_FOREST_FILE, ISO_BOUNDS_FILE]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing trained model artifacts: {missing}. "
                "Run 'python -m src.train_models' first."
            )
        self.scaler = joblib.load(SCALER_FILE)
        self.model = joblib.load(BEST_MODEL_FILE)
        self.iso_forest = joblib.load(ISO_FOREST_FILE)
        self.iso_bounds = joblib.load(ISO_BOUNDS_FILE)

    @staticmethod
    def validate_transaction(payload: Dict[str, Any]) -> Dict[str, float]:
        """Validate schema, finiteness, and basic domain ranges."""
        cleaned: Dict[str, float] = {}
        for col in FEATURE_COLS:
            if col not in payload:
                raise ValueError(f"Missing required feature: {col}")
            try:
                value = float(payload[col])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{col}' must be numeric.") from exc
            if not np.isfinite(value):
                raise ValueError(f"Feature '{col}' must be finite (no NaN/Inf).")
            cleaned[col] = value

        if cleaned["Amount"] < 0:
            raise ValueError("Transaction 'Amount' cannot be negative.")
        if cleaned["Time"] < 0:
            raise ValueError("Transaction 'Time' cannot be negative.")
        return cleaned

    def predict(
        self,
        payload: Dict[str, Any],
        policy: Optional[RiskPolicy] = None,
        save_history: bool = True,
    ) -> Dict[str, Any]:
        """Run full 9-step validation, scaling, prediction, anomaly scoring, and logging."""
        policy = policy or RiskPolicy()
        cleaned = self.validate_transaction(payload)

        frame = pd.DataFrame([cleaned], columns=FEATURE_COLS)
        scaled = self.scaler.transform(frame)

        fraud_prob = float(self.model.predict_proba(scaled)[0, 1])

        raw_anom = float(-self.iso_forest.decision_function(scaled)[0])
        lo = self.iso_bounds["lo"]
        hi = self.iso_bounds["hi"]
        anomaly_norm = float(np.clip((raw_anom - lo) / max(hi - lo, 1e-6), 0.0, 1.0))

        scoring = compute_risk_score(fraud_prob, anomaly_norm, policy=policy)
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "amount": cleaned["Amount"],
            "time": cleaned["Time"],
            **scoring,
        }

        if save_history:
            HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            row_df = pd.DataFrame([result])
            row_df.to_csv(
                HISTORY_PATH,
                mode="a",
                header=not HISTORY_PATH.exists(),
                index=False,
            )
        return result
`,
  },
  {
    path: 'dashboard/app.py',
    title: 'Streamlit Interactive Dashboard',
    purpose: 'Modern financial-security dashboard with KPI counters, risk distribution chart, real-time transaction input form, gauge visualization, history table, and model evaluation metrics.',
    language: 'python',
    code: `"""Interactive Streamlit Dashboard for Credit Card Fraud Detection."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow importing src.* when launched via 'streamlit run dashboard/app.py'
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLS, HISTORY_PATH, SUMMARY_FILE
from src.predict import FraudPredictor
from src.risk_scoring import RiskPolicy

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("Real-Time Credit Card Fraud Detection System")
st.caption(
    "Academic ML prototype combining supervised classification, Isolation Forest "
    "anomaly detection, and configurable 0-100 risk scoring. Not for production banking."
)


@st.cache_resource
def load_predictor() -> FraudPredictor:
    return FraudPredictor()


def load_summary():
    if SUMMARY_FILE.exists():
        return json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
    return None


def load_history() -> pd.DataFrame:
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(
        columns=["timestamp", "amount", "time", "risk_score", "risk_tier", "prediction", "supervised_probability", "anomaly_score"]
    )


summary = load_summary()
history_df = load_history()

# Sidebar risk policy controls
st.sidebar.header("Risk Scoring Policy")
sup_weight = st.sidebar.slider("Supervised Model Weight", 0.0, 1.0, 0.70, 0.05)
anom_weight = round(1.0 - sup_weight, 2)
st.sidebar.write(f"Anomaly Detector Weight: **{anom_weight:.2f}**")
low_max = st.sidebar.slider("Low Risk Max Score", 10, 50, 34)
med_max = st.sidebar.slider("Medium Risk Max Score", low_max + 5, 90, 69)
policy = RiskPolicy(supervised_weight=sup_weight, anomaly_weight=anom_weight, low_max=low_max, medium_max=med_max)

# Top KPI row
total_tx = len(history_df)
fraud_tx = int((history_df["prediction"] == "Fraudulent").sum()) if total_tx else 0
legit_tx = int((history_df["prediction"] == "Legitimate").sum()) if total_tx else 0
fraud_pct = (fraud_tx / total_tx * 100.0) if total_tx else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Analyzed", f"{total_tx:,}")
k2.metric("Fraudulent Count", f"{fraud_tx:,}")
k3.metric("Legitimate Count", f"{legit_tx:,}")
k4.metric("Fraud Rate", f"{fraud_pct:.1f}%")

tab_predict, tab_models, tab_history = st.tabs(["Real-Time Prediction", "Model Evaluation", "Prediction History"])

with tab_predict:
    col_form, col_result = st.columns([1.2, 1])
    with col_form:
        st.subheader("Transaction Input")
        with st.form("tx_form"):
            c1, c2 = st.columns(2)
            time_val = c1.number_input("Time (seconds)", min_value=0.0, value=48200.0, step=100.0)
            amount_val = c2.number_input("Amount ($)", min_value=0.0, value=120.50, step=10.0)

            pca_values = {}
            with st.expander("PCA Features (V1 - V28)", expanded=False):
                cols = st.columns(4)
                for idx in range(1, 29):
                    feat = f"V{idx}"
                    pca_values[feat] = cols[(idx - 1) % 4].number_input(feat, value=0.0, step=0.1, format="%.3f")
            submitted = st.form_submit_button("Analyze Transaction", type="primary")

    with col_result:
        st.subheader("Risk Score Output")
        if submitted:
            payload = {"Time": time_val, "Amount": amount_val, **pca_values}
            try:
                predictor = load_predictor()
                res = predictor.predict(payload, policy=policy, save_history=True)
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=res["risk_score"],
                        title={"text": f"{res['risk_tier']} Risk ({res['prediction']})"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#dc2626" if res["risk_tier"] == "High" else "#d97706" if res["risk_tier"] == "Medium" else "#16a34a"},
                            "steps": [
                                {"range": [0, low_max], "color": "#dcfce7"},
                                {"range": [low_max, med_max], "color": "#fef3c7"},
                                {"range": [med_max, 100], "color": "#fee2e2"},
                            ],
                        },
                    )
                )
                fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
                st.plotly_chart(fig, use_container_width=True)
                st.write(
                    f"**Supervised Probability:** {res['supervised_probability']*100:.1f}%  |  "
                    f"**Anomaly Score:** {res['anomaly_score']*100:.1f}/100"
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.info("Submit a transaction on the left to generate a live risk score.")

with tab_models:
    if not summary:
        st.warning("No evaluation summary found. Run \`python -m src.train_models\` first.")
    else:
        st.subheader(f"Best Model Selected: {summary['best_model_name']} (by PR-AUC)")
        rows = []
        for name, m in summary["metrics"].items():
            rows.append({
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "PR-AUC": m["pr_auc"],
                "ROC-AUC": m["roc_auc"],
                "FPR": m["false_positive_rate"],
            })
        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        selected = st.selectbox("Inspect Confusion Matrix", list(summary["metrics"].keys()))
        cm = summary["metrics"][selected]["confusion_matrix"]
        cm_fig = px.imshow(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            x=["Pred Legit", "Pred Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            text_auto=True,
            color_continuous_scale="Blues",
        )
        cm_fig.update_layout(height=360)
        st.plotly_chart(cm_fig, use_container_width=True)

with tab_history:
    st.subheader("Analyzed Transaction History")
    if history_df.empty:
        st.info("No transactions analyzed yet.")
    else:
        tier_fig = px.histogram(history_df, x="risk_score", color="risk_tier", nbins=20, title="Fraud Risk Score Distribution")
        st.plotly_chart(tier_fig, use_container_width=True)
        st.dataframe(history_df.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
`,
  },
  {
    path: 'tests/test_pipeline.py',
    title: 'Automated Test Suite',
    purpose: 'Unit tests covering risk scoring math, threshold boundaries, input validation, negative/NaN rejection, and edge cases.',
    language: 'python',
    code: `"""Unit and validation tests for the Credit Card Fraud Detection pipeline."""
import pytest

from src.config import FEATURE_COLS
from src.predict import FraudPredictor
from src.risk_scoring import RiskPolicy, compute_risk_score


def make_valid_payload(**overrides):
    data = {col: 0.0 for col in FEATURE_COLS}
    data["Time"] = 36000.0
    data["Amount"] = 85.0
    data.update(overrides)
    return data


def test_risk_score_low_tier():
    res = compute_risk_score(0.05, 0.10)
    assert 0 <= res["risk_score"] <= 34
    assert res["risk_tier"] == "Low"
    assert res["prediction"] == "Legitimate"


def test_risk_score_high_tier():
    res = compute_risk_score(0.95, 0.90)
    assert res["risk_score"] >= 70
    assert res["risk_tier"] == "High"
    assert res["prediction"] == "Fraudulent"


def test_risk_score_invalid_weights():
    bad_policy = RiskPolicy(supervised_weight=0.8, anomaly_weight=0.8)
    with pytest.raises(ValueError):
        compute_risk_score(0.5, 0.5, policy=bad_policy)


def test_validate_accepts_valid_transaction():
    cleaned = FraudPredictor.validate_transaction(make_valid_payload())
    assert cleaned["Amount"] == 85.0
    assert len(cleaned) == len(FEATURE_COLS)


def test_validate_rejects_negative_amount():
    with pytest.raises(ValueError, match="negative"):
        FraudPredictor.validate_transaction(make_valid_payload(Amount=-12.5))


def test_validate_rejects_missing_feature():
    payload = make_valid_payload()
    del payload["V14"]
    with pytest.raises(ValueError, match="Missing required feature"):
        FraudPredictor.validate_transaction(payload)


def test_validate_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        FraudPredictor.validate_transaction(make_valid_payload(V3=float("nan")))
`,
  },
  {
    path: 'README.md',
    title: 'GitHub Portfolio README',
    purpose: 'Complete internship-ready README with abstract, problem statement, objectives, architecture, installation steps, ethics, resume bullets, and interview prep.',
    language: 'markdown',
    code: `# Real-Time Credit Card Fraud Detection System

**Machine Learning, Anomaly Detection & Risk Scoring (Academic Prototype)**

## Abstract
Credit card fraud datasets exhibit extreme class imbalance (only ~0.17% fraudulent transactions in the European benchmark dataset), making naive accuracy misleading. This project implements a leak-free, end-to-end fraud detection pipeline combining supervised classification (Logistic Regression, Decision Tree, Random Forest, XGBoost), unsupervised anomaly detection (Isolation Forest), and a configurable 0–100 risk-scoring engine exposed via an interactive Streamlit dashboard.

## Problem Statement
Financial institutions must identify rare fraudulent transactions rapidly while minimizing false positives that frustrate legitimate cardholders. The challenge is detecting both known fraud patterns and unusual outlier transactions without leaking test data during preprocessing or oversampling.

## Key Objectives
- Compare four supervised classifiers alongside an unsupervised Isolation Forest anomaly detector.
- Handle extreme imbalance using stratified splitting, training-only \`StandardScaler\`, class weighting, and training-only \`SMOTE\`.
- Evaluate using fraud-appropriate metrics: **PR-AUC, Recall, Precision, F1-Score, ROC-AUC, False Positive Rate, and Confusion Matrix**.
- Compute a configurable **0–100 Fraud Risk Score** categorizing transactions into Low, Medium, and High Risk.
- Provide real-time single-transaction scoring with strict input validation and an interactive Streamlit dashboard.

## Recommended Dataset
- **Kaggle Credit Card Fraud Detection (European Cardholders, Sept 2013)**
- 284,807 transactions | 492 fraudulent (0.172%) | 284,315 legitimate (99.828%)
- Features: \`Time\`, \`Amount\`, PCA-anonymized \`V1\`–\`V28\`, Target: \`Class\` (\`0\` = legitimate, \`1\` = fraud)
- Download from Kaggle and place at \`data/raw/creditcard.csv\`.

## Quick Start (Windows + VS Code)
\`\`\`powershell
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.train_models
pytest -v
streamlit run dashboard/app.py
\`\`\`

## Disclaimer & Limitations
This is an **academic engineering prototype**, NOT a production banking system. Real-world deployment requires PCI-DSS compliance, ultra-low-latency serving, concept-drift monitoring, human-in-the-loop dispute resolution, and continuous calibration against real chargeback costs.

## Resume Description
> Built an end-to-end Credit Card Fraud Detection System in Python comparing Logistic Regression, Decision Tree, Random Forest, XGBoost, and Isolation Forest on highly imbalanced European transaction data using leak-free pipelines (train-only scaling & SMOTE), PR-AUC evaluation, a configurable 0–100 hybrid risk-scoring engine, automated pytest validation, and an interactive Streamlit dashboard.

## 5 Interview Talking Points
1. **Why Accuracy Fails:** On 0.17% fraud, predicting "legitimate" for every row gives 99.83% accuracy with 0% fraud detection recall.
2. **Preventing Data Leakage:** \`StandardScaler.fit_transform\` and \`SMOTE.fit_resample\` run strictly on \`X_train\` after stratified splitting.
3. **Why Hybrid Risk Scoring:** Supervised models catch known fraud patterns; Isolation Forest flags novel zero-day anomalies.
4. **Why PR-AUC Over ROC-AUC:** PR-AUC focuses directly on the minority fraud class without being inflated by huge true-negative counts.
5. **Business-Cost Threshold Tuning:** Lowering thresholds catches more fraud (fewer false negatives) but increases customer decline friction (more false positives).
`,
  },
];

export const WINDOWS_SETUP_STEPS = [
  {
    step: 1,
    title: 'Install Python 3.10+ and VS Code',
    detail: 'During Python setup on Windows, check "Add Python to PATH" so python and pip work in PowerShell.',
    command: 'python --version',
  },
  {
    step: 2,
    title: 'Create project directory structure',
    detail: 'Open VS Code terminal inside your desired workspace folder and create the project folders.',
    command: 'mkdir credit_card_fraud_detection; cd credit_card_fraud_detection; mkdir data\\raw, notebooks, src, models, dashboard, tests, docs',
  },
  {
    step: 3,
    title: 'Create and activate a virtual environment',
    detail: 'Keeps project dependencies isolated from your global Python installation.',
    command: 'python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1',
  },
  {
    step: 4,
    title: 'Install dependencies',
    detail: 'Save requirements.txt into the project root (or download the full ZIP above) and install packages.',
    command: 'python -m pip install --upgrade pip; pip install -r requirements.txt',
  },
  {
    step: 5,
    title: 'Place Kaggle dataset locally',
    detail: 'Download creditcard.csv from Kaggle ("Credit Card Fraud Detection" by MLG-ULB) and move it into data/raw/creditcard.csv.',
    command: 'Test-Path .\\data\\raw\\creditcard.csv',
  },
  {
    step: 6,
    title: 'Train, evaluate & save all models',
    detail: 'Runs leak-free scaling, training-only SMOTE, trains 5 algorithms, prints PR-AUC/ROC-AUC/Recall, and persists joblib artifacts.',
    command: 'python -m src.train_models',
  },
  {
    step: 7,
    title: 'Run unit & validation tests',
    detail: 'Verifies risk-scoring math, negative amount rejection, missing column checks, and NaN protection.',
    command: 'pytest -v',
  },
  {
    step: 8,
    title: 'Launch the Streamlit dashboard',
    detail: 'Opens your interactive local web dashboard in the browser at http://localhost:8501.',
    command: 'streamlit run dashboard/app.py',
  },
];

export const ETHICS_AND_LIMITATIONS = [
  {
    title: 'False Positives vs. False Negatives',
    body: 'Blocking a legitimate card causes customer frustration and lost sales (false positive). Missing a fraud causes direct financial chargeback loss (false negative). Thresholds must be tuned with business stakeholders.',
  },
  {
    title: 'Dataset Limitations & Privacy',
    body: 'The public European dataset covers only two days in September 2013 and uses anonymized PCA components (V1–V28), limiting real-world domain interpretability and omitting cardholder demographics and merchant networks.',
  },
  {
    title: 'Concept Drift Over Time',
    body: 'Fraudsters constantly adapt tactics. A static model trained on historical data degrades as spending habits, digital wallets, and attack patterns shift without scheduled retraining and drift monitoring.',
  },
  {
    title: 'Explainability & Bias',
    body: 'Black-box ensembles like XGBoost require post-hoc tools (such as SHAP) before denying customer payments, and anomaly detectors can disproportionately flag uncommon legitimate travelers or high-value purchases.',
  },
  {
    title: 'Latency & Academic Prototype Scope',
    body: 'Real bank authorization pipelines respond within tens of milliseconds with redundant failover, PCI-DSS encryption, audit logging, and real-time velocity features (transactions per minute). This project is strictly an educational prototype.',
  },
];

export const ADVANCED_EXTENSIONS = [
  { title: 'FastAPI Microservice', detail: 'Wrap FraudPredictor behind a typed /predict REST endpoint with Pydantic validation and Swagger docs.' },
  { title: 'Apache Kafka Streaming', detail: 'Stream live transaction events through a Kafka topic into a Python consumer for true event-driven scoring.' },
  { title: 'SHAP Explainability', detail: 'Generate per-transaction waterfall plots showing exactly why V14 or Amount increased a fraud risk score.' },
  { title: 'PostgreSQL / Audit DB', detail: 'Replace local CSV history with a relational database tracking analyst overrides and confirmed chargebacks.' },
  { title: 'Drift Monitoring', detail: 'Track Population Stability Index (PSI) across Amount and PCA features to trigger automatic retraining alerts.' },
  { title: 'Docker & Cloud Deployment', detail: 'Containerize API + Streamlit dashboard via Docker Compose for reproducible deployment on Cloud Run or Render.' },
];

export const INTERVIEW_POINTS = [
  'Why accuracy fails on imbalanced fraud data (0.172% fraud → predicting all zeros gives 99.83% accuracy but 0% recall).',
  'How to prevent data leakage by fitting StandardScaler and SMOTE strictly on X_train after stratified splitting.',
  'Why combining supervised classification (XGBoost/Random Forest) with unsupervised Isolation Forest catches both known patterns and novel outliers.',
  'Why Precision-Recall AUC (PR-AUC) is preferred over ROC-AUC when false positives carry real operational review costs.',
  'How business-cost matrices directly govern threshold calibration between customer decline friction and chargeback losses.',
];

export const SCREENSHOT_CHECKLIST = [
  'Overview KPIs showing total analyzed, legitimate count, fraudulent count, and risk distribution chart.',
  'Real-Time Predictor showing a Low Risk legitimate grocery purchase vs. a High Risk anomalous charge.',
  'Model Lab comparison table highlighting PR-AUC, ROC-AUC, Recall, Precision, F1, and False Positive Rate.',
  'Confusion Matrix and Precision-Recall / ROC curves contrasting SMOTE vs. no imbalance handling.',
  'Risk Policy threshold cost-curve demonstrating business trade-offs between FP and FN costs.',
  'Terminal output showing pytest passing and python -m src.train_models saving model artifacts.',
];
