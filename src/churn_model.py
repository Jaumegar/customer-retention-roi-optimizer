from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLS = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "historical_revenue",
    "annualized_value",
    "high_support_friction",
    "contract_type",
    "tenure_segment",
]
TARGET_COL = "churned"


def load_features(
    path: str | Path = "data/processed/customers_features.parquet",
) -> pd.DataFrame:
    """Load engineered customer features."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Processed data not found at: {file_path}")
    return pd.read_parquet(file_path)


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """Scale numeric features and one-hot encode categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )


def train_and_evaluate(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Train baseline and LightGBM churn models and evaluate probability quality."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    numeric_cols = [
        "tenure_months",
        "monthly_charges",
        "support_tickets",
        "historical_revenue",
        "annualized_value",
        "high_support_friction",
    ]
    categorical_cols = ["contract_type", "tenure_segment"]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # 1. Calibrated Logistic Regression baseline
    base_logreg = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    logreg_model = CalibratedClassifierCV(base_logreg, method="sigmoid", cv=3)
    logreg_model.fit(X_train, y_train)

    # 2. LightGBM classifier
    lgbm_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "clf",
                lgb.LGBMClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=42,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgbm_pipeline.fit(X_train, y_train)

    metrics: dict[str, dict[str, float]] = {}
    for name, model in [
        ("logistic_regression", logreg_model),
        ("lightgbm", lgbm_pipeline),
    ]:
        probs = model.predict_proba(X_test)[:, 1]
        metrics[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
            "log_loss": round(float(log_loss(y_test, probs)), 4),
        }

    # Score full dataset using the LightGBM model for downstream ROI optimization
    scored_df = df.copy()
    scored_df["churn_prob"] = np.round(lgbm_pipeline.predict_proba(X)[:, 1], 4)
    return scored_df, metrics


if __name__ == "__main__":
    features_df = load_features()
    scored_df, model_metrics = train_and_evaluate(features_df)

    out_path = Path("data/processed/customers_scored.parquet")
    scored_df.to_parquet(out_path, index=False)

    print("Model Evaluation (Test Set):")
    for model_name, scores in model_metrics.items():
        print(f"  {model_name}: {scores}")
    print(f"Saved scored dataset to {out_path}")
