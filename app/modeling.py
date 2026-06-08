from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "loan_status"

FEATURE_COLUMNS = [
    "person_age",
    "person_gender",
    "person_education",
    "person_income",
    "person_emp_exp",
    "person_home_ownership",
    "loan_amnt",
    "loan_intent",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
    "previous_loan_defaults_on_file",
]
NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
]
CATEGORICAL_FEATURES = [
    "person_gender",
    "person_education",
    "person_home_ownership",
    "loan_intent",
    "previous_loan_defaults_on_file",
]

DEFAULT_MODEL_PATH = Path("models/model.pkl")
REQUIRED_INPUT_COLUMNS = [column for column in FEATURE_COLUMNS if column != "loan_percent_income"]

POSITIVE_TARGETS = {"1", "y", "yes", "true", "approved", "approve", "одобрено"}
NEGATIVE_TARGETS = {"0", "n", "no", "false", "rejected", "reject", "denied", "отказ"}


def canonical_column_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {column: canonical_column_name(column) for column in df.columns}
    result = df.rename(columns=renamed).copy()
    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].astype(str).str.strip()
    return result


def normalize_target(series: pd.Series) -> pd.Series:
    return series.apply(_target_to_int).astype(int)


def _target_to_int(value: Any) -> int:
    if pd.isna(value):
        raise ValueError("loan_status contains empty values")

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric_value = float(value)
        if numeric_value in (0.0, 1.0):
            return int(numeric_value)

    text = str(value).strip().lower()
    if text in POSITIVE_TARGETS:
        return 1
    if text in NEGATIVE_TARGETS:
        return 0
    raise ValueError(f"Unsupported loan_status value: {value!r}")


def status_from_prediction(value: Any) -> str:
    return "approved" if int(value) == 1 else "rejected"


def prepare_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(raw_df)

    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    if "loan_percent_income" not in df.columns:
        loan_amount = pd.to_numeric(df["loan_amnt"], errors="coerce")
        income = pd.to_numeric(df["person_income"], errors="coerce")
        df["loan_percent_income"] = loan_amount / income.replace(0, np.nan)

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].fillna("unknown").astype(str).str.strip().str.lower()

    return df[FEATURE_COLUMNS]


def clean_training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    normalized = normalize_columns(df)
    if TARGET_COLUMN not in normalized.columns:
        raise ValueError("CSV must contain loan_status for training")

    y = normalize_target(normalized[TARGET_COLUMN])
    x = prepare_features(normalized)
    train_df = x.copy()
    train_df[TARGET_COLUMN] = y
    train_df = train_df.dropna(subset=NUMERIC_FEATURES)
    train_df = train_df[
        (train_df["person_age"].between(18, 100))
        & (train_df["person_income"] > 0)
        & (train_df["person_emp_exp"].between(0, 70))
        & (train_df["loan_amnt"] > 0)
        & (train_df["loan_int_rate"] > 0)
        & (train_df["loan_percent_income"].between(0, 1))
        & (train_df["cb_person_cred_hist_length"] > 0)
        & (train_df["credit_score"].between(300, 850))
    ]

    for column in NUMERIC_FEATURES:
        lower = train_df[column].quantile(0.01)
        upper = train_df[column].quantile(0.99)
        train_df[column] = train_df[column].clip(lower, upper)

    y_clean = train_df.pop(TARGET_COLUMN).astype(int)
    if y_clean.nunique() < 2:
        raise ValueError("Training data must contain both approved and rejected loans")
    return train_df, y_clean


def build_pipeline(classifier: Any) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def train_models(df: pd.DataFrame) -> dict[str, Any]:
    x, y = clean_training_frame(df)
    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    metrics: dict[str, dict[str, float | None]] = {}
    best_name = ""
    best_score = -1.0
    best_pipeline: Pipeline | None = None

    for name, classifier in candidates.items():
        pipeline = build_pipeline(classifier)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        probabilities = pipeline.predict_proba(x_test)[:, 1]

        roc_auc = None
        if y_test.nunique() == 2:
            roc_auc = float(roc_auc_score(y_test, probabilities))
        accuracy = float(accuracy_score(y_test, predictions))
        metrics[name] = {
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            "accuracy": round(accuracy, 4),
        }

        selection_score = roc_auc if roc_auc is not None else accuracy
        if selection_score > best_score:
            best_name = name
            best_score = selection_score
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("Model training failed")

    return {
        "pipeline": best_pipeline,
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET_COLUMN,
        "best_model": best_name,
        "metrics": metrics,
        "created_at": datetime.now(UTC).isoformat(),
    }


def train_and_save_model(csv_path: str | Path, model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    artifact = train_models(df)
    save_artifact(artifact, model_path)
    return artifact


def save_artifact(artifact: dict[str, Any], model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    artifact = joblib.load(model_path)
    if isinstance(artifact, Pipeline):
        artifact = {
            "pipeline": artifact,
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
            "best_model": "uploaded_pipeline",
            "metrics": {},
        }

    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("PKL must contain sklearn Pipeline or artifact with 'pipeline'")
    return artifact


def predict_dataframe(raw_df: pd.DataFrame, artifact: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    pipeline = artifact["pipeline"]
    features = prepare_features(raw_df)
    predictions = pipeline.predict(features)

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(features)[:, 1]
    else:
        probabilities = np.full(len(features), np.nan)

    result = features.copy()
    result["approval_probability"] = np.round(probabilities, 4)
    result[TARGET_COLUMN] = [status_from_prediction(value) for value in predictions]
    return result, probabilities


def predict_csv(csv_bytes: bytes, artifact: dict[str, Any]) -> dict[str, Any]:
    df = pd.read_csv(BytesIO(csv_bytes))
    normalized = normalize_columns(df)
    result, probabilities = predict_dataframe(normalized, artifact)

    roc_auc = None
    if TARGET_COLUMN in normalized.columns:
        y_true = normalize_target(normalized[TARGET_COLUMN])
        if y_true.nunique() == 2:
            roc_auc = round(float(roc_auc_score(y_true, probabilities)), 4)

    output = normalized.copy()
    output["predicted_loan_status"] = result[TARGET_COLUMN]
    output["approval_probability"] = result["approval_probability"]
    return {
        "roc_auc": roc_auc,
        "rows": _json_records(output),
    }


def _json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.replace({np.nan: None})
    return clean.to_dict(orient="records")
