"""Reusable data preparation and evaluation utilities for the project dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Age", "EstimatedSalary"]
TARGET = "Purchased"


def load_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, int]:
    """Load and validate the project CSV, removing exact duplicate rows."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Keep Social_Network_Ads.csv beside app.py."
        )

    raw = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing_columns = [column for column in required if column not in raw.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_columns)}"
        )

    data = raw[required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # A target label cannot be imputed reliably; reject rows where it is absent.
    data = data.dropna(subset=[TARGET]).copy()
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)

    labels = set(data[TARGET].dropna().unique().tolist())
    if labels != {0, 1}:
        raise ValueError(
            "Purchased must contain exactly two target labels: "
            "0 (not purchased) and 1 (purchased)."
        )
    if data.empty:
        raise ValueError("The dataset contains no usable rows after validation.")
    if data[FEATURES].isna().all(axis=None):
        raise ValueError("Both input feature columns are entirely empty.")

    data[TARGET] = data[TARGET].astype(int)
    return data, duplicate_count


def build_pipeline(classifier: Any) -> Pipeline:
    """Create a leakage-safe preprocessing and classification pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate(data: pd.DataFrame) -> dict[str, Any]:
    """Compare five classifiers using training-only CV and one holdout test set."""
    x = data[FEATURES]
    y = data[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model_definitions = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(kernel="rbf", random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    smallest_class = int(y_train.value_counts().min())
    n_splits = min(5, smallest_class)
    if n_splits < 2:
        raise ValueError(
            "Not enough examples in each target class for stratified cross-validation."
        )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    fitted_models: dict[str, Pipeline] = {}
    test_predictions: dict[str, pd.Series] = {}
    rows: list[dict[str, float | str]] = []

    for name, estimator in model_definitions.items():
        pipeline = build_pipeline(estimator)
        cv_result = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )

        # Fit on the training partition; use the holdout only for evaluation.
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        fitted_models[name] = pipeline
        test_predictions[name] = pd.Series(
            prediction, index=y_test.index, name=name
        )

        row: dict[str, float | str] = {"Model": name}
        for metric in scoring:
            values = cv_result[f"test_{metric}"]
            row[f"CV {metric.title()}"] = float(values.mean())
            row[f"CV {metric.title()} SD"] = float(values.std())
        row.update(
            {
                "Test Accuracy": float(accuracy_score(y_test, prediction)),
                "Test Precision": float(
                    precision_score(y_test, prediction, zero_division=0)
                ),
                "Test Recall": float(recall_score(y_test, prediction, zero_division=0)),
                "Test F1-Score": float(f1_score(y_test, prediction, zero_division=0)),
            }
        )
        rows.append(row)

    results = pd.DataFrame(rows).sort_values(
        by=["CV F1", "CV Accuracy"], ascending=False
    ).reset_index(drop=True)
    best_model_name = str(results.iloc[0]["Model"])
    best_model = fitted_models[best_model_name]
    best_prediction = test_predictions[best_model_name]

    return {
        "data": data,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": fitted_models,
        "predictions": test_predictions,
        "results": results,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_prediction": best_prediction,
        "confusion_matrix": confusion_matrix(
            y_test, best_prediction, labels=[0, 1]
        ),
        "classification_report": classification_report(
            y_test, best_prediction, output_dict=True, zero_division=0
        ),
        "cv_splits": n_splits,
    }
