"""Train the fake job posting detection model."""

from pathlib import Path

import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils import class_weight

from feature_engineering import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    add_engineered_features,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "fake_job_postings_engineered.csv"
MODEL_PATH = BASE_DIR / "final_complete_fake_job_model.pkl"


def load_and_preprocess_data(filepath):
    """Load the dataset and return model features with target labels."""
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    data = pd.read_csv(filepath)
    print("Original Shape:", data.shape)

    if "fraudulent" not in data.columns:
        raise ValueError("Dataset must contain a 'fraudulent' target column.")

    data = data.drop(columns=["job_id"], errors="ignore")
    data = add_engineered_features(data)

    target = pd.to_numeric(data["fraudulent"], errors="coerce")
    valid_target_rows = target.notna()
    if not valid_target_rows.all():
        dropped_rows = int((~valid_target_rows).sum())
        print(f"Dropping rows with invalid target values: {dropped_rows}")
        data = data.loc[valid_target_rows].copy()
        target = target.loc[valid_target_rows]

    target = target.astype(int)
    features = data[MODEL_FEATURE_COLUMNS].copy()
    return features, target


def create_model_pipeline(class_weights, c_value=1.0, max_features=7000):
    """Create the training pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(max_features=max_features, stop_words="english"),
                "combined_text",
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("bin", "passthrough", BINARY_COLUMNS),
            ("num", StandardScaler(), ENGINEERED_NUMERIC_COLUMNS),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    max_iter=1500,
                    class_weight=class_weights,
                    solver="liblinear",
                ),
            ),
        ]
    )


def calculate_class_weights(y_values):
    """Calculate balanced class weights for the supplied training labels."""
    classes = np.unique(y_values)
    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_values,
    )
    return dict(zip(classes, weights))


def tune_hyperparameters(X_train, y_train, X_validation, y_validation):
    """Tune hyperparameters on the validation set."""
    parameter_grid = [
        {"c_value": c_value, "max_features": max_features}
        for c_value in [0.5, 1.0, 2.0]
        for max_features in [5000, 7000]
    ]

    class_weights = calculate_class_weights(y_train)
    best_score = -1.0
    best_parameters = None

    print("\nTuning hyperparameters on validation set...")
    for parameters in parameter_grid:
        model = create_model_pipeline(class_weights, **parameters)
        model.fit(X_train, y_train)

        validation_predictions = model.predict(X_validation)
        validation_f1 = f1_score(y_validation, validation_predictions, pos_label=1)
        print(
            "C={c_value}, max_features={max_features}, validation_f1={score:.4f}".format(
                score=validation_f1,
                **parameters,
            )
        )

        if validation_f1 > best_score:
            best_score = validation_f1
            best_parameters = parameters

    print("\nBest Validation F1:", round(best_score, 4))
    print("Best Hyperparameters:", best_parameters)
    return best_parameters


def main():
    X, y = load_and_preprocess_data(DATA_PATH)

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=42,
        stratify=y_train_validation,
    )

    print("\nDataset split:")
    print("Training rows:", X_train.shape[0])
    print("Validation rows:", X_validation.shape[0])
    print("Testing rows:", X_test.shape[0])

    best_parameters = tune_hyperparameters(X_train, y_train, X_validation, y_validation)

    final_class_weights = calculate_class_weights(y_train_validation)
    model = create_model_pipeline(final_class_weights, **best_parameters)
    model.fit(X_train_validation, y_train_validation)

    y_pred = model.predict(X_test)
    print("\nFinal Test Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    print("\nFinal Model Trained & Saved Successfully!")


if __name__ == "__main__":
    main()
