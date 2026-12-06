"""Train, compare, and export a churn model."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn.data import CATEGORICAL, ENGINEERED, NUMERIC, TARGET, encoded_name, engineer, make_demo_data, validate_features
from churn.explain import build_explainer, grouped_shap

SEED = 42
ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "churn.joblib"
MODEL_GRIDS = {
    "Logistic Regression": (
        LogisticRegression(solver="liblinear", max_iter=1500, random_state=SEED),
        {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=1),
        {"model__max_depth": [5, 10, None], "model__min_samples_leaf": [2, 8]},
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=120, tree_method="hist", random_state=SEED, n_jobs=1),
        {"model__max_depth": [2, 4], "model__learning_rate": [0.03, 0.08, 0.15]},
    ),
}


def make_pipeline(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, feature_name_combiner=encoded_name,
        )),
    ])
    return Pipeline([
        ("engineer", FunctionTransformer(engineer)),
        ("prepare", ColumnTransformer([
            ("num", numeric, [*NUMERIC, *ENGINEERED]),
            ("cat", categorical, list(CATEGORICAL)),
        ])),
        ("model", model),
    ])


def evaluate(y, scores, threshold):
    predicted = scores >= threshold
    return {
        "ROC AUC": roc_auc_score(y, scores),
        "Average precision": average_precision_score(y, scores),
        "Accuracy": accuracy_score(y, predicted),
        "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0),
        "F1": f1_score(y, predicted, zero_division=0),
    }


def train(frame, demo=False):
    if TARGET not in frame:
        raise ValueError(f"Training data must contain the '{TARGET}' target.")
    if "customer_id" in frame and frame["customer_id"].dropna().duplicated().any():
        raise ValueError("Training data must contain at most one row per customer.")
    features = validate_features(frame)
    labels = frame[TARGET].astype("string").str.strip().str.lower().map({
        "0": 0, "1": 1, "0.0": 0, "1.0": 1,
        "no": 0, "yes": 1, "false": 0, "true": 1,
    })
    if labels.isna().any() or len(labels.value_counts()) != 2 or labels.value_counts().min() < 10:
        raise ValueError("Use binary churn labels and at least 10 rows in each class.")
    labels = labels.astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=SEED,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    best_name, best_pipeline, best_cv, best_threshold = None, None, -1.0, 0.5
    for name, (model, grid) in MODEL_GRIDS.items():
        search = GridSearchCV(
            make_pipeline(model), grid, scoring="average_precision", cv=cv, error_score="raise",
        )
        search.fit(x_train, y_train)
        pipeline = search.best_estimator_
        oof = cross_val_predict(pipeline, x_train, y_train, cv=cv, method="predict_proba")[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_train, oof)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        threshold = float(thresholds[np.argmax(f1)])
        test_scores = pipeline.predict_proba(x_test)[:, 1]
        results.append({
            "Model": name, "CV average precision": search.best_score_, "Threshold": threshold,
            **evaluate(y_test, test_scores, threshold), "Parameters": search.best_params_,
        })
        if search.best_score_ > best_cv:
            best_name, best_pipeline = name, pipeline
            best_cv, best_threshold = search.best_score_, threshold

    background = x_train.sample(n=min(100, len(x_train)), random_state=SEED)
    explanation_sample = x_test.sample(n=min(250, len(x_test)), random_state=SEED)
    shap_values = grouped_shap(best_pipeline, build_explainer(best_pipeline, background), explanation_sample)
    scores = best_pipeline.predict_proba(x_test)[:, 1]
    return {
        "pipeline": best_pipeline, "model_name": best_name, "threshold": best_threshold,
        "comparison": pd.DataFrame(results).sort_values("CV average precision", ascending=False),
        "test_churn_rate": float(y_test.mean()),
        "confusion": confusion_matrix(y_test, scores >= best_threshold, labels=[0, 1]),
        "background": background, "importance": shap_values.abs().mean().sort_values(ascending=False),
        "overview": features.assign(churn=labels), "demo": demo, "test_rows": len(x_test),
    }


def save_artifact(bundle, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Labeled CSV. Defaults to synthetic demo data.")
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    data = pd.read_csv(args.data, dtype={"customer_id": "string"}) if args.data else make_demo_data()
    bundle = train(data, demo=args.data is None)
    save_artifact(bundle, args.output)
    print(bundle["comparison"].drop(columns="Parameters").round(3).to_string(index=False))
    print(f"Selected {bundle['model_name']}. Saved {args.output}")


if __name__ == "__main__":
    main()
