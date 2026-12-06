"""Calculate grouped SHAP values in each estimator's native output units."""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from churn.data import ENGINEERED, FEATURES


def build_explainer(pipeline, background):
    estimator = pipeline.named_steps["model"]
    if isinstance(estimator, LogisticRegression):
        transformed = pipeline[:-1].transform(background)
        return shap.LinearExplainer(estimator, shap.maskers.Independent(transformed))
    return shap.TreeExplainer(estimator)


def grouped_shap(pipeline, explainer, features):
    transformer = pipeline.named_steps["prepare"]
    transformed = pipeline[:-1].transform(features)
    explanations = explainer(transformed)
    values = np.asarray(explanations.values)
    if values.ndim == 3:
        class_index = list(pipeline.classes_).index(1)
        values = values[:, :, class_index]

    grouped = pd.DataFrame(0.0, index=features.index, columns=FEATURES)
    for index, name in enumerate(transformer.get_feature_names_out()):
        kind, feature = name.split("__", 1)
        if kind == "cat":
            # The custom encoder combiner preserves the original column name.
            feature = feature.split("=", 1)[0]
        grouped[ENGINEERED.get(feature, feature)] += values[:, index]
    return grouped


def shap_units(model_name):
    return "churn probability" if model_name == "Random Forest" else "churn log-odds"
