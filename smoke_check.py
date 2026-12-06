"""Verify saved models, explanation additivity, scoring, and the Streamlit entry point."""

from unittest.mock import patch

import joblib
import numpy as np
from streamlit.testing.v1 import AppTest

from churn.data import FEATURES, make_demo_data, validate_features
from churn.explain import build_explainer, grouped_shap
from churn.predict import score_customers
from churn.retention import recommend
from churn.train import ARTIFACT, MODEL_GRIDS, make_pipeline


def main():
    bundle = joblib.load(ARTIFACT)
    frame = make_demo_data(150)
    scored = score_customers(bundle, frame.head(10))
    assert scored["churn_probability"].between(0, 1).all()
    assert scored["customer_id"].equals(frame["customer_id"].head(10))
    assert set(scored["risk_segment"]) <= {"Low", "Medium", "High"}

    features = validate_features(frame)
    for name, (estimator, _) in MODEL_GRIDS.items():
        pipeline = make_pipeline(estimator).fit(features, frame["churn"])
        explainer = build_explainer(pipeline, features)
        sample = features.head(5)
        contributions = grouped_shap(pipeline, explainer, sample)
        assert list(contributions.columns) == FEATURES
        native = explainer(pipeline[:-1].transform(sample))
        base = np.asarray(native.base_values)
        probabilities = pipeline.predict_proba(sample)[:, 1]
        if name == "Random Forest":
            expected, base = probabilities, base[:, 1]
        else:
            expected = np.log(probabilities / (1 - probabilities))
        np.testing.assert_allclose(contributions.sum(axis=1) + base, expected, atol=1e-4)
        assert recommend(probabilities[0], "High", contributions.iloc[0])[0]

    with patch.dict("os.environ", {"OPENAI_API_KEY": "test", "OPENAI_MODEL": "test-model"}):
        with patch("churn.retention.OpenAI") as client_type:
            api = client_type.return_value.__enter__.return_value
            api.responses.create.return_value.output_text = "Review plan fit."
            plan, source = recommend(0.7, "High", contributions.iloc[0], use_ai=True)
            assert (plan, source) == ("Review plan fit.", "AI-generated draft")
            request = api.responses.create.call_args.kwargs
            assert request["store"] is False and "customer_id" not in request["input"]

    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    for page in ("Model performance", "Batch scoring", "Customer prediction"):
        app.radio[0].set_value(page).run()
        assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].label == "Estimated churn probability"
    print("Passed artifact reload, scoring, SHAP additivity for all models, and dashboard smoke checks.")


if __name__ == "__main__":
    main()
