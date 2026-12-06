"""Run with streamlit run app.py."""

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from churn.data import CATEGORICAL, FEATURES, NUMERIC, make_demo_data, validate_features
from churn.explain import build_explainer, grouped_shap, shap_units
from churn.predict import score_customers
from churn.retention import recommend
from churn.train import ARTIFACT, train

st.set_page_config(page_title="Customer Churn & Retention", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Training the demo models. This runs once per app process.")
def load_demo():
    return train(make_demo_data(), demo=True)


@st.cache_resource
def load_trained_model(modified_at):
    return joblib.load(ARTIFACT)


def overview(bundle):
    data = bundle["overview"]
    left, right = st.columns(2)
    left.metric("Customer records", f"{len(data):,}")
    right.metric("Observed churn rate", f"{data['churn'].mean():.1%}")

    feature = st.selectbox("Group observed churn by", list(CATEGORICAL))
    rates = data.assign(group=data[feature].fillna("Missing")).groupby(
        "group", as_index=False,
    ).agg(customers=("churn", "size"), churn_rate=("churn", "mean"))
    st.altair_chart(
        alt.Chart(rates).mark_bar(color="#287A75").encode(
            x=alt.X("group:N", title=feature.replace("_", " ").title()),
            y=alt.Y("churn_rate:Q", title="Observed churn rate", axis=alt.Axis(format="%")),
            tooltip=["group", "customers", alt.Tooltip("churn_rate", format=".1%")],
        ),
        use_container_width=True,
    )

    feature = st.selectbox("Numeric feature distribution", list(NUMERIC), format_func=lambda key: NUMERIC[key][0])
    st.caption(f"Missing values for this feature: {data[feature].isna().sum():,}")
    histogram = data[[feature, "churn"]].dropna().assign(
        Outcome=lambda frame: frame["churn"].map({0: "Stayed", 1: "Churned"})
    )
    st.altair_chart(
        alt.Chart(histogram).mark_bar(opacity=0.55).encode(
            x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=25), title=NUMERIC[feature][0]),
            y=alt.Y("count():Q", stack=None, title="Customers"),
            color="Outcome:N",
        ),
        use_container_width=True,
    )


def performance(bundle):
    st.subheader("Model comparison")
    st.caption(
        f"Models are ranked by five-fold cross-validation average precision. "
        f"The other metrics use the {bundle['test_rows']:,}-customer held-out split."
    )
    if "test_churn_rate" in bundle:
        st.caption(f"Test-set churn prevalence (average precision baseline): {bundle['test_churn_rate']:.1%}.")
    comparison = bundle["comparison"]
    st.dataframe(comparison.drop(columns="Parameters").round(3), hide_index=True)
    with st.expander("Best hyperparameters"):
        st.json(dict(zip(comparison["Model"], comparison["Parameters"])))
    st.subheader(f"Confusion matrix · {bundle['model_name']}")
    st.dataframe(pd.DataFrame(
        bundle["confusion"],
        index=["Actual stayed", "Actual churned"],
        columns=["Predicted stayed", "Predicted churned"],
    ))
    st.subheader("Global churn drivers")
    st.caption(f"Mean absolute grouped SHAP values on held-out customers, in {shap_units(bundle['model_name'])}.")
    st.bar_chart(bundle["importance"].rename("Mean absolute SHAP"), horizontal=True)


def single_customer(bundle):
    st.subheader("Score one customer")
    with st.form("customer"):
        columns = st.columns(2)
        row = {}
        for index, (feature, (label, minimum, default)) in enumerate(NUMERIC.items()):
            row[feature] = columns[index % 2].number_input(label, min_value=minimum, value=default)
        for index, (feature, options) in enumerate(CATEGORICAL.items()):
            row[feature] = columns[index % 2].selectbox(feature.replace("_", " ").title(), options)
        submitted = st.form_submit_button("Predict churn", type="primary")
    if submitted:
        st.session_state["scored_row"] = row
        st.session_state.pop("ai_plan", None)
    if "scored_row" not in st.session_state:
        return

    row = st.session_state["scored_row"]
    frame = pd.DataFrame([row])
    result = score_customers(bundle, frame).iloc[0]
    probability, segment = result["churn_probability"], result["risk_segment"]
    left, right = st.columns(2)
    left.metric("Estimated churn probability", f"{probability:.1%}")
    right.metric("Risk segment", segment)

    pipeline = bundle["pipeline"]
    explainer = build_explainer(pipeline, bundle["background"])
    contributions = grouped_shap(pipeline, explainer, validate_features(frame)).iloc[0]
    st.subheader("What drove this prediction")
    st.caption(
        f"Positive SHAP values push the churn score higher. "
        f"Negative values push it lower. Units are {shap_units(bundle['model_name'])}."
    )
    chart = contributions.rename_axis("feature").reset_index(name="contribution")
    st.altair_chart(
        alt.Chart(chart).mark_bar().encode(
            x="contribution:Q", y=alt.Y("feature:N", sort="-x"),
            color=alt.condition("datum.contribution > 0", alt.value("#C05A37"), alt.value("#287A75")),
            tooltip=["feature", alt.Tooltip("contribution", format="+.4f")],
        ),
        use_container_width=True,
    )
    st.subheader("Retention plan")
    if st.button("Generate AI draft", help="Sends the estimated risk and driver names to the configured API."):
        with st.spinner("Drafting retention actions…"):
            st.session_state["ai_plan"] = recommend(probability, segment, contributions, use_ai=True)
    plan, source = st.session_state.get("ai_plan") or recommend(probability, segment, contributions)
    st.caption(source)
    st.markdown(plan)


def batch(bundle):
    st.subheader("Score a CSV")
    st.caption("Upload one row per customer. The template includes an optional customer ID.")
    template = make_demo_data(12)[["customer_id", *FEATURES]]
    st.download_button("Download example CSV", template.to_csv(index=False), "customers.csv", "text/csv")
    uploaded = st.file_uploader("Customer CSV", type="csv")
    if uploaded is None:
        return
    try:
        frame = pd.read_csv(uploaded, dtype={"customer_id": "string"}, nrows=50_001)
        if len(frame) > 50_000:
            raise ValueError("Upload 50,000 rows or fewer per file.")
        scored = score_customers(bundle, frame)
    except (ValueError, UnicodeError) as error:
        st.error(str(error))
        return
    counts = scored["risk_segment"].value_counts()
    for column, segment in zip(st.columns(3), ["High", "Medium", "Low"]):
        column.metric(f"{segment} risk", f"{counts.get(segment, 0):,}")
    st.dataframe(scored.head(250), hide_index=True)
    st.download_button("Download all predictions", scored.to_csv(index=False), "churn_predictions.csv", "text/csv")


def main():
    st.title("Customer Churn & Retention")
    bundle = load_trained_model(ARTIFACT.stat().st_mtime_ns) if ARTIFACT.exists() else load_demo()
    data_source = "Synthetic demo data" if bundle["demo"] else "Custom training data"
    threshold = bundle["threshold"]
    st.caption(
        f"{data_source} · {bundle['model_name']} · "
        f"High risk ≥ {threshold:.1%}, medium risk ≥ {threshold / 2:.1%}, low risk below that"
    )
    with st.sidebar:
        page = st.radio("Dashboard", ["Overview", "Model performance", "Customer prediction", "Batch scoring"])
    pages = {
        "Overview": overview, "Model performance": performance,
        "Customer prediction": single_customer, "Batch scoring": batch,
    }
    pages[page](bundle)


if __name__ == "__main__":
    main()
