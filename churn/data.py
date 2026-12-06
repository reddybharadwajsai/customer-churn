"""Canonical schema, shared preprocessing, and reproducible synthetic data."""

import numpy as np
import pandas as pd

NUMERIC = {
    "tenure_months": ("Months as a customer", 0, 18),
    "monthly_charge": ("Monthly charge (USD)", 0, 65),
    "support_tickets": ("Support tickets in the last 90 days", 0, 2),
    "late_payments": ("Late payments in the last 90 days", 0, 1),
    "usage_change_pct": ("Usage change over the last 30 days (%)", -100, -10),
}
CATEGORICAL = {
    "contract": ("Month-to-month", "Annual", "Two-year"),
    "plan": ("Basic", "Standard", "Premium"),
    "auto_pay": ("Yes", "No"),
}
FEATURES = [*NUMERIC, *CATEGORICAL]
ENGINEERED = {"tickets_per_month": "support_tickets", "estimated_lifetime_spend": "monthly_charge"}
TARGET = "churn"
ACTIONS = {
    "tenure_months": "Schedule a short onboarding or account-health check-in.",
    "monthly_charge": "Review plan fit and compare available lower-cost options.",
    "support_tickets": "Review open issues and assign an owner to follow up.",
    "late_payments": "Offer billing reminders or help reviewing payment options.",
    "usage_change_pct": "Ask what changed in usage and offer targeted product guidance.",
    "contract": "Discuss contract options if they fit the customer’s needs.",
    "plan": "Review whether the current plan fits how the customer uses the service.",
    "auto_pay": "Offer help enabling automatic payments if the customer is interested.",
}


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("The input needs at least one customer row.")
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    clean = frame[FEATURES].copy()
    for column, (_, minimum, _) in NUMERIC.items():
        raw = clean[column].replace(r"^\s*$", np.nan, regex=True)
        parsed = pd.to_numeric(raw, errors="coerce")
        invalid = (raw.notna() & parsed.isna()) | np.isinf(parsed) | (parsed < minimum)
        if invalid.any():
            raise ValueError(f"{column} has {invalid.sum()} invalid value(s). Minimum is {minimum}.")
        clean[column] = parsed.astype(float)
    for column, options in CATEGORICAL.items():
        raw = clean[column].astype("string").str.strip().replace("", pd.NA)
        invalid = raw.notna() & ~raw.isin(options)
        if invalid.any():
            raise ValueError(f"{column} must contain one of: {', '.join(options)}.")
        clean[column] = raw.astype(object).where(raw.notna(), np.nan)
    return clean


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    # Normalize 90 days of tickets by up to three months of customer exposure.
    result["tickets_per_month"] = frame["support_tickets"] / frame["tenure_months"].clip(1, 3)
    result["estimated_lifetime_spend"] = frame["tenure_months"] * frame["monthly_charge"]
    return result


def make_demo_data(rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, rows)
    contract = rng.choice(CATEGORICAL["contract"], rows, p=[0.55, 0.30, 0.15])
    plan_index = rng.choice(3, rows, p=[0.35, 0.45, 0.20])
    autopay = rng.choice(CATEGORICAL["auto_pay"], rows, p=[0.60, 0.40])
    charges = np.round(np.array([40, 65, 95])[plan_index] + rng.uniform(-8, 14, rows), 2)
    tickets = rng.poisson(1.6, rows)
    late = rng.binomial(3, np.where(autopay == "Yes", 0.08, 0.25))
    usage = np.round(rng.normal(-6, 23, rows).clip(-95, 150), 1)
    log_odds = (
        -1.8 - 0.038 * tenure + 0.95 * (contract == "Month-to-month")
        + 0.34 * tickets + 0.56 * late + 0.014 * (charges - 60)
        - 0.026 * usage + 0.65 * ((usage < -25) & (tickets >= 3))
    )
    churn = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    frame = pd.DataFrame({
        "customer_id": [f"DEMO-{index:05d}" for index in range(1, rows + 1)],
        "tenure_months": tenure, "monthly_charge": charges, "support_tickets": tickets,
        "late_payments": late, "usage_change_pct": usage, "contract": contract,
        "plan": np.array(CATEGORICAL["plan"])[plan_index], "auto_pay": autopay,
        TARGET: churn,
    })
    for column in ["monthly_charge", "usage_change_pct", "auto_pay"]:
        frame.loc[rng.random(rows) < 0.03, column] = np.nan
    return frame


def encoded_name(feature, category):
    return f"{feature}={category}"
