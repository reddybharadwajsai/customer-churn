"""Draft retention actions using model drivers and an optional LLM."""

import json
import os

from openai import OpenAI, OpenAIError

from churn.data import ACTIONS


def recommend(probability, segment, contributions, use_ai=False):
    drivers = contributions[contributions > 0].nlargest(3).index.tolist()
    local = "\n".join(f"- {ACTIONS[driver]}" for driver in drivers)
    if not local:
        local = "- Review recent customer feedback before deciding whether to reach out."
    if not use_ai:
        return local, "Local recommendation"

    model = os.getenv("OPENAI_MODEL")
    if not os.getenv("OPENAI_API_KEY") or not model:
        return local, "Local recommendation · API key or model is missing"

    # Only derived signals and predefined actions are sent to the service.
    context = {
        "estimated_churn_probability": round(float(probability), 3),
        "risk_segment": segment,
        "positive_model_drivers": drivers,
        "candidate_actions": [ACTIONS[driver] for driver in drivers],
    }
    try:
        with OpenAI(timeout=20.0, max_retries=0) as client:
            response = client.responses.create(
                model=model,
                store=False,
                max_output_tokens=350,
                instructions=(
                    "Draft a short retention plan for an account manager. Give a priority action, "
                    "a follow-up and one outreach sentence. Treat model drivers as hypotheses. "
                    "Never invent customer facts, available discounts, policies or commitments. "
                    "If no drivers are supplied, suggest checking recent feedback."
                ),
                input=json.dumps(context),
            )
        if response.output_text.strip():
            return response.output_text, "AI-generated draft"
    except OpenAIError:
        pass
    return local, "Local recommendation · AI draft unavailable"
