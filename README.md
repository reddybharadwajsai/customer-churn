# Customer Churn Prediction & AI-Powered Retention

Train and compare churn classifiers, score individual customers or batches, and turn the strongest model signals into retention actions. The Streamlit app includes an exploratory overview, held-out model results, global and individual SHAP explanations, and downloadable predictions.

## Run locally

Use Python 3.12. On macOS, install the OpenMP library with `brew install libomp` if XGBoost reports that it cannot load `libomp.dylib`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m churn.train
python -m streamlit run app.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`.

Training writes `artifacts/churn.joblib`. The app loads that artifact if it exists and trains on deterministic synthetic data at startup otherwise. The **Batch scoring** view offers an example CSV. The app trains on 3,000 simulated customer records by default, so demo metrics describe simulated behavior.

## Train on your own data

```bash
python -m churn.train --data data/customers.csv
```

The training CSV needs one row per customer and at least ten observations per outcome. Use feature values known at the prediction date and define the label using churn observed during a consistent future window, such as 30 days. The batch CSV uses the same input fields and can omit the target.

| Column | Input |
| --- | --- |
| `customer_id` | Optional customer identifier, preserved in batch export and excluded from training |
| `tenure_months` | Nonnegative months as a customer |
| `monthly_charge` | Nonnegative monthly amount in USD |
| `support_tickets` | Nonnegative ticket count from the previous 90 days |
| `late_payments` | Nonnegative late payment count from the previous 90 days |
| `usage_change_pct` | Percentage change over the previous 30 days, at least −100 |
| `contract` | `Month-to-month`, `Annual`, or `Two-year` |
| `plan` | `Basic`, `Standard`, or `Premium` |
| `auto_pay` | `Yes` or `No` |
| `churn` | Training label, `1`/ `Yes` for churn and `0`/ `No` for stayed |

Blank feature values are imputed using statistics learned on training folds. This demo uses a stratified random split. For future-period evaluation on real customer histories, use chronological splits aligned with your prediction window. Keep real data in a private environment and load model artifacts you created or trust. Joblib deserialization executes Python code.

## How the model works

- Feature engineering estimates lifetime spend and adjusts ticket frequency for customers with less than 90 days of tenure. The preprocessing pipeline imputes missing values, scales numeric variables, and one-hot encodes categories.
- Logistic Regression, Random Forest, and XGBoost are tuned by five-fold stratified grid search on 80% of the records. Cross-validation average precision selects the dashboard model. Training-fold out-of-fold predictions select each model's F1 cutoff after hyperparameter selection. The separate 20% test split measures ROC AUC, average precision, accuracy, precision, recall, and F1.
- High risk starts at the selected cutoff. Medium risk starts at half that cutoff. These segments are prioritization rules, and the dashboard displays raw, uncalibrated model probabilities.
- Global SHAP uses mean absolute grouped contributions on held-out rows. Individual SHAP displays signed contributions. Encoded and engineered contributions are rolled up to the input fields using a fixed attribution mapping. They explain the model's estimates and should be treated as hypotheses for retention outreach.

## Reproduced demo results

| Model | CV average precision | Test ROC AUC | Test average precision | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.545 | 0.785 | 0.531 | 0.515 |
| XGBoost | 0.505 | 0.769 | 0.504 | 0.515 |
| Random Forest | 0.496 | 0.770 | 0.495 | 0.491 |

Logistic Regression was selected by cross-validation average precision. These results are from the synthetic dataset.

## Optional AI retention

Set these environment variables before launching Streamlit:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="a-responses-api-model-available-to-your-account"
```

Select **Generate AI draft** after scoring one customer. The request sends the rounded score, risk segment, positive driver field names, and predefined candidate actions to the OpenAI Responses API. With no credentials, or if the request fails, the app shows the local driver-based plan. Review drafts before using them for outreach. [OpenAI Responses API reference](https://developers.openai.com/api/reference/python/resources/responses/methods/create)

## GitHub and deployment

Create an empty GitHub repository and run these commands from this project directory. Replace the URL with your repository URL.

```bash
git init -b main
git add .
git commit -m "Build customer churn prediction and retention dashboard"
git remote add origin https://github.com/YOUR-USERNAME/customer-churn.git
git push -u origin main
```

To deploy on Streamlit Community Cloud, connect the GitHub repository, choose `app.py` as the entry point, and select Python 3.12 in the advanced settings. The deployed demo trains from the bundled generator. For optional AI, set `OPENAI_API_KEY` and `OPENAI_MODEL` as top-level Community Cloud secrets. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Verify

After training, run `python smoke_check.py`. The GitHub Actions workflow trains the demo and runs the same smoke checks on pushes and pull requests.
