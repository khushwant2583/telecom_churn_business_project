# Telecom Customer Churn Intelligence & Revenue Retention

An end-to-end applied ML project that turns churn predictions into an explainable,
prioritised customer-retention plan.

## Business question

Which customers are most likely to leave, why are they at risk, and which customers
are economically worth targeting with a retention offer?

## What this project does

1. Cleans the IBM Telco Customer Churn dataset.
2. Compares Logistic Regression and Random Forest using a stratified holdout set.
3. Evaluates ROC-AUC, PR-AUC, precision, recall, F1 and the confusion matrix.
4. Scores customers by churn probability.
5. Uses SHAP to explain model drivers globally and for individual customers.
6. Estimates the *expected* revenue retained from a hypothetical retention campaign.
7. Ranks customers by expected net value and exports a campaign shortlist.
8. Provides a Streamlit dashboard for business users.

## Dataset

Use the public **IBM Telco Customer Churn** dataset (commonly distributed as
`WA_Fn-UseC_-Telco-Customer-Churn.csv`). Download it from the IBM sample-data
repository or a reputable Kaggle mirror and place it in `data/`.

Expected target column: `Churn` (`Yes` / `No`).
The dataset contains customer demographics, subscribed services, contract,
tenure, monthly charges, total charges and churn outcome.

> The repository does not include the real customer dataset. Do not treat the
> included generated demo data as real-world evidence.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run with the real dataset

```bash
python generate_demo_data.py --rows 1200  # optional; creates SYNTHETIC data only
python train.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
python explain.py
streamlit run app.py
```

If you use generated demo data, point training to `data/demo_telco_churn_SYNTHETIC.csv`.
For a real portfolio result, train and report metrics only on the public real dataset.

## Business-impact model

For customer *i*:

- `p_i` = predicted probability of churn
- `s` = assumed probability that the retention intervention prevents churn
- `m_i` = monthly charges
- `h` = revenue horizon in months
- `c` = cost of the retention offer

`Expected revenue retained = p_i × s × m_i × h`

`Expected net value = expected revenue retained − offer cost`

These are scenario estimates, **not measured savings or causal uplift**. The
retention-success rate, horizon and offer cost are explicit assumptions. In a
real business deployment, estimate intervention effectiveness using a randomised
holdout / A-B test, and use contribution margin rather than gross revenue when
calculating profit impact.

## Suggested experiments

- Compare models and tune the decision threshold based on the cost of missed churn
  versus unnecessary retention offers.
- Segment churn drivers by contract type, tenure and service bundle.
- Compare a blanket discount with targeted offers.
- Run sensitivity analysis for 10%, 20%, 30% and 40% retention success rates.
- Evaluate campaign performance on a holdout group before claiming realised impact.

## Project structure

```text
app.py
train.py
explain.py
generate_demo_data.py
src/
  business.py
  data.py
artifacts/       # generated model, metrics and scored customers
data/            # add dataset here
```

## Resume bullet template

- Built an explainable telecom churn model to identify at-risk customers and
  prioritise retention opportunities using customer-level churn probabilities.
- Used SHAP to identify key churn drivers and translated model outputs into
  targeted retention segments.
- Estimated potential revenue retention and campaign net value under explicit
  intervention assumptions; evaluated model performance using ROC-AUC, PR-AUC
  and recall.

Replace this wording with actual measured metrics after running the real dataset.
