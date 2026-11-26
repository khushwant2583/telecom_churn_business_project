from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src.business import score_business_value

ART = Path("artifacts")
st.set_page_config(page_title="Churn & Retention Intelligence", layout="wide")
st.title("Customer Churn Intelligence & Revenue Retention")
st.caption("Decision-support prototype — financial outputs are scenario estimates, not realised savings.")

if not (ART / "churn_pipeline.joblib").exists():
    st.warning("Train the model first: python train.py --data <path-to-your-telco-csv>")
    st.stop()

model = joblib.load(ART / "churn_pipeline.joblib")
st.sidebar.header("Campaign assumptions")
success = st.sidebar.slider("Retention offer success rate (assumption)", 0.05, 0.70, 0.30, 0.05)
horizon = st.sidebar.slider("Revenue horizon (months)", 1, 12, 6)
cost = st.sidebar.number_input("Offer cost per targeted customer", min_value=0.0, value=25.0, step=5.0)

uploaded = st.file_uploader("Upload customer records CSV (same feature columns as training data)", type="csv")
if uploaded:
    customers = pd.read_csv(uploaded)
elif (ART / "X_test.joblib").exists():
    customers = joblib.load(ART / "X_test.joblib")
    st.info("Showing the saved holdout sample. Upload a separate customer file for a campaign simulation.")
else:
    st.stop()

if "customerID" in customers.columns:
    ids = customers["customerID"].astype(str).reset_index(drop=True)
    features = customers.drop(columns=["customerID"])
else:
    ids = pd.Series([f"Customer_{i+1}" for i in range(len(customers))])
    features = customers.copy()

if "Churn" in features.columns:
    features = features.drop(columns=["Churn"])
features = features.reset_index(drop=True)

prob = model.predict_proba(features)[:, 1]
results = score_business_value(features, prob, success, horizon, cost)
results.insert(0, "Customer", ids.iloc[results.index].values)
results["churn_probability_pct"] = (results["churn_probability"] * 100).round(1)

a, b, c, d = st.columns(4)
a.metric("Customers assessed", f"{len(results):,}")
b.metric("High-priority customers", f"{(results['priority']=='High priority').sum():,}")
c.metric("Expected revenue retained", f"${results['expected_revenue_retained'].sum():,.0f}")
d.metric("Expected net value", f"${results['expected_net_value'].sum():,.0f}")

st.subheader("Retention opportunity shortlist")
st.dataframe(
    results[["Customer", "churn_probability_pct", "MonthlyCharges",
             "expected_revenue_retained", "offer_cost", "expected_net_value", "priority"]]
    .sort_values("expected_net_value", ascending=False),
    use_container_width=True
)
st.download_button("Download retention shortlist",
                   results.to_csv(index=False).encode("utf-8"),
                   "retention_opportunities.csv", "text/csv")

if (ART / "shap_global_importance.png").exists():
    st.subheader("What drives churn predictions?")
    st.image(str(ART / "shap_global_importance.png"), use_container_width=True)
else:
    st.info("Run `python explain.py` to generate SHAP explanations.")

st.caption("Interpretation: expected revenue retained = churn probability × assumed offer success rate × monthly charges × horizon. "
           "Expected net value subtracts offer cost. Validate offer effectiveness with a controlled experiment before claiming savings.")
