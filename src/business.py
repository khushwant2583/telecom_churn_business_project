import pandas as pd

def score_business_value(customers, churn_probability, success_rate=0.30,
                         horizon_months=6, offer_cost=25.0):
    """Scenario-based expected revenue retention; not causal uplift."""
    out = customers.copy()
    out["churn_probability"] = churn_probability
    out["expected_revenue_retained"] = (
        out["churn_probability"] * success_rate *
        pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0) *
        horizon_months
    )
    out["offer_cost"] = offer_cost
    out["expected_net_value"] = out["expected_revenue_retained"] - offer_cost
    out["priority"] = "Do not target"
    out.loc[
        (out["churn_probability"] >= 0.60) & (out["expected_net_value"] > 0),
        "priority"
    ] = "High priority"
    out.loc[
        (out["churn_probability"] >= 0.35) &
        (out["churn_probability"] < 0.60) &
        (out["expected_net_value"] > 0),
        "priority"
    ] = "Medium priority"
    return out.sort_values("expected_net_value", ascending=False)
