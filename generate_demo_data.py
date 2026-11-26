import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main(rows):
    rng = np.random.default_rng(42)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], rows,
                          p=[0.55, 0.24, 0.21])
    tenure = rng.integers(0, 73, rows)
    monthly = np.clip(rng.normal(70, 25, rows), 18, 120).round(2)
    internet = rng.choice(["DSL", "Fiber optic", "No"], rows, p=[.34, .48, .18])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], rows)
    paperless = rng.choice(["Yes", "No"], rows)
    senior = rng.choice(["Yes", "No"], rows, p=[.16, .84])
    # Synthetic relationship only; this is not observed customer behaviour.
    logit = (-1.2 + 1.25*(contract == "Month-to-month") +
             .9*(payment == "Electronic check") + .65*(tenure < 12) +
             .35*(internet == "Fiber optic") + .25*(monthly > 90))
    p = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(rows) < p, "Yes", "No")
    df = pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], rows),
        "SeniorCitizen": senior,
        "Partner": rng.choice(["Yes", "No"], rows),
        "Dependents": rng.choice(["Yes", "No"], rows),
        "tenure": tenure,
        "PhoneService": rng.choice(["Yes", "No"], rows),
        "InternetService": internet,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": (monthly * tenure).round(2),
        "Churn": churn
    })
    Path("data").mkdir(exist_ok=True)
    path = Path("data/demo_telco_churn_SYNTHETIC.csv")
    df.to_csv(path, index=False)
    print(f"Created {path} ({rows} synthetic rows). Do not report its metrics as real-world results.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1200)
    main(parser.parse_args().rows)
