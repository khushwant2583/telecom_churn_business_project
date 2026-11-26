import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Churn"

def load_telco(path):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' column.")
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna(subset=["TotalCharges"])
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().map({"Yes": 1, "No": 0})
    df = df.dropna(subset=[TARGET])
    y = df.pop(TARGET).astype(int)
    X = df.copy()
    return X, y

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
