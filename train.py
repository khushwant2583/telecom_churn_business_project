import argparse, json
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
)
from src.data import load_telco, split_data
from src.business import score_business_value

ART = Path("artifacts")
ART.mkdir(exist_ok=True)

def build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])

def main(path):
    X, y = load_telco(path)
    X_train, X_test, y_train, y_test = split_data(X, y)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    }
    results, fitted = [], {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_train)),
                         ("model", estimator)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
            "pr_auc": average_precision_score(y_test, prob)
        }
        results.append(row)
        fitted[name] = pipe

    metrics = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    best_name = metrics.iloc[0]["model"]
    best = fitted[best_name]
    prob = best.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics.to_csv(ART / "model_comparison.csv", index=False)
    joblib.dump(best, ART / "churn_pipeline.joblib")
    joblib.dump(X_test, ART / "X_test.joblib")
    joblib.dump(y_test, ART / "y_test.joblib")

    scored = score_business_value(X_test.reset_index(drop=True),
                                  prob, success_rate=0.30,
                                  horizon_months=6, offer_cost=25.0)
    scored.to_csv(ART / "retention_opportunities.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred)).plot(ax=ax, colorbar=False)
    ax.set_title(f"{best_name} — holdout confusion matrix")
    fig.tight_layout()
    fig.savefig(ART / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    print("\nModel comparison:\n", metrics.to_string(index=False))
    print(f"\nSelected model by holdout ROC-AUC: {best_name}")
    print("Saved model, test split, metrics and retention shortlist in artifacts/")
    print("NOTE: Business value uses scenario assumptions, not measured savings.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    args = parser.parse_args()
    main(args.data)
