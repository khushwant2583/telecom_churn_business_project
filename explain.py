from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

ART = Path("artifacts")
model = joblib.load(ART / "churn_pipeline.joblib")
X_test = joblib.load(ART / "X_test.joblib")

preprocessor = model.named_steps["preprocessor"]
estimator = model.named_steps["model"]
X_transformed = preprocessor.transform(X_test)
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()
feature_names = preprocessor.get_feature_names_out()

# SHAP TreeExplainer for Random Forest; Kernel/Permutation-style fallback for LR.
if estimator.__class__.__name__ == "RandomForestClassifier":
    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(X_transformed)
    if isinstance(values, list):
        values = values[1]
    elif len(values.shape) == 3:
        values = values[:, :, 1]
else:
    background = shap.sample(X_transformed, min(100, X_transformed.shape[0]))
    explainer = shap.Explainer(estimator.predict_proba, background)
    explanation = explainer(X_transformed[:250])
    values = explanation.values[:, :, 1]

mean_abs = np.abs(values).mean(axis=0)
importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs
}).sort_values("mean_abs_shap", ascending=False)
importance.to_csv(ART / "shap_feature_importance.csv", index=False)

plt.figure(figsize=(9, 6))
top = importance.head(15).sort_values("mean_abs_shap")
plt.barh(top["feature"], top["mean_abs_shap"])
plt.xlabel("Mean absolute SHAP value")
plt.title("Top churn drivers (model explanation, not causation)")
plt.tight_layout()
plt.savefig(ART / "shap_global_importance.png", dpi=160)
print(importance.head(15).to_string(index=False))
print("Saved SHAP feature importance and chart in artifacts/")
