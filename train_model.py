"""
Employee Attrition Prediction — Model Training
------------------------------------------------
This script trains and compares several classification models to predict
employee attrition, handles class imbalance, tunes hyperparameters, and
saves the best pipeline (preprocessing + model) to disk so it can be
reused by the Streamlit web app (app.py) without retraining.

Run:  python train_model.py
Outputs:
  - attrition_model.pkl   (the trained sklearn Pipeline)
  - model_columns.json    (metadata: feature names, categories, ranges)
  - metrics_report.txt    (evaluation summary of the final model)
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("HR-Employee-Attrition.csv")

# Target: 1 = employee left, 0 = employee stayed
df["Attrition"] = df["Attrition"].apply(lambda x: 1 if x == "Yes" else 0)

# Columns that carry no information: constant values or pure ID numbers.
# (Keeping these in would let the model "memorize" IDs instead of learning
# real patterns — this is a common overfitting trap in this dataset.)
useless_cols = ["EmployeeCount", "EmployeeNumber", "StandardHours", "Over18"]
df = df.drop(columns=[c for c in useless_cols if c in df.columns])

X = df.drop(columns=["Attrition"])
y = df["Attrition"]

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
print(f"Class balance:\n{y.value_counts(normalize=True)}\n")

# ---------------------------------------------------------------------------
# 2. Train / test split (stratified so both sets keep the same ~16% attrition rate)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 3. Preprocessing pipeline (fit ONLY on training data -> no data leakage)
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# ---------------------------------------------------------------------------
# 4. Candidate models
#    class_weight="balanced" tells the model to pay more attention to the
#    minority class (people who actually left), since only ~16% of the
#    dataset left the company. Without this, a lazy model can get ~84%
#    accuracy by just always predicting "No".
# ---------------------------------------------------------------------------
candidates = {
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "params": {
            "model__C": [0.01, 0.1, 1, 10],
        },
    },
    "RandomForest": {
        "model": RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "params": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 6, 10],
            "model__min_samples_leaf": [1, 3],
        },
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "params": {
            "model__n_estimators": [150, 300],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        },
    },
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

best_overall = {"name": None, "estimator": None, "score": -1}
results_log = []

for name, cfg in candidates.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", cfg["model"])])

    grid = GridSearchCV(
        pipe,
        param_grid=cfg["params"],
        scoring="roc_auc",  # ROC-AUC is a fair metric for imbalanced classes
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    y_pred = grid.predict(X_test)
    y_proba = grid.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results_log.append(
        f"{name}: best_params={grid.best_params_} | CV ROC-AUC={grid.best_score_:.4f} "
        f"| Test Accuracy={acc:.4f} | Test F1={f1:.4f} | Test ROC-AUC={auc:.4f}"
    )
    print(results_log[-1])

    if auc > best_overall["score"]:
        best_overall = {"name": name, "estimator": grid.best_estimator_, "score": auc}

print(f"\nBest model: {best_overall['name']} (Test ROC-AUC = {best_overall['score']:.4f})")

# ---------------------------------------------------------------------------
# 5. Final evaluation of the chosen model
# ---------------------------------------------------------------------------
final_model = best_overall["estimator"]
y_pred_final = final_model.predict(X_test)
y_proba_final = final_model.predict_proba(X_test)[:, 1]

report = classification_report(y_test, y_pred_final, target_names=["Stayed", "Left"])
cm = confusion_matrix(y_test, y_pred_final)

print("\nClassification report (final model):")
print(report)
print("Confusion matrix:")
print(cm)

with open("metrics_report.txt", "w") as f:
    f.write("Model comparison (5-fold CV, scored on ROC-AUC):\n")
    f.write("\n".join(results_log))
    f.write(f"\n\nBest model selected: {best_overall['name']}\n\n")
    f.write("Final test-set classification report:\n")
    f.write(report)
    f.write(f"\nConfusion matrix:\n{cm}\n")
    f.write(f"\nFinal Test ROC-AUC: {roc_auc_score(y_test, y_proba_final):.4f}\n")
    f.write(f"Final Test Accuracy: {accuracy_score(y_test, y_pred_final):.4f}\n")

# ---------------------------------------------------------------------------
# 6. Save the trained pipeline + metadata for the Streamlit app
# ---------------------------------------------------------------------------
joblib.dump(final_model, "attrition_model.pkl")

# Save value ranges / categories so app.py can build the right input widgets
metadata = {
    "model_name": best_overall["name"],
    "numerical_cols": {
        col: {"min": float(X[col].min()), "max": float(X[col].max()), "mean": float(X[col].mean())}
        for col in numerical_cols
    },
    "categorical_cols": {col: sorted(X[col].dropna().unique().tolist()) for col in categorical_cols},
    "feature_order": X.columns.tolist(),
}
with open("model_columns.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved: attrition_model.pkl, model_columns.json, metrics_report.txt")
