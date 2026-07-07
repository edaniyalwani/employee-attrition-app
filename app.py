"""
Employee Attrition Predictor — Streamlit App
---------------------------------------------
Run locally with:   streamlit run app.py

This app loads the trained pipeline (attrition_model.pkl) and lets a user
enter an employee's details to get a prediction of whether they are likely
to leave the company, along with the model's confidence.
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📊", layout="centered")

# ---------------------------------------------------------------------------
# Load model + metadata (cached so it only loads once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("attrition_model.pkl")
    with open("model_columns.json") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_model()
num_info = meta["numerical_cols"]
cat_info = meta["categorical_cols"]
feature_order = meta["feature_order"]

st.title("📊 Employee Attrition Predictor")
st.write(
    f"This tool predicts the likelihood that an employee will leave the company, "
    f"using a **{meta['model_name']}** model trained on IBM's HR Employee Attrition dataset."
)
st.divider()

# ---------------------------------------------------------------------------
# Build the input form
# ---------------------------------------------------------------------------
st.subheader("Enter employee details")

with st.form("attrition_form"):
    inputs = {}

    col1, col2 = st.columns(2)

    # Split fields evenly across two columns for a cleaner layout
    all_fields = list(cat_info.keys()) + list(num_info.keys())
    left_fields = feature_order[: len(feature_order) // 2]
    right_fields = feature_order[len(feature_order) // 2 :]

    def render_field(field, container):
        with container:
            if field in cat_info:
                inputs[field] = st.selectbox(field, cat_info[field])
            else:
                info = num_info[field]
                # Use integer widgets for whole-number-looking ranges, else float
                is_int_like = float(info["min"]).is_integer() and float(info["max"]).is_integer()
                default = int(round(info["mean"])) if is_int_like else round(info["mean"], 2)
                if is_int_like:
                    inputs[field] = st.slider(
                        field, int(info["min"]), int(info["max"]), int(default)
                    )
                else:
                    inputs[field] = st.slider(
                        field, float(info["min"]), float(info["max"]), float(default)
                    )

    for field in left_fields:
        render_field(field, col1)
    for field in right_fields:
        render_field(field, col2)

    submitted = st.form_submit_button("Predict attrition risk", use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if submitted:
    input_df = pd.DataFrame([inputs])[feature_order]
    proba = model.predict_proba(input_df)[0, 1]
    prediction = model.predict(input_df)[0]

    st.divider()
    st.subheader("Result")

    if prediction == 1:
        st.error(f"⚠️ This employee is **likely to leave** — estimated risk: **{proba:.1%}**")
    else:
        st.success(f"✅ This employee is **likely to stay** — estimated risk: **{proba:.1%}**")

    st.progress(min(max(proba, 0.0), 1.0))
    st.caption(
        "This is a probability estimate from a machine-learning model trained on historical "
        "HR data. It should support, not replace, human judgment about real employees."
    )

st.divider()
with st.expander("About this model"):
    st.write(
        "- Trained on the IBM HR Employee Attrition dataset (1,470 employees, 35 features).\n"
        "- Preprocessing: standard scaling for numeric features, one-hot encoding for categorical features.\n"
        "- Class imbalance (only ~16% of employees left) was handled using balanced class weighting.\n"
        "- Several models (Logistic Regression, Random Forest, Gradient Boosting) were compared "
        "using 5-fold cross-validation and ROC-AUC; the best performer was kept.\n"
        "- See `metrics_report.txt` in the project repo for full evaluation metrics."
    )
