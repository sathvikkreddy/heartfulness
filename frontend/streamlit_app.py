from __future__ import annotations

import sys
from pathlib import Path

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heart_cdss.model_registry import load_production_bundle

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Heart Disease CDSS",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_model_metadata() -> dict:
    try:
        response = requests.get(f"{API_BASE_URL}/model-info", timeout=2)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return load_production_bundle().metadata


def request_prediction(payload: dict) -> dict:
    response = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=5)
    response.raise_for_status()
    return response.json()


def render_metric(label: str, value: str) -> None:
    st.markdown(f"**{label}**")
    st.markdown(value)


st.title("Heart Disease Clinical Decision Support")
st.caption("Early-risk screening powered by the active versioned ML model.")

metadata = get_model_metadata()

with st.sidebar:
    st.subheader("Active Model")
    st.write(f"Model: `{metadata['model_name']}`")
    st.write(f"Version: `{metadata['model_version']}`")
    st.write(f"Threshold: `{metadata['threshold']}`")
    st.write(f"Recall: `{metadata['metrics']['recall']}`")
    st.write(f"F1: `{metadata['metrics']['f1']}`")

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.subheader("Patient Parameters")
    c1, c2 = st.columns(2)

    with c1:
        age = st.number_input("Age", min_value=1, max_value=120, value=63, step=1)
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda v: "Female" if v == 0 else "Male", index=1)
        cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], index=3)
        trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=145, step=1)
        chol = st.number_input("Serum Cholesterol", min_value=80, max_value=700, value=233, step=1)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda v: "No" if v == 0 else "Yes", index=1)
        restecg = st.selectbox("Resting ECG", options=[0, 1, 2], index=0)

    with c2:
        thalachh = st.number_input("Max Heart Rate", min_value=40, max_value=250, value=150, step=1)
        exang = st.selectbox("Exercise-Induced Angina", options=[0, 1], format_func=lambda v: "No" if v == 0 else "Yes", index=0)
        oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=2.3, step=0.1)
        slope = st.selectbox("ST Slope", options=[0, 1, 2], index=0)
        ca = st.selectbox("Major Vessels Colored", options=[0, 1, 2, 3, 4], index=0)
        thal = st.selectbox("Thalassemia", options=[0, 1, 2, 3], index=1)

    submitted = st.button("Predict Risk", type="primary", use_container_width=True)

payload = {
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalachh": thalachh,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal,
}

with right:
    st.subheader("Prediction")
    if submitted:
        try:
            prediction = request_prediction(payload)
            probability_pct = prediction["probability"] * 100

            if prediction["prediction"] == 1:
                st.error(f"{prediction['risk_label']} ({probability_pct:.1f}% probability)")
            else:
                st.success(f"{prediction['risk_label']} ({probability_pct:.1f}% probability)")

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Probability", f"{probability_pct:.1f}%")
            with m2:
                st.metric("Threshold", prediction["threshold"])
            with m3:
                st.metric("Model", prediction["model_version"])

            st.divider()
            st.subheader("Top Contributing Factors")
            st.dataframe(prediction["top_factors"], hide_index=True, use_container_width=True)
            st.caption(f"Telemetry event: {prediction['event_id']}")
        except requests.RequestException:
            st.error("Backend API is not reachable. Start FastAPI with: uvicorn heart_cdss.api.main:app --reload")
    else:
        st.info("Enter patient parameters and run prediction.")
        render_metric("Model", f"{metadata['model_name']} v{metadata['model_version']}")
        render_metric("Decision Threshold", str(metadata["threshold"]))
