# Implementation Plan

## Scope

Build a backend-first ML application for heart disease risk prediction. The frontend is implemented in Streamlit and remains replaceable because inference is exposed through a FastAPI service boundary.

## Work Breakdown

1. Requirements and architecture
   - Keep the GR4ML Business View, Analytics Design View, and Data Preparation View in the report.
   - Use Client-Server / Model-as-a-Service and Pipes-and-Filters as the two implemented architectural patterns.

2. Model training
   - Load `SEML_heartdisease_dataset.csv`.
   - Validate the 13 clinical features and target column.
   - Train a Random Forest classifier inside a reproducible sklearn pipeline.
   - Tune the classification threshold to preserve high recall.

3. Model versioning
   - Store each release as `heart_rf_v<semver>.joblib`.
   - Store paired metadata as `heart_rf_v<semver>_metadata.json`.
   - Load the active production artifact through `production_model.json`.

4. Inference backend
   - Validate input using strict Pydantic schemas.
   - Run inference through the saved sklearn pipeline.
   - Return class label, probability, active threshold, model version, and top feature factors.
   - Log privacy-safe telemetry metadata without storing patient inputs.

5. Verification
   - Add schema tests.
   - Run a training smoke test.
   - Run API health and prediction checks.

## Frontend Boundary

The Streamlit frontend collects the same 13 features, submits a JSON payload to `/predict`, and renders the returned risk label, probability, model version, telemetry event id, and explanatory factors.
