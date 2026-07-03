# Heart Disease Clinical Decision Support System

Assignment implementation for a heart disease prediction CDSS using a versioned ML model artifact, a backend inference API, and a Streamlit frontend.

## Project Tasks

1. Train and compare candidate binary classifiers.
2. Register the best model as a semantic-versioned artifact.
3. Serve predictions through a decoupled backend API.
4. Keep preprocessing, model inference, explanation, and response formatting as separate pipeline stages.
5. Provide a Streamlit presentation layer for entering patient parameters and viewing model output.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m heart_cdss.training.train --data data/SEML_heartdisease_dataset.csv --version 1.0.0
```

Run the FastAPI backend:

```bash
uvicorn heart_cdss.api.main:app --reload
```

Run the Streamlit frontend:

```bash
streamlit run frontend/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
```

Frontend URL:

```text
http://127.0.0.1:8501
```

## Current Production Model

The active production model is `heart_rf_v1.0.0.joblib`, selected through `models/production_model.json`.

| Metric | Value |
| --- | ---: |
| Accuracy | 0.989418 |
| AUC | 0.998626 |
| Precision | 0.994845 |
| Recall | 0.984694 |
| F1 | 0.989744 |
| MCC | 0.978870 |
| Threshold | 0.58 |

## Model Versioning

Models are stored as release artifacts under `models/`:

- `heart_rf_v<version>.joblib`
- `heart_rf_v<version>_metadata.json`
- `production_model.json`

The API and Streamlit frontend load the active model through `production_model.json`, which enables model replacement and rollback without changing presentation-layer code.

## Feature Schema

The implementation uses the CSV feature names exactly:

`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalachh`, `exang`, `oldpeak`, `slope`, `ca`, `thal`

## API

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 63,
    "sex": 1,
    "cp": 3,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 0,
    "thalachh": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 0,
    "ca": 0,
    "thal": 1
  }'
```

## Frontend

The Streamlit frontend is located at `frontend/streamlit_app.py`. It captures the 13 required clinical inputs, loads the active versioned model, and displays:

- risk label
- predicted probability
- decision threshold
- active model version
- request-specific top feature factors from the classifier

The frontend calls the FastAPI `/predict` endpoint for inference. This preserves the Client-Server / Model-as-a-Service pattern while keeping the UI lightweight.

## Telemetry

The API writes non-identifying prediction metadata to `logs/prediction_events.jsonl`. It records event id, timestamp, model version, prediction, probability, and threshold. Patient input features are not logged.

## Verification

Latest smoke checks:

```text
pytest: 3 passed
Streamlit compile check: passed
Streamlit HTTP check: 200 OK
FastAPI prediction smoke check: passed
```
