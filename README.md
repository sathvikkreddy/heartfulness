# Heart Disease Clinical Decision Support System

Assignment implementation for a heart disease prediction CDSS using a versioned ML model artifact, a backend inference API, and a placeholder frontend boundary.

## Project Tasks

1. Train and compare candidate binary classifiers.
2. Register the best model as a semantic-versioned artifact.
3. Serve predictions through a decoupled backend API.
4. Keep preprocessing, model inference, explanation, and response formatting as separate pipeline stages.
5. Preserve frontend as an independent presentation layer to be implemented later.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m heart_cdss.training.train --data data/SEML_heartdisease_dataset.csv --version 1.0.0
uvicorn heart_cdss.api.main:app --reload
```

## Model Versioning

Models are stored as release artifacts under `models/`:

- `heart_rf_v<version>.joblib`
- `heart_rf_v<version>_metadata.json`
- `production_model.json`

The API loads the active model through `production_model.json`, which enables model replacement and rollback without changing frontend or API code.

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
