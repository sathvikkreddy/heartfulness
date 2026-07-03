from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI

from heart_cdss.inference.pipeline import InferenceService
from heart_cdss.model_registry import load_production_bundle
from heart_cdss.schemas import PatientFeatures, PredictionResponse

app = FastAPI(
    title="Heart Disease CDSS API",
    version="0.1.0",
    description="Backend inference API for a heart disease clinical decision support system.",
)


@lru_cache(maxsize=1)
def get_service() -> InferenceService:
    return InferenceService(load_production_bundle())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    return get_service().bundle.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PatientFeatures) -> dict:
    return get_service().predict(payload)
