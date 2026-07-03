from __future__ import annotations

from pydantic import BaseModel, Field, ConfigDict


class PatientFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(..., ge=1, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=3)
    trestbps: int = Field(..., ge=50, le=250)
    chol: int = Field(..., ge=80, le=700)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalachh: int = Field(..., ge=40, le=250)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0, le=10)
    slope: int = Field(..., ge=0, le=2)
    ca: int = Field(..., ge=0, le=4)
    thal: int = Field(..., ge=0, le=3)


class FeatureFactor(BaseModel):
    feature: str
    importance: float


class PredictionResponse(BaseModel):
    prediction: int
    risk_label: str
    probability: float
    threshold: float
    model_version: str
    model_name: str
    event_id: str | None = None
    top_factors: list[FeatureFactor]
