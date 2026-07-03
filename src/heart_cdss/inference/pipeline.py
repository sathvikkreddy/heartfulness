from __future__ import annotations

import pandas as pd

from heart_cdss.config import FEATURE_COLUMNS, TELEMETRY_LOG
from heart_cdss.inference.explanations import top_feature_factors
from heart_cdss.model_registry import ModelBundle
from heart_cdss.schemas import PatientFeatures
from heart_cdss.telemetry import log_prediction_event


class InferenceService:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle

    def predict(self, payload: PatientFeatures) -> dict:
        frame = self._to_frame(payload)
        probability = float(self.bundle.model.predict_proba(frame)[0][1])
        prediction = int(probability >= self.bundle.threshold)
        rounded_probability = round(probability, 6)
        event_id = log_prediction_event(
            log_path=TELEMETRY_LOG,
            model_version=self.bundle.metadata["model_version"],
            prediction=prediction,
            probability=rounded_probability,
            threshold=self.bundle.threshold,
        )

        return {
            "prediction": prediction,
            "risk_label": "High Risk" if prediction else "Low Risk",
            "probability": rounded_probability,
            "threshold": self.bundle.threshold,
            "model_version": self.bundle.metadata["model_version"],
            "model_name": self.bundle.metadata["model_name"],
            "event_id": event_id,
            "top_factors": top_feature_factors(self.bundle.model, frame),
        }

    @staticmethod
    def _to_frame(payload: PatientFeatures) -> pd.DataFrame:
        values = payload.model_dump()
        return pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
