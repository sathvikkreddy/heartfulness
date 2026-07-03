import pytest
from pydantic import ValidationError

from heart_cdss.schemas import PatientFeatures


VALID_PAYLOAD = {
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
    "thal": 1,
}


def test_patient_features_accepts_valid_payload():
    parsed = PatientFeatures(**VALID_PAYLOAD)
    assert parsed.age == 63


def test_patient_features_rejects_extra_field():
    payload = dict(VALID_PAYLOAD)
    payload["patient_name"] = "Private"

    with pytest.raises(ValidationError):
        PatientFeatures(**payload)


def test_patient_features_rejects_negative_blood_pressure():
    payload = dict(VALID_PAYLOAD)
    payload["trestbps"] = -1

    with pytest.raises(ValidationError):
        PatientFeatures(**payload)
