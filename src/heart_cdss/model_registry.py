from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from heart_cdss.config import MODEL_DIR


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    metadata: dict[str, Any]

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))


def production_pointer_path(model_dir: Path = MODEL_DIR) -> Path:
    return model_dir / "production_model.json"


def load_production_bundle(model_dir: Path = MODEL_DIR) -> ModelBundle:
    pointer_path = production_pointer_path(model_dir)
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"Missing production model pointer: {pointer_path}. "
            "Run the training script first."
        )

    pointer = json.loads(pointer_path.read_text())
    model_path = model_dir / pointer["active_model"]
    metadata_path = model_dir / pointer["active_metadata"]

    if not model_path.exists():
        raise FileNotFoundError(f"Active model artifact not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Active metadata artifact not found: {metadata_path}")

    return ModelBundle(
        model=joblib.load(model_path),
        metadata=json.loads(metadata_path.read_text()),
    )
