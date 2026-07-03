from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def log_prediction_event(
    *,
    log_path: Path,
    model_version: str,
    prediction: int,
    probability: float,
    threshold: float,
) -> str:
    """Append non-identifying inference metadata for operational monitoring."""
    event_id = str(uuid4())
    event: dict[str, Any] = {
        "event_id": event_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "prediction": prediction,
        "probability": probability,
        "threshold": threshold,
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")

    return event_id
