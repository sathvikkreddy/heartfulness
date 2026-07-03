from __future__ import annotations

import pandas as pd


def top_feature_factors(model, features: pd.DataFrame, limit: int = 5) -> list[dict[str, float]]:
    """Return simple feature-importance factors for tree-based models."""
    estimator = getattr(model, "named_steps", {}).get("classifier", model)
    importances = getattr(estimator, "feature_importances_", None)

    if importances is None:
        return []

    rows = []
    for name, value in zip(features.columns, importances, strict=True):
        rows.append({"feature": name, "importance": round(float(value), 6)})

    rows.sort(key=lambda item: item["importance"], reverse=True)
    return rows[:limit]
