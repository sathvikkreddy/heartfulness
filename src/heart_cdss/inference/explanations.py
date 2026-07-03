from __future__ import annotations

import pandas as pd


def top_feature_factors(model, features: pd.DataFrame, limit: int = 5) -> list[dict[str, float]]:
    """Return per-request factor scores for tree-based models.

    The score combines model feature importance with the magnitude of the
    request's scaled feature value. This is not a substitute for SHAP, but it is
    a local, request-specific explanation that is lightweight enough for the
    assignment implementation.
    """
    estimator = getattr(model, "named_steps", {}).get("classifier", model)
    importances = getattr(estimator, "feature_importances_", None)

    if importances is None:
        return []

    transformer = getattr(model, "named_steps", {}).get("scaler")
    if transformer is not None:
        transformed = transformer.transform(features)[0]
    else:
        transformed = features.iloc[0].to_numpy()

    rows = []
    for name, importance, value in zip(features.columns, importances, transformed, strict=True):
        factor_score = abs(float(value)) * float(importance)
        rows.append({"feature": name, "importance": round(factor_score, 6)})

    rows.sort(key=lambda item: item["importance"], reverse=True)
    return rows[:limit]
