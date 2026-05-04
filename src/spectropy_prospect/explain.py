"""SHAP explanations for the prospectivity model."""

from __future__ import annotations

import numpy as np


def explain(model: object, X: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Return mean |SHAP value| per feature for a sample of pixels."""
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    importance = np.abs(shap_values).mean(axis=0)
    return dict(zip(feature_names, importance.tolist(), strict=True))
