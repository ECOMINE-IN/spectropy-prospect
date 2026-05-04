"""LightGBM baseline + (deferred) U-Net."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ModelArtifact:
    feature_names: list[str]
    booster: object  # lightgbm.Booster


def train_lightgbm(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    num_boost_round: int = 500,
) -> ModelArtifact:
    """Train a LightGBM binary classifier on the fused feature stack."""
    import lightgbm as lgb

    dtrain = lgb.Dataset(X, label=y, feature_name=feature_names)
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "verbosity": -1,
    }
    booster = lgb.train(params, dtrain, num_boost_round=num_boost_round)
    return ModelArtifact(feature_names=feature_names, booster=booster)


def predict(model: ModelArtifact, X: np.ndarray) -> np.ndarray:
    return model.booster.predict(X)  # type: ignore[union-attr]
