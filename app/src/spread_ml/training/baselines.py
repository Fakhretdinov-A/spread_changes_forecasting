from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None  # type: ignore[assignment]

try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None  # type: ignore[assignment]


class ZeroChangeRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ZeroChangeRegressor":  # noqa: N803
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.zeros(len(X), dtype=float)


class LastObservedChangeRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, source_col: str = "spread_change_1"):
        self.source_col = source_col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LastObservedChangeRegressor":  # noqa: N803
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be pandas DataFrame")
        return np.asarray(X[self.source_col].fillna(0.0).to_numpy(dtype=float))


def make_scaled_pipeline(model: BaseEstimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def make_unscaled_pipeline(model: BaseEstimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def build_baseline_model_registry() -> dict[str, BaseEstimator]:
    models: dict[str, BaseEstimator] = {
        "zero_change": ZeroChangeRegressor(),
        "last_change": LastObservedChangeRegressor(source_col="spread_change_1"),
        "ridge": make_scaled_pipeline(Ridge(alpha=1.0)),
        "lasso": make_scaled_pipeline(Lasso(alpha=0.0001, max_iter=5000)),
        "elastic_net": make_scaled_pipeline(ElasticNet(alpha=0.0001, l1_ratio=0.3, max_iter=5000)),
        "hist_gbrt": make_unscaled_pipeline(
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=6,
                max_iter=300,
                random_state=42,
            )
        ),
        "random_forest": make_unscaled_pipeline(
            RandomForestRegressor(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=20,
                n_jobs=-1,
                random_state=42,
            )
        ),
        "mlp": make_scaled_pipeline(
            MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=300,
                random_state=42,
            )
        ),
    }

    if XGBRegressor is not None:
        models["xgboost"] = make_unscaled_pipeline(
            XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=42,
            )
        )

    if LGBMRegressor is not None:
        models["lightgbm"] = make_unscaled_pipeline(
            LGBMRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=-1,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
            )
        )

    return models


def apply_model_params(model: BaseEstimator, params: dict[str, Any]) -> BaseEstimator:
    configured = clone(model)
    if not params:
        return configured
    return configured.set_params(**params)
