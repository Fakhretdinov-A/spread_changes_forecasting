from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

try:
    import optuna
except Exception:
    optuna = None  # type: ignore[assignment]

from spread_ml.config.models import TrainConfig
from spread_ml.core.artifacts import ArtifactStore
from spread_ml.core.logging import get_logger
from spread_ml.domain.preprocessing import (
    add_feature_columns,
    add_target_columns,
    build_candidate_spreads,
    empty_regression_metrics,
    load_dataset,
    make_time_split,
    modeling_frame_for_horizon,
    regression_metrics,
    select_contract_panel,
)
from spread_ml.training.baselines import apply_model_params, build_baseline_model_registry
from spread_ml.training.torch_sequence import auto_select_device, run_experiment_suite

BASELINE_MODEL_TYPES = {
    "zero_change",
    "last_change",
    "ridge",
    "lasso",
    "elastic_net",
    "hist_gbrt",
    "random_forest",
    "mlp",
    "xgboost",
    "lightgbm",
}

DEFAULT_OPTUNA_SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "hist_gbrt": {
        "model__learning_rate": {"type": "float", "low": 0.01, "high": 0.2, "log": True},
        "model__max_iter": {"type": "int", "low": 100, "high": 700},
        "model__max_leaf_nodes": {"type": "int", "low": 15, "high": 63},
        "model__max_depth": {"type": "int", "low": 2, "high": 10},
        "model__min_samples_leaf": {"type": "int", "low": 10, "high": 80},
        "model__l2_regularization": {"type": "float", "low": 1e-6, "high": 10.0, "log": True},
    },
    "random_forest": {
        "model__n_estimators": {"type": "int", "low": 150, "high": 700},
        "model__max_depth": {"type": "int", "low": 4, "high": 20},
        "model__min_samples_leaf": {"type": "int", "low": 5, "high": 80},
        "model__max_features": {"type": "categorical", "choices": ["sqrt", 0.5, 0.8, 1.0]},
    },
    "xgboost": {
        "model__n_estimators": {"type": "int", "low": 150, "high": 800},
        "model__max_depth": {"type": "int", "low": 2, "high": 10},
        "model__learning_rate": {"type": "float", "low": 0.01, "high": 0.2, "log": True},
        "model__subsample": {"type": "float", "low": 0.6, "high": 1.0},
        "model__colsample_bytree": {"type": "float", "low": 0.6, "high": 1.0},
        "model__min_child_weight": {"type": "float", "low": 1.0, "high": 50.0, "log": True},
        "model__reg_alpha": {"type": "float", "low": 1e-8, "high": 10.0, "log": True},
        "model__reg_lambda": {"type": "float", "low": 1e-4, "high": 100.0, "log": True},
    },
    "lightgbm": {
        "model__n_estimators": {"type": "int", "low": 150, "high": 800},
        "model__learning_rate": {"type": "float", "low": 0.01, "high": 0.2, "log": True},
        "model__num_leaves": {"type": "int", "low": 15, "high": 127},
        "model__max_depth": {"type": "categorical", "choices": [-1, 3, 5, 8, 12]},
        "model__min_child_samples": {"type": "int", "low": 10, "high": 100},
        "model__subsample": {"type": "float", "low": 0.6, "high": 1.0},
        "model__colsample_bytree": {"type": "float", "low": 0.6, "high": 1.0},
        "model__reg_alpha": {"type": "float", "low": 1e-8, "high": 10.0, "log": True},
        "model__reg_lambda": {"type": "float", "low": 1e-4, "high": 100.0, "log": True},
    },
}

TIME_SERIES_MODEL_TYPES = {
    "arima",
    "arimax",
}

TORCH_MODEL_TYPES = {
    "lstm",
    "gru",
    "lstm_attention",
    "lstm_decomposition",
    "transformer",
    "convlstm",
    "pso_deep_convlstm",
    "dlstm",
    "autoformer",
    "reformer",
    "informer",
    "fedformer",
}


def _resolve_selected_spread(config: TrainConfig) -> str:
    if config.selected_spread_config_path and config.selected_spread_config_path.exists():
        payload = json.loads(config.selected_spread_config_path.read_text(encoding="utf-8"))
        return str(payload.get("selected_spread", config.selected_spread))
    return config.selected_spread


def _prepare_training_frames(config: TrainConfig) -> tuple[dict[int, pd.DataFrame], list[str], str]:
    selected_spread = _resolve_selected_spread(config)

    df_raw = load_dataset(config.dataset_path, expected_bar_minutes=config.expected_bar_minutes)
    df_raw = select_contract_panel(
        df_raw,
        policy=config.contract_policy,
        expected_bar_minutes=config.expected_bar_minutes,
    )
    spreads = build_candidate_spreads(df_raw)
    if selected_spread not in spreads.columns:
        raise ValueError(f"Selected spread not found: {selected_spread}")

    df = pd.concat([df_raw, spreads], axis=1)
    df = add_target_columns(df, spread_col=selected_spread, horizons=config.horizons)
    df_features, feature_cols = add_feature_columns(
        df,
        spread_col=selected_spread,
        feature_cfg=config.features,
        expected_bar_minutes=config.expected_bar_minutes,
    )

    frames_by_horizon = {
        int(h): modeling_frame_for_horizon(df_features, feature_cols=feature_cols, horizon=int(h), dropna=True)
        for h in config.horizons
    }
    return frames_by_horizon, feature_cols, selected_spread


def _objective_value(metric_name: str, metrics: dict[str, float]) -> float:
    if metric_name not in metrics:
        raise KeyError(f"Metric not found for Optuna objective: {metric_name}")
    return float(metrics[metric_name])


def _model_params_without_tuning_metadata(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k != "optuna_space"}


def _optuna_search_space(model_name: str, base_params: dict[str, Any], optuna_cfg: dict[str, Any]) -> dict[str, Any]:
    configured_space = optuna_cfg.get("space") or base_params.get("optuna_space")
    if configured_space:
        return dict(configured_space)
    return dict(DEFAULT_OPTUNA_SPACES.get(model_name, {}))


def _suggest_optuna_param(trial: Any, name: str, spec: Any) -> Any:
    if not isinstance(spec, dict):
        return trial.suggest_categorical(name, list(spec))

    stype = str(spec.get("type", "categorical"))
    if stype == "float":
        kwargs: dict[str, Any] = {"log": bool(spec.get("log", False))}
        if "step" in spec and not kwargs["log"]:
            kwargs["step"] = float(spec["step"])
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), **kwargs)
    if stype == "int":
        kwargs = {"log": bool(spec.get("log", False))}
        if "step" in spec and not kwargs["log"]:
            kwargs["step"] = int(spec["step"])
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), **kwargs)
    if stype == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))

    raise ValueError(f"Unsupported Optuna parameter type for {name}: {stype}")


def _run_optuna_for_baseline(
    model_name: str,
    base_params: dict[str, Any],
    optuna_cfg: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> dict[str, Any]:
    if optuna is None:
        raise ImportError(
            "Optuna tuning is enabled, but the 'optuna' package is not installed. "
            "Install project dependencies with Optuna support before running this config."
        )

    registry = build_baseline_model_registry()
    if model_name not in registry:
        raise KeyError(f"Model not found in baseline registry: {model_name}")

    space = _optuna_search_space(model_name, base_params, optuna_cfg)
    if not space:
        raise ValueError(
            f"Optuna is enabled for {model_name}, but no search space was provided and "
            "no default search space is available for this model type"
        )

    def suggest(trial: optuna.Trial) -> dict[str, Any]:
        return {key: _suggest_optuna_param(trial, key, spec) for key, spec in space.items()}

    metric_name = str(optuna_cfg.get("metric", "valid_rmse"))
    direction = str(optuna_cfg.get("direction", "minimize"))

    def objective(trial: optuna.Trial) -> float:
        model = registry[model_name]
        tuned_params = _model_params_without_tuning_metadata(base_params)
        tuned_params.update(suggest(trial))
        model = apply_model_params(model, tuned_params)
        fitted = model.fit(X_train, y_train)
        valid_pred = fitted.predict(X_valid)
        metrics = {f"valid_{k}": v for k, v in regression_metrics(y_valid, valid_pred).items()}
        return _objective_value(metric_name, metrics)

    study = optuna.create_study(direction=direction)
    study.optimize(
        objective,
        n_trials=int(optuna_cfg.get("n_trials", 20)),
        timeout=optuna_cfg.get("timeout_seconds"),
    )

    best_params = _model_params_without_tuning_metadata(base_params)
    best_params.update(study.best_params)
    return {
        "best_params": best_params,
        "best_value": float(study.best_value),
        "best_trial": int(study.best_trial.number),
        "trials": [
            {
                "trial": int(t.number),
                "value": float(t.value) if t.value is not None else np.nan,
                "params": t.params,
                "state": str(t.state),
            }
            for t in study.trials
        ],
    }


def _as_int_tuple(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    raise TypeError(f"Expected a list/tuple parameter, got {type(value)!r}")


def _select_arimax_exog_columns(params: dict[str, Any], feature_cols: list[str]) -> list[str]:
    configured = params.get("exog_columns")
    if configured is None:
        return list(feature_cols)
    selected = [str(col) for col in configured]
    missing = sorted(set(selected) - set(feature_cols))
    if missing:
        raise ValueError(f"ARIMAX exog_columns are not present in feature columns: {missing}")
    return selected


def _prepare_arimax_exog(
    X: pd.DataFrame,
    train_idx: np.ndarray,
    forecast_start: int,
    forecast_end: int,
    *,
    scale_exog: bool,
) -> tuple[np.ndarray, np.ndarray]:
    train_raw = X.iloc[train_idx].replace([np.inf, -np.inf], np.nan)
    forecast_raw = X.iloc[forecast_start : forecast_end + 1].replace([np.inf, -np.inf], np.nan)

    imputer = SimpleImputer(strategy="median")
    train_exog = imputer.fit_transform(train_raw)
    forecast_exog = imputer.transform(forecast_raw)

    if scale_exog:
        scaler = StandardScaler()
        train_exog = scaler.fit_transform(train_exog)
        forecast_exog = scaler.transform(forecast_exog)

    return train_exog, forecast_exog


def _fit_arima_model(
    *,
    endog: np.ndarray,
    exog: np.ndarray | None,
    order: tuple[int, ...],
    seasonal_order: tuple[int, ...],
    trend: str | None,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
) -> Any:
    model = ARIMA(
        endog=endog,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        enforce_stationarity=enforce_stationarity,
        enforce_invertibility=enforce_invertibility,
    )
    return model.fit()


def _auto_order_values(auto_cfg: dict[str, Any], key: str, default: list[int]) -> list[int]:
    raw = auto_cfg.get(key, default)
    if raw is None:
        raw = default
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    values = [int(value) for value in raw]
    if not values:
        raise ValueError(f"ARIMA auto_order.{key} must contain at least one value")
    return values


def _candidate_arima_orders(auto_cfg: dict[str, Any]) -> list[tuple[int, int, int]]:
    p_values = _auto_order_values(auto_cfg, "p_values", [0, 1, 2])
    d_values = _auto_order_values(auto_cfg, "d_values", [0])
    q_values = _auto_order_values(auto_cfg, "q_values", [0, 1, 2])
    return [(p, d, q) for p in p_values for d in d_values for q in q_values]


def _fit_arima_with_optional_auto_order(
    *,
    params: dict[str, Any],
    endog: np.ndarray,
    exog: np.ndarray | None,
    order: tuple[int, ...],
    seasonal_order: tuple[int, ...],
    trend: str | None,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
) -> tuple[tuple[int, ...], Any, dict[str, Any]]:
    auto_cfg_raw = params.get("auto_order") or {}
    if not isinstance(auto_cfg_raw, dict):
        raise TypeError("ARIMA auto_order must be a mapping when provided")

    if not bool(auto_cfg_raw.get("enabled", False)):
        fitted = _fit_arima_model(
            endog=endog,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=enforce_stationarity,
            enforce_invertibility=enforce_invertibility,
        )
        return order, fitted, {
            "auto_order_enabled": False,
            "auto_order_criterion": None,
            "auto_order_trials": 0,
            "auto_order_successful_trials": 0,
            "auto_order_failed_trials": 0,
            "auto_order_best_value": np.nan,
        }

    criterion = str(auto_cfg_raw.get("criterion", "bic")).lower()
    if criterion not in {"aic", "bic"}:
        raise ValueError("ARIMA auto_order.criterion must be either 'aic' or 'bic'")

    best_order: tuple[int, ...] | None = None
    best_fitted: Any | None = None
    best_value = np.inf
    successful_trials = 0
    failed_trials = 0
    last_error: Exception | None = None
    candidates = _candidate_arima_orders(auto_cfg_raw)

    for candidate_order in candidates:
        try:
            fitted = _fit_arima_model(
                endog=endog,
                exog=exog,
                order=candidate_order,
                seasonal_order=seasonal_order,
                trend=trend,
                enforce_stationarity=enforce_stationarity,
                enforce_invertibility=enforce_invertibility,
            )
        except Exception as exc:  # pragma: no cover - depends on statsmodels optimizer edge cases
            failed_trials += 1
            last_error = exc
            continue

        value = float(getattr(fitted, criterion))
        if not np.isfinite(value):
            failed_trials += 1
            continue
        successful_trials += 1
        if value < best_value:
            best_value = value
            best_order = candidate_order
            best_fitted = fitted

    if best_order is None or best_fitted is None:
        message = "ARIMA auto_order search failed: no candidate order produced a finite criterion value"
        if last_error is not None:
            message = f"{message}. Last statsmodels error: {last_error}"
        raise ValueError(message)

    return best_order, best_fitted, {
        "auto_order_enabled": True,
        "auto_order_criterion": criterion,
        "auto_order_trials": len(candidates),
        "auto_order_successful_trials": successful_trials,
        "auto_order_failed_trials": failed_trials,
        "auto_order_best_value": float(best_value),
    }


def _run_arima_like_model(
    *,
    model_type: str,
    model_name: str,
    params: dict[str, Any],
    frame: pd.DataFrame,
    feature_cols: list[str],
    split: Any,
    horizon: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    target_col = f"target_delta_h{horizon}"
    y = frame[target_col].astype(float).reset_index(drop=True)
    train_idx = np.asarray(split.train_idx, dtype=int)
    valid_idx = np.asarray(split.valid_idx, dtype=int)
    test_idx = np.asarray(split.test_idx, dtype=int)

    if len(train_idx) == 0:
        raise ValueError(f"{model_type} requires a non-empty train split")

    max_train_rows = params.get("max_train_rows")
    if max_train_rows is not None and int(max_train_rows) > 0 and len(train_idx) > int(max_train_rows):
        train_idx = train_idx[-int(max_train_rows) :]

    oos_idx = np.sort(np.concatenate([valid_idx, test_idx]))
    if len(oos_idx) == 0:
        raise ValueError(f"{model_type} requires at least one validation or test row")

    train_end = int(train_idx[-1])
    forecast_end = int(oos_idx[-1])
    forecast_start = train_end + 1
    steps = forecast_end - train_end
    if steps <= 0:
        raise ValueError(f"{model_type} expects validation/test rows after the train split")

    order = _as_int_tuple(params.get("order"), (1, 0, 1))
    seasonal_order = _as_int_tuple(params.get("seasonal_order"), (0, 0, 0, 0))
    trend = params.get("trend", "n")
    enforce_stationarity = bool(params.get("enforce_stationarity", True))
    enforce_invertibility = bool(params.get("enforce_invertibility", True))

    exog_train = None
    exog_forecast = None
    exog_columns: list[str] = []
    if model_type == "arimax":
        exog_columns = _select_arimax_exog_columns(params, feature_cols)
        X = frame[exog_columns].reset_index(drop=True)
        exog_train, exog_forecast = _prepare_arimax_exog(
            X,
            train_idx,
            forecast_start,
            forecast_end,
            scale_exog=bool(params.get("scale_exog", True)),
        )

    endog_train = y.iloc[train_idx].to_numpy(dtype=float)
    order, fitted, auto_order_info = _fit_arima_with_optional_auto_order(
        params=params,
        endog=endog_train,
        exog=exog_train,
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        enforce_stationarity=enforce_stationarity,
        enforce_invertibility=enforce_invertibility,
    )
    forecast = np.asarray(fitted.forecast(steps=steps, exog=exog_forecast), dtype=float)
    position_to_prediction = {
        original_idx: forecast[original_idx - forecast_start]
        for original_idx in range(forecast_start, forecast_end + 1)
    }

    def predictions_for(indices: np.ndarray) -> np.ndarray:
        return np.asarray([position_to_prediction[int(idx)] for idx in indices], dtype=float)

    has_valid = len(valid_idx) > 0
    valid_pred = predictions_for(valid_idx) if has_valid else np.array([], dtype=float)
    test_pred = predictions_for(test_idx)
    valid_metrics = regression_metrics(y.iloc[valid_idx], valid_pred) if has_valid else empty_regression_metrics()
    test_metrics = regression_metrics(y.iloc[test_idx], test_pred)

    result_row: dict[str, Any] = {
        "horizon": horizon,
        "experiment_name": model_name,
        "model_type": model_type,
        "train_rows": len(train_idx),
        "valid_rows": len(valid_idx),
        "test_rows": len(test_idx),
        "feature_count": len(exog_columns) if model_type == "arimax" else 0,
        "params": params,
        "arima_order": order,
        "seasonal_order": seasonal_order,
        "trend": trend,
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
    }
    result_row.update(auto_order_info)
    row_exog_columns = exog_columns if model_type == "arimax" else []
    result_row["exog_columns"] = row_exog_columns
    result_row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
    result_row.update({f"test_{k}": v for k, v in test_metrics.items()})

    prediction_frames: list[pd.DataFrame] = []
    if has_valid:
        prediction_frames.append(
            pd.DataFrame(
                {
                    "datetime": frame.iloc[valid_idx]["datetime"].to_numpy(),
                    "contract_symbol": frame.iloc[valid_idx]["contract_symbol"].to_numpy(),
                    "y_true": y.iloc[valid_idx].to_numpy(),
                    "y_pred": valid_pred,
                    "horizon": horizon,
                    "experiment_name": model_name,
                    "model_type": model_type,
                    "split": "valid",
                }
            )
        )
    prediction_frames.append(
        pd.DataFrame(
            {
                "datetime": frame.iloc[test_idx]["datetime"].to_numpy(),
                "contract_symbol": frame.iloc[test_idx]["contract_symbol"].to_numpy(),
                "y_true": y.iloc[test_idx].to_numpy(),
                "y_pred": test_pred,
                "horizon": horizon,
                "experiment_name": model_name,
                "model_type": model_type,
                "split": "test",
            }
        )
    )

    return result_row, pd.concat(prediction_frames, ignore_index=True)


def run_training(config: TrainConfig, store: ArtifactStore) -> dict[str, Any]:
    logger = get_logger(__name__)
    frames_by_horizon, feature_cols, selected_spread = _prepare_training_frames(config)

    split_purge = config.split.purge_bars if config.split.purge_bars is not None else max(config.horizons)

    baseline_registry = build_baseline_model_registry()
    baseline_results_rows: list[dict[str, Any]] = []
    baseline_predictions_parts: list[pd.DataFrame] = []
    optuna_trials_rows: list[dict[str, Any]] = []

    torch_experiments: list[dict[str, Any]] = []

    for model_cfg in config.models:
        if not model_cfg.enabled:
            continue
        if model_cfg.model_type in TORCH_MODEL_TYPES:
            exp = {"experiment_name": model_cfg.name, "model_type": model_cfg.model_type}
            exp.update(model_cfg.params)
            torch_experiments.append(exp)
            continue

        if model_cfg.model_type in TIME_SERIES_MODEL_TYPES:
            for horizon, frame in frames_by_horizon.items():
                split = make_time_split(
                    frame,
                    split_config=config.split,
                    purge_bars=split_purge,
                )
                row, predictions = _run_arima_like_model(
                    model_type=model_cfg.model_type,
                    model_name=model_cfg.name,
                    params=dict(model_cfg.params),
                    frame=frame,
                    feature_cols=feature_cols,
                    split=split,
                    horizon=horizon,
                )
                baseline_results_rows.append(row)
                if config.save_predictions:
                    baseline_predictions_parts.append(predictions)
            continue

        if model_cfg.model_type not in BASELINE_MODEL_TYPES:
            logger.warning("train.skip_model", name=model_cfg.name, model_type=model_cfg.model_type)
            continue

        if model_cfg.model_type not in baseline_registry:
            logger.warning("train.missing_model_dependency", model_type=model_cfg.model_type)
            continue

        for horizon, frame in frames_by_horizon.items():
            split = make_time_split(
                frame,
                split_config=config.split,
                purge_bars=split_purge,
            )

            target_col = f"target_delta_h{horizon}"
            X = frame[feature_cols].replace([np.inf, -np.inf], np.nan)
            y = frame[target_col].astype(float)

            X_train, y_train = X.iloc[split.train_idx], y.iloc[split.train_idx]
            X_valid, y_valid = X.iloc[split.valid_idx], y.iloc[split.valid_idx]
            X_test, y_test = X.iloc[split.test_idx], y.iloc[split.test_idx]
            has_valid = len(X_valid) > 0

            final_params = _model_params_without_tuning_metadata(dict(model_cfg.params))
            optuna_summary: dict[str, Any] = {
                "optuna_enabled": False,
                "optuna_best_value": np.nan,
                "optuna_best_trial": np.nan,
            }
            if model_cfg.optuna.enabled:
                if not has_valid:
                    raise ValueError(
                        f"Optuna tuning for model {model_cfg.name} requires a non-empty validation split"
                    )
                opt_result = _run_optuna_for_baseline(
                    model_name=model_cfg.model_type,
                    base_params=dict(model_cfg.params),
                    optuna_cfg=model_cfg.optuna.model_dump(),
                    X_train=X_train,
                    y_train=y_train,
                    X_valid=X_valid,
                    y_valid=y_valid,
                )
                final_params = opt_result["best_params"]
                optuna_summary = {
                    "optuna_enabled": True,
                    "optuna_best_value": opt_result["best_value"],
                    "optuna_best_trial": opt_result["best_trial"],
                }
                for trial in opt_result["trials"]:
                    optuna_trials_rows.append(
                        {
                            "model_name": model_cfg.name,
                            "model_type": model_cfg.model_type,
                            "horizon": horizon,
                            **trial,
                        }
                    )

            model = apply_model_params(baseline_registry[model_cfg.model_type], final_params)
            fitted = model.fit(X_train, y_train)
            test_pred = fitted.predict(X_test)
            if has_valid:
                valid_pred = fitted.predict(X_valid)
                valid_metrics = regression_metrics(y_valid, valid_pred)
            else:
                valid_pred = np.array([], dtype=float)
                valid_metrics = empty_regression_metrics()

            test_metrics = regression_metrics(y_test, test_pred)
            row = {
                "horizon": horizon,
                "experiment_name": model_cfg.name,
                "model_type": model_cfg.model_type,
                "train_rows": len(X_train),
                "valid_rows": len(X_valid),
                "test_rows": len(X_test),
                "feature_count": len(feature_cols),
                "params": final_params,
            }
            row.update(optuna_summary)
            row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
            row.update({f"test_{k}": v for k, v in test_metrics.items()})
            baseline_results_rows.append(row)

            if config.save_predictions:
                test_df = pd.DataFrame(
                    {
                        "datetime": frame.iloc[split.test_idx]["datetime"].to_numpy(),
                        "contract_symbol": frame.iloc[split.test_idx]["contract_symbol"].to_numpy(),
                        "y_true": y_test.to_numpy(),
                        "y_pred": test_pred,
                        "horizon": horizon,
                        "experiment_name": model_cfg.name,
                        "model_type": model_cfg.model_type,
                        "split": "test",
                    }
                )
                baseline_predictions_parts.append(test_df)
                if has_valid:
                    valid_df = pd.DataFrame(
                        {
                            "datetime": frame.iloc[split.valid_idx]["datetime"].to_numpy(),
                            "contract_symbol": frame.iloc[split.valid_idx]["contract_symbol"].to_numpy(),
                            "y_true": y_valid.to_numpy(),
                            "y_pred": valid_pred,
                            "horizon": horizon,
                            "experiment_name": model_cfg.name,
                            "model_type": model_cfg.model_type,
                            "split": "valid",
                        }
                    )
                    baseline_predictions_parts.append(valid_df)

    baseline_results = pd.DataFrame(baseline_results_rows)
    baseline_predictions = pd.concat(baseline_predictions_parts, ignore_index=True) if baseline_predictions_parts else pd.DataFrame()

    if not baseline_results.empty:
        baseline_results = baseline_results.sort_values(["horizon", "valid_rmse", "test_rmse"]).reset_index(drop=True)
        store.save_table(baseline_results, "baseline_results.csv")
    if not baseline_predictions.empty:
        store.save_table(baseline_predictions, "baseline_predictions.csv")
    if optuna_trials_rows:
        store.save_table(pd.DataFrame(optuna_trials_rows), "optuna_trials.csv")

    torch_results = pd.DataFrame()
    torch_predictions = pd.DataFrame()
    torch_splits = pd.DataFrame()
    torch_histories = pd.DataFrame()

    if torch_experiments:
        device = auto_select_device("auto")
        torch_base_config = {
            "device": "auto",
            "seed": 42,
            "split_config": config.split.model_dump(mode="python"),
            "purge_bars": split_purge,
            "num_workers": 0,
            "mixed_precision": True,
            "optimizer": "adamw",
            "scheduler": "plateau",
            "scheduler_factor": 0.5,
            "scheduler_patience": 2,
            "scheduler_min_lr": 1e-6,
            "loss": "mse",
            "clip_grad_norm": 1.0,
            "early_stopping_min_delta": 0.0,
            "sequence_dataset_mode": "lazy",
            "target_scaling": "standard",
        }

        torch_results, torch_predictions, torch_splits, histories = run_experiment_suite(
            frames_by_horizon=frames_by_horizon,
            feature_cols=feature_cols,
            horizons=config.horizons,
            experiments=torch_experiments,
            base_config=torch_base_config,
            device=device,
        )

        history_frames: list[pd.DataFrame] = []
        for key, history in histories.items():
            tmp = history.copy()
            tmp["experiment_key"] = key
            history_frames.append(tmp)
        if history_frames:
            torch_histories = pd.concat(history_frames, ignore_index=True)

        if not torch_results.empty:
            store.save_table(torch_results, "torch_results.csv")
        if not torch_predictions.empty:
            store.save_table(torch_predictions, "torch_predictions.csv")
        if not torch_splits.empty:
            store.save_table(torch_splits, "torch_split_metadata.csv")
        if not torch_histories.empty:
            store.save_table(torch_histories, "torch_histories.csv")

    return {
        "selected_spread": selected_spread,
        "feature_count": len(feature_cols),
        "feature_cols": feature_cols,
        "baseline_rows": int(len(baseline_results)),
        "torch_rows": int(len(torch_results)),
    }
