from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spread_ml.config.models import TrainConfig
from spread_ml.core.artifacts import ArtifactStore
from spread_ml.training.runner import run_training


def test_training_pipeline_runs_arima_and_arimax(tmp_path: Path) -> None:
    datetimes = pd.date_range("2025-01-01T00:00:00Z", periods=60, freq="1min")
    t = np.arange(len(datetimes), dtype=float)
    perp_close = 100.0 + 0.05 * t + np.sin(t / 5.0)
    qtr_close = perp_close - 0.5 - 0.05 * np.cos(t / 7.0)
    dataset = pd.DataFrame(
        {
            "datetime": datetimes,
            "contract_symbol": "BTCUSDT_250328",
            "expiry_date": pd.Timestamp("2025-03-28T00:00:00Z"),
            "perp_close": perp_close,
            "qtr_close": qtr_close,
            "index_close": perp_close - 0.1,
            "perp_mark_close": perp_close - 0.02,
            "qtr_mark_close": qtr_close + 0.02,
        }
    )
    dataset_path = tmp_path / "dataset.csv"
    dataset.to_csv(dataset_path, index=False)

    config = TrainConfig.model_validate(
        {
            "artifacts_root": tmp_path / "artifacts",
            "expected_bar_minutes": 1,
            "dataset_path": dataset_path,
            "selected_spread": "log_close_spread",
            "horizons": [1],
            "split": {
                "train": {
                    "start": "2025-01-01T00:05:00Z",
                    "end": "2025-01-01T00:25:00Z",
                },
                "valid": {
                    "start": "2025-01-01T00:26:00Z",
                    "end": "2025-01-01T00:35:00Z",
                },
                "test": {
                    "start": "2025-01-01T00:36:00Z",
                    "end": "2025-01-01T00:45:00Z",
                },
                "purge_bars": 1,
            },
            "contract_policy": {
                "mode": "nearest_expiry",
                "prefer_nonexpired": True,
            },
            "features": {
                "include_groups": ["spread_history"],
                "lags": [1],
                "rolling_windows": [4],
                "spread_change_windows": [1],
                "price_return_windows": [1],
            },
            "models": [
                {
                    "name": "arima_smoke",
                    "model_type": "arima",
                    "params": {
                        "order": [1, 0, 0],
                        "trend": "n",
                        "enforce_stationarity": False,
                        "enforce_invertibility": False,
                        "auto_order": {
                            "enabled": True,
                            "p_values": [0, 1],
                            "d_values": [0],
                            "q_values": [0],
                            "criterion": "aic",
                        },
                    },
                },
                {
                    "name": "arimax_smoke",
                    "model_type": "arimax",
                    "params": {
                        "order": [1, 0, 0],
                        "trend": "n",
                        "enforce_stationarity": False,
                        "enforce_invertibility": False,
                        "exog_columns": [
                            "spread_level",
                            "spread_change_1",
                            "log_close_spread_lag_1",
                        ],
                    },
                },
            ],
        }
    )
    store = ArtifactStore(config.artifacts_root, stage="train", run_id="arima_test")

    result = run_training(config, store)
    baseline_results = pd.read_csv(store.paths.tables / "baseline_results.csv")
    predictions = pd.read_csv(store.paths.tables / "baseline_predictions.csv")

    assert result["baseline_rows"] == 2
    assert set(baseline_results["model_type"]) == {"arima", "arimax"}
    assert set(predictions["model_type"]) == {"arima", "arimax"}
    assert {"valid", "test"}.issubset(set(predictions["split"]))

    arima_row = baseline_results.loc[baseline_results["experiment_name"] == "arima_smoke"].iloc[0]
    assert bool(arima_row["auto_order_enabled"])
    assert arima_row["auto_order_criterion"] == "aic"
    assert int(arima_row["auto_order_trials"]) == 2
    assert pd.notna(arima_row["arima_order"])
