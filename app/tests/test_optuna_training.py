from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spread_ml.config.models import TrainConfig
from spread_ml.core.artifacts import ArtifactStore
from spread_ml.training.runner import run_training


def test_training_pipeline_tunes_boosting_with_default_optuna_space(tmp_path: Path) -> None:
    pytest.importorskip("optuna")

    datetimes = pd.date_range("2025-01-01T00:00:00Z", periods=90, freq="1min")
    t = np.arange(len(datetimes), dtype=float)
    perp_close = 100.0 + 0.03 * t + np.sin(t / 6.0)
    qtr_close = perp_close - 0.4 - 0.03 * np.cos(t / 8.0)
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
                    "end": "2025-01-01T00:45:00Z",
                },
                "valid": {
                    "start": "2025-01-01T00:46:00Z",
                    "end": "2025-01-01T01:00:00Z",
                },
                "test": {
                    "start": "2025-01-01T01:01:00Z",
                    "end": "2025-01-01T01:20:00Z",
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
                    "name": "hist_gbrt_optuna_smoke",
                    "model_type": "hist_gbrt",
                    "params": {},
                    "optuna": {
                        "enabled": True,
                        "n_trials": 2,
                        "metric": "valid_rmse",
                        "direction": "minimize",
                    },
                }
            ],
        }
    )
    store = ArtifactStore(config.artifacts_root, stage="train", run_id="optuna_test")

    result = run_training(config, store)
    baseline_results = pd.read_csv(store.paths.tables / "baseline_results.csv")
    optuna_trials = pd.read_csv(store.paths.tables / "optuna_trials.csv")

    assert result["baseline_rows"] == 1
    assert len(optuna_trials) == 2

    row = baseline_results.iloc[0]
    params_text = str(row["params"])
    assert bool(row["optuna_enabled"])
    assert int(row["optuna_best_trial"]) in {0, 1}
    assert "model__learning_rate" in params_text
    assert "model__max_iter" in params_text
    assert "optuna_space" not in params_text
