from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from spread_ml.training.torch_sequence import run_sequence_experiment


def test_sequence_experiment_runs_without_validation_split() -> None:
    datetimes = pd.date_range("2025-01-01T00:00:00Z", periods=48, freq="1min")
    t = np.arange(len(datetimes), dtype=np.float32)
    frame = pd.DataFrame(
        {
            "datetime": datetimes,
            "contract_symbol": "BTCUSDT_250328",
            "feature_a": np.sin(t / 5.0),
            "feature_b": np.cos(t / 7.0),
            "target_delta_h1": 0.001 * np.sin((t + 1.0) / 6.0),
        }
    )

    artifact = run_sequence_experiment(
        frame=frame,
        feature_cols=["feature_a", "feature_b"],
        horizon=1,
        config={
            "experiment_name": "lstm_no_valid_smoke",
            "model_type": "lstm",
            "split_config": {
                "train": {
                    "start": "2025-01-01T00:00:00Z",
                    "end": "2025-01-01T00:29:00Z",
                },
                "test": {
                    "start": "2025-01-01T00:34:00Z",
                    "end": "2025-01-01T00:47:00Z",
                },
                "purge_bars": 1,
            },
            "lookback": 4,
            "hidden_size": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "dense_hidden": 8,
            "batch_size": 8,
            "lr": 0.001,
            "optimizer": "adam",
            "scheduler": "none",
            "loss": "mse",
            "target_scaling": "none",
            "sequence_dataset_mode": "lazy",
            "max_epochs": 2,
            "patience": 1,
            "early_stopping": True,
            "mixed_precision": False,
            "seed": 42,
            "num_workers": 0,
        },
        device=torch.device("cpu"),
    )

    assert artifact.valid_predictions.empty
    assert not artifact.test_predictions.empty
    assert len(artifact.history) == 2
    assert artifact.result_row["valid_sequences"] == 0
    assert artifact.result_row["early_stopping_enabled"] is False
    assert artifact.result_row["best_epoch"] == 2
    assert np.isnan(float(artifact.result_row["valid_rmse"]))
