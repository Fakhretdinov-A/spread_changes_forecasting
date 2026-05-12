from __future__ import annotations

import numpy as np
import pandas as pd

from spread_ml.config.models import FeatureConfig
from spread_ml.domain.preprocessing import add_feature_columns, add_target_columns


def _base_frame() -> pd.DataFrame:
    n = 20
    dt = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "datetime": dt,
            "contract_symbol": "BTCUSDT_250328",
            "expiry_date": pd.Timestamp("2025-03-28", tz="UTC"),
            "is_roll_bar": 0,
            "perp_close": np.arange(n, dtype=float) + 100.0,
            "qtr_close": np.arange(n, dtype=float) + 99.5,
            "index_close": np.arange(n, dtype=float) + 99.8,
            "perp_open": np.arange(n, dtype=float) + 99.7,
            "perp_high": np.arange(n, dtype=float) + 100.8,
            "perp_low": np.arange(n, dtype=float) + 99.3,
            "qtr_open": np.arange(n, dtype=float) + 99.2,
            "qtr_high": np.arange(n, dtype=float) + 100.1,
            "qtr_low": np.arange(n, dtype=float) + 98.9,
            "index_open": np.arange(n, dtype=float) + 99.6,
            "index_high": np.arange(n, dtype=float) + 100.3,
            "index_low": np.arange(n, dtype=float) + 99.1,
            "perp_mark_close": np.arange(n, dtype=float) + 100.1,
            "qtr_mark_close": np.arange(n, dtype=float) + 99.6,
            "perp_volume": np.arange(n, dtype=float) + 10.0,
            "qtr_volume": np.arange(n, dtype=float) + 8.0,
            "perp_number_of_trades": np.arange(n, dtype=float) + 3.0,
            "qtr_number_of_trades": np.arange(n, dtype=float) + 2.0,
            "funding_rate": np.linspace(0.0, 0.01, n),
            "ttm_days": np.linspace(200, 180, n),
            "minutes_since_prev_bar": [np.nan] + [15.0] * (n - 1),
            "is_after_gap": [0] * n,
        }
    )
    df["log_close_spread"] = np.log(df["perp_close"]) - np.log(df["qtr_close"])
    return df


def test_target_generation_uses_future_minus_present() -> None:
    df = _base_frame()
    out = add_target_columns(df, spread_col="log_close_spread", horizons=[1])
    expected = out["log_close_spread"].shift(-1) - out["log_close_spread"]
    assert np.allclose(out["target_delta_h1"].to_numpy(), expected.to_numpy(), equal_nan=True)


def test_feature_generation_respects_groups() -> None:
    df = _base_frame()
    cfg = FeatureConfig(include_groups=["spread_history", "regime_technical_flags"], lags=[1, 2])
    out, cols = add_feature_columns(df, spread_col="log_close_spread", feature_cfg=cfg, expected_bar_minutes=15)

    assert "spread_level" in cols
    assert "log_close_spread_lag_1" in cols
    assert "minutes_since_prev_bar" in cols
    assert "perp_ret_1" not in cols
    assert out["minutes_since_prev_bar"].iloc[0] == 15.0


def test_ohlc_structure_features_generated() -> None:
    df = _base_frame()
    cfg = FeatureConfig(include_groups=["price_ohlc_structure"], price_return_windows=[1, 4])
    _, cols = add_feature_columns(df, spread_col="log_close_spread", feature_cfg=cfg, expected_bar_minutes=15)

    assert "perp_oc_logret" in cols
    assert "qtr_upper_wick_norm" in cols
    assert "index_hl_logrange" in cols
    assert "perp_open_ret_1" in cols
    assert "qtr_high_ret_4" in cols
    assert "open_spread_vs_qtr" in cols
    assert "oc_logret_spread_perp_minus_qtr" in cols
