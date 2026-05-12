from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from spread_ml.config.models import (
    ContractPolicyConfig,
    FeatureConfig,
    SplitConfig,
    TimeRangeConfig,
)

DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 10)


@dataclass(frozen=True)
class TimeSplit:
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray
    metadata: dict[str, float | int]


def load_dataset(csv_path: Path, expected_bar_minutes: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    if "datetime" not in df.columns:
        raise ValueError("Dataset must contain datetime column")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    if "expiry_date" in df.columns:
        df["expiry_date"] = pd.to_datetime(df["expiry_date"], utc=True)
        df["ttm_days"] = (df["expiry_date"] - df["datetime"]).dt.total_seconds() / 86400.0
    elif "ttm_days" not in df.columns:
        df["ttm_days"] = np.nan

    df = df.sort_values("datetime").reset_index(drop=True)
    minutes_since_prev = df["datetime"].diff().dt.total_seconds().div(60.0)
    df["minutes_since_prev_bar"] = minutes_since_prev
    df["is_after_gap"] = (minutes_since_prev > expected_bar_minutes).astype(int)
    if "is_roll_bar" in df.columns:
        df["is_roll_bar"] = df["is_roll_bar"].fillna(0).astype(int)
    else:
        df["is_roll_bar"] = 0
    return df


def select_contract_panel(
    df: pd.DataFrame,
    policy: ContractPolicyConfig,
    expected_bar_minutes: float | None = None,
) -> pd.DataFrame:
    if policy.mode == "all":
        return df.sort_values(["datetime", "contract_symbol"]).reset_index(drop=True)

    if "datetime" not in df.columns:
        raise ValueError("Dataset must contain datetime column for contract selection")
    if "contract_symbol" not in df.columns:
        raise ValueError("Dataset must contain contract_symbol column for contract selection")
    if "expiry_date" not in df.columns:
        raise ValueError("Dataset must contain expiry_date column for contract selection")

    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], utc=True)
    out["expiry_date"] = pd.to_datetime(out["expiry_date"], utc=True)

    if "ttm_days" not in out.columns:
        out["ttm_days"] = (out["expiry_date"] - out["datetime"]).dt.total_seconds() / 86400.0
    elif policy.prefer_nonexpired:
        out["ttm_days"] = out["ttm_days"].fillna(
            (out["expiry_date"] - out["datetime"]).dt.total_seconds() / 86400.0
        )

    # Prefer active contracts (ttm >= 0) when available at a timestamp.
    if policy.prefer_nonexpired and "ttm_days" in out.columns:
        out["is_nonexpired"] = (out["ttm_days"] >= 0).astype(int)
    else:
        out["is_nonexpired"] = 1

    if policy.mode == "latest_available":
        sort_cols = ["datetime", "is_nonexpired", "expiry_date", "contract_symbol"]
        ascending = [True, False, False, False]
    elif policy.mode == "nearest_expiry":
        sort_cols = ["datetime", "is_nonexpired", "expiry_date", "contract_symbol"]
        ascending = [True, False, True, True]
    else:
        raise ValueError(f"Unsupported contract policy mode: {policy.mode}")

    out = out.sort_values(sort_cols, ascending=ascending)
    out = out.drop_duplicates(subset=["datetime"], keep="first")
    out = out.drop(columns=["is_nonexpired"]).sort_values("datetime").reset_index(drop=True)

    out["minutes_since_prev_bar"] = out["datetime"].diff().dt.total_seconds().div(60.0)
    if expected_bar_minutes is not None:
        out["is_after_gap"] = (out["minutes_since_prev_bar"] > float(expected_bar_minutes)).astype(int)
    out["is_roll_bar"] = (out["contract_symbol"] != out["contract_symbol"].shift(1)).astype(int)
    if len(out):
        out.loc[0, "is_roll_bar"] = 0
    return out


def continuity_report(df: pd.DataFrame, expected_minutes: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = df["datetime"].sort_values().reset_index(drop=True)
    delta = timestamps.diff()
    expected = pd.Timedelta(minutes=float(expected_minutes))

    summary = pd.DataFrame(
        {
            "metric": [
                "rows",
                "normal_transitions",
                "gaps",
                "duplicates",
                "backward",
                "expected_frequency_minutes",
            ],
            "value": [
                len(timestamps),
                int((delta == expected).sum()),
                int((delta > expected).sum()),
                int((delta == pd.Timedelta(0)).sum()),
                int((delta < pd.Timedelta(0)).sum()),
                float(expected_minutes),
            ],
        }
    )
    gap_idx = delta[delta > expected].index
    gaps = pd.DataFrame(
        {
            "prev_datetime": timestamps.loc[gap_idx - 1].values,
            "next_datetime": timestamps.loc[gap_idx].values,
            "gap_minutes": delta.loc[gap_idx].dt.total_seconds().div(60.0).values,
        }
    )
    return summary, gaps


def build_candidate_spreads(df: pd.DataFrame) -> pd.DataFrame:
    required = ["perp_close", "qtr_close", "index_close", "perp_mark_close", "qtr_mark_close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for spread candidates: {missing}")

    spreads = pd.DataFrame(index=df.index)
    spreads["abs_close_spread"] = df["perp_close"] - df["qtr_close"]
    spreads["log_close_spread"] = np.log(df["perp_close"]) - np.log(df["qtr_close"])
    spreads["basis_vs_index"] = (df["perp_close"] - df["qtr_close"]) / df["index_close"]
    spreads["basis_vs_qtr"] = (df["perp_close"] - df["qtr_close"]) / df["qtr_close"]
    spreads["mark_basis_vs_index"] = (
        (df["perp_mark_close"] - df["qtr_mark_close"]) / df["index_close"]
    )
    spreads["mark_log_spread"] = np.log(df["perp_mark_close"]) - np.log(df["qtr_mark_close"])
    return spreads


def add_target_columns(
    df: pd.DataFrame,
    spread_col: str,
    horizons: Iterable[int],
) -> pd.DataFrame:
    out = df.copy()
    for h in horizons:
        if int(h) <= 0:
            raise ValueError("horizons must be positive")
        out[f"target_delta_h{h}"] = out[spread_col].shift(-int(h)) - out[spread_col]
        out[f"target_sign_h{h}"] = np.sign(out[f"target_delta_h{h}"])
    return out


def _unique_append(feature_cols: list[str], *cols: str) -> None:
    for col in cols:
        if col not in feature_cols:
            feature_cols.append(col)


def add_feature_columns(
    df: pd.DataFrame,
    spread_col: str,
    feature_cfg: FeatureConfig,
    expected_bar_minutes: float,
) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    feature_cols: list[str] = []

    groups = set(feature_cfg.include_groups)

    if "spread_history" in groups:
        out["spread_level"] = out[spread_col]
        _unique_append(feature_cols, "spread_level")

        for win in feature_cfg.spread_change_windows:
            col = f"spread_change_{win}"
            out[col] = out[spread_col].diff(int(win))
            _unique_append(feature_cols, col)

        for lag in feature_cfg.lags:
            col = f"{spread_col}_lag_{lag}"
            out[col] = out[spread_col].shift(int(lag))
            _unique_append(feature_cols, col)

    if "rolling_statistics" in groups:
        for window in feature_cfg.rolling_windows:
            window = int(window)
            mean_col = f"{spread_col}_roll_mean_{window}"
            std_col = f"{spread_col}_roll_std_{window}"
            z_col = f"{spread_col}_zscore_{window}"
            out[mean_col] = out[spread_col].rolling(window).mean()
            out[std_col] = out[spread_col].rolling(window).std()
            out[z_col] = (out[spread_col] - out[mean_col]) / out[std_col].replace(0, np.nan)
            _unique_append(feature_cols, mean_col, std_col, z_col)

    if "price_returns" in groups:
        price_pairs = [
            ("perp_close", "perp"),
            ("qtr_close", "qtr"),
            ("index_close", "index"),
            ("perp_mark_close", "perp_mark"),
            ("qtr_mark_close", "qtr_mark"),
        ]
        for price_col, prefix in price_pairs:
            if price_col not in out.columns:
                continue
            for ret_window in feature_cfg.price_return_windows:
                ret_col = f"{prefix}_ret_{ret_window}"
                out[ret_col] = np.log(out[price_col]).diff(int(ret_window))
                _unique_append(feature_cols, ret_col)

    if "price_ohlc_structure" in groups:
        ohlc_specs = [
            ("perp", "perp_open", "perp_high", "perp_low", "perp_close"),
            ("qtr", "qtr_open", "qtr_high", "qtr_low", "qtr_close"),
            ("index", "index_open", "index_high", "index_low", "index_close"),
        ]
        for prefix, open_col, high_col, low_col, close_col in ohlc_specs:
            if not {open_col, high_col, low_col, close_col}.issubset(out.columns):
                continue

            open_safe = out[open_col].replace(0, np.nan)
            high_safe = out[high_col].replace(0, np.nan)
            low_safe = out[low_col].replace(0, np.nan)
            close_safe = out[close_col].replace(0, np.nan)

            oc_logret_col = f"{prefix}_oc_logret"
            hl_logrange_col = f"{prefix}_hl_logrange"
            body_signed_col = f"{prefix}_body_signed"
            body_abs_col = f"{prefix}_body_abs"
            range_norm_col = f"{prefix}_range_norm"
            upper_wick_col = f"{prefix}_upper_wick_norm"
            lower_wick_col = f"{prefix}_lower_wick_norm"

            out[oc_logret_col] = np.log(close_safe) - np.log(open_safe)
            out[hl_logrange_col] = np.log(high_safe) - np.log(low_safe)
            out[body_signed_col] = (out[close_col] - out[open_col]) / close_safe
            out[body_abs_col] = np.abs(out[close_col] - out[open_col]) / close_safe
            out[range_norm_col] = (out[high_col] - out[low_col]) / close_safe

            upper_base = out[[open_col, close_col]].max(axis=1)
            lower_base = out[[open_col, close_col]].min(axis=1)
            out[upper_wick_col] = (out[high_col] - upper_base) / close_safe
            out[lower_wick_col] = (lower_base - out[low_col]) / close_safe

            _unique_append(
                feature_cols,
                oc_logret_col,
                hl_logrange_col,
                body_signed_col,
                body_abs_col,
                range_norm_col,
                upper_wick_col,
                lower_wick_col,
            )

            for ret_window in feature_cfg.price_return_windows:
                window = int(ret_window)
                open_ret_col = f"{prefix}_open_ret_{window}"
                high_ret_col = f"{prefix}_high_ret_{window}"
                low_ret_col = f"{prefix}_low_ret_{window}"
                out[open_ret_col] = np.log(open_safe).diff(window)
                out[high_ret_col] = np.log(high_safe).diff(window)
                out[low_ret_col] = np.log(low_safe).diff(window)
                _unique_append(feature_cols, open_ret_col, high_ret_col, low_ret_col)

        if {"perp_open", "perp_high", "perp_low", "perp_close", "qtr_open", "qtr_high", "qtr_low", "qtr_close"}.issubset(out.columns):
            qtr_open_safe = out["qtr_open"].replace(0, np.nan)
            qtr_high_safe = out["qtr_high"].replace(0, np.nan)
            qtr_low_safe = out["qtr_low"].replace(0, np.nan)
            qtr_close_safe = out["qtr_close"].replace(0, np.nan)

            out["open_spread_vs_qtr"] = (out["perp_open"] - out["qtr_open"]) / qtr_open_safe
            out["high_spread_vs_qtr"] = (out["perp_high"] - out["qtr_high"]) / qtr_high_safe
            out["low_spread_vs_qtr"] = (out["perp_low"] - out["qtr_low"]) / qtr_low_safe
            out["close_spread_vs_qtr"] = (out["perp_close"] - out["qtr_close"]) / qtr_close_safe
            _unique_append(
                feature_cols,
                "open_spread_vs_qtr",
                "high_spread_vs_qtr",
                "low_spread_vs_qtr",
                "close_spread_vs_qtr",
            )

            if {"perp_oc_logret", "qtr_oc_logret"}.issubset(out.columns):
                out["oc_logret_spread_perp_minus_qtr"] = out["perp_oc_logret"] - out["qtr_oc_logret"]
                _unique_append(feature_cols, "oc_logret_spread_perp_minus_qtr")
            if {"perp_hl_logrange", "qtr_hl_logrange"}.issubset(out.columns):
                out["hl_logrange_spread_perp_minus_qtr"] = out["perp_hl_logrange"] - out["qtr_hl_logrange"]
                _unique_append(feature_cols, "hl_logrange_spread_perp_minus_qtr")

    if "volume_trade_activity" in groups:
        volume_cols = [
            ("perp_volume", "perp_volume"),
            ("qtr_volume", "qtr_volume"),
            ("perp_number_of_trades", "perp_trades"),
            ("qtr_number_of_trades", "qtr_trades"),
        ]
        for src, prefix in volume_cols:
            if src not in out.columns:
                continue
            level_col = f"log_{prefix}"
            change_col = f"{prefix}_pct_change_1"
            out[level_col] = np.log1p(out[src])
            out[change_col] = out[src].pct_change()
            _unique_append(feature_cols, level_col, change_col)

        if {"perp_volume", "qtr_volume"}.issubset(out.columns):
            out["volume_ratio_perp_to_qtr"] = out["perp_volume"] / out["qtr_volume"].replace(0, np.nan)
            _unique_append(feature_cols, "volume_ratio_perp_to_qtr")
        if {"perp_number_of_trades", "qtr_number_of_trades"}.issubset(out.columns):
            out["trade_ratio_perp_to_qtr"] = (
                out["perp_number_of_trades"] / out["qtr_number_of_trades"].replace(0, np.nan)
            )
            _unique_append(feature_cols, "trade_ratio_perp_to_qtr")

    if "derivatives_funding_maturity" in groups:
        if "funding_rate" in out.columns:
            out["funding_rate_lag_1"] = out["funding_rate"].shift(1)
            out["funding_rate_change_1"] = out["funding_rate"].diff(1)
            _unique_append(feature_cols, "funding_rate_lag_1", "funding_rate_change_1")
        if "ttm_days" in out.columns:
            out["ttm_days_sq"] = out["ttm_days"] ** 2
            _unique_append(feature_cols, "ttm_days", "ttm_days_sq")

    if "regime_technical_flags" in groups:
        out["minutes_since_prev_bar"] = out["minutes_since_prev_bar"].fillna(float(expected_bar_minutes))
        _unique_append(feature_cols, "minutes_since_prev_bar", "is_after_gap", "is_roll_bar")

    return out, feature_cols


def empty_regression_metrics() -> dict[str, float]:
    return {
        "rmse": np.nan,
        "mae": np.nan,
        "r2": np.nan,
        "directional_accuracy": np.nan,
        "sign_correlation": np.nan,
    }


def _datetime_series(frame: pd.DataFrame) -> pd.Series:
    if "datetime" not in frame.columns:
        raise ValueError("Frame must contain datetime column for time-based split")
    return pd.to_datetime(frame["datetime"], utc=True)


def _normalize_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _exact_time_indices(
    datetimes: pd.Series,
    timestamp: pd.Timestamp,
    *,
    boundary_name: str,
) -> np.ndarray:
    matches = np.flatnonzero((datetimes == timestamp).to_numpy())
    if len(matches) == 0:
        raise ValueError(
            f"Requested split boundary {boundary_name}={timestamp.isoformat()} is not present in the prepared dataset"
        )
    return matches


def _build_explicit_range_indices(
    datetimes: pd.Series,
    time_range: TimeRangeConfig,
    *,
    split_name: str,
) -> np.ndarray:
    start_ts = _normalize_timestamp(time_range.start)
    end_ts = _normalize_timestamp(time_range.end)
    start_matches = _exact_time_indices(datetimes, start_ts, boundary_name=f"{split_name}.start")
    end_matches = _exact_time_indices(datetimes, end_ts, boundary_name=f"{split_name}.end")

    start_idx = int(start_matches[0])
    end_idx = int(end_matches[-1])
    if start_idx > end_idx:
        raise ValueError(
            f"Requested split range {split_name} has start after end in the prepared dataset: "
            f"{start_ts.isoformat()} > {end_ts.isoformat()}"
        )
    return np.arange(start_idx, end_idx + 1, dtype=int)


def _build_fractional_time_split(
    frame: pd.DataFrame,
    *,
    train_frac: float,
    valid_frac: float,
    purge_bars: int,
) -> TimeSplit:
    n = len(frame)
    train_end = int(n * train_frac)
    valid_end = int(n * (train_frac + valid_frac))

    train_end_eff = max(train_end - purge_bars, 0)
    valid_start = min(train_end + purge_bars, n)
    valid_end_eff = max(valid_end - purge_bars, valid_start)
    test_start = min(valid_end + purge_bars, n)

    train_idx = np.arange(0, train_end_eff, dtype=int)
    valid_idx = np.arange(valid_start, valid_end_eff, dtype=int)
    test_idx = np.arange(test_start, n, dtype=int)

    metadata: dict[str, float | int | str] = {
        "split_mode": "fractional",
        "rows_total": n,
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "test_rows": int(len(test_idx)),
        "train_start": int(train_idx[0]) if len(train_idx) else -1,
        "train_end": int(train_idx[-1]) if len(train_idx) else -1,
        "valid_start": int(valid_idx[0]) if len(valid_idx) else -1,
        "valid_end": int(valid_idx[-1]) if len(valid_idx) else -1,
        "test_start": int(test_idx[0]) if len(test_idx) else -1,
        "test_end": int(test_idx[-1]) if len(test_idx) else -1,
        "purge_bars": int(purge_bars),
    }
    return TimeSplit(train_idx=train_idx, valid_idx=valid_idx, test_idx=test_idx, metadata=metadata)


def _build_explicit_time_split(
    frame: pd.DataFrame,
    *,
    split_config: SplitConfig,
) -> TimeSplit:
    if split_config.train is None or split_config.test is None:
        raise ValueError("Explicit split mode requires both train and test ranges")

    datetimes = _datetime_series(frame)
    train_idx = _build_explicit_range_indices(datetimes, split_config.train, split_name="train")
    valid_idx = (
        _build_explicit_range_indices(datetimes, split_config.valid, split_name="valid")
        if split_config.valid is not None
        else np.array([], dtype=int)
    )
    test_idx = _build_explicit_range_indices(datetimes, split_config.test, split_name="test")

    if len(train_idx) == 0:
        raise ValueError("Explicit train split resolved to zero rows")
    if split_config.valid is not None and len(valid_idx) == 0:
        raise ValueError("Explicit valid split resolved to zero rows")
    if len(test_idx) == 0:
        raise ValueError("Explicit test split resolved to zero rows")

    overlaps = [
        ("train", train_idx, "valid", valid_idx),
        ("train", train_idx, "test", test_idx),
        ("valid", valid_idx, "test", test_idx),
    ]
    for left_name, left_idx, right_name, right_idx in overlaps:
        if len(left_idx) and len(right_idx) and np.intersect1d(left_idx, right_idx).size:
            raise ValueError(f"Explicit splits {left_name} and {right_name} overlap")

    metadata: dict[str, float | int | str] = {
        "split_mode": "explicit",
        "rows_total": int(len(frame)),
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "test_rows": int(len(test_idx)),
        "train_start": int(train_idx[0]),
        "train_end": int(train_idx[-1]),
        "valid_start": int(valid_idx[0]) if len(valid_idx) else -1,
        "valid_end": int(valid_idx[-1]) if len(valid_idx) else -1,
        "test_start": int(test_idx[0]),
        "test_end": int(test_idx[-1]),
        "purge_bars": 0,
        "configured_purge_bars": int(split_config.purge_bars or 0),
        "train_start_ts": _normalize_timestamp(split_config.train.start).isoformat(),
        "train_end_ts": _normalize_timestamp(split_config.train.end).isoformat(),
        "test_start_ts": _normalize_timestamp(split_config.test.start).isoformat(),
        "test_end_ts": _normalize_timestamp(split_config.test.end).isoformat(),
    }
    if split_config.valid is not None:
        metadata["valid_start_ts"] = _normalize_timestamp(split_config.valid.start).isoformat()
        metadata["valid_end_ts"] = _normalize_timestamp(split_config.valid.end).isoformat()

    return TimeSplit(train_idx=train_idx, valid_idx=valid_idx, test_idx=test_idx, metadata=metadata)


def make_time_split(
    frame: pd.DataFrame,
    train_frac: float | None = None,
    valid_frac: float | None = None,
    purge_bars: int | None = None,
    split_config: SplitConfig | Mapping[str, object] | None = None,
) -> TimeSplit:
    if split_config is not None:
        cfg = split_config if isinstance(split_config, SplitConfig) else SplitConfig.model_validate(split_config)
        if cfg.train is not None or cfg.valid is not None or cfg.test is not None:
            return _build_explicit_time_split(frame, split_config=cfg)
        if cfg.train_frac is not None and cfg.valid_frac is not None:
            return _build_fractional_time_split(
                frame,
                train_frac=float(cfg.train_frac),
                valid_frac=float(cfg.valid_frac),
                purge_bars=int(cfg.purge_bars or purge_bars or 0),
            )

    if train_frac is None or valid_frac is None:
        raise ValueError("Fractional split mode requires train_frac and valid_frac")
    return _build_fractional_time_split(
        frame,
        train_frac=float(train_frac),
        valid_frac=float(valid_frac),
        purge_bars=int(purge_bars or 0),
    )


def modeling_frame_for_horizon(
    df: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    dropna: bool = True,
) -> pd.DataFrame:
    cols = ["datetime", "contract_symbol", "expiry_date", "is_after_gap", "is_roll_bar"]
    cols.extend(feature_cols)
    cols.extend([f"target_delta_h{horizon}", f"target_sign_h{horizon}"])

    out = df[cols].copy()
    if dropna:
        out = out.dropna().reset_index(drop=True)
    return out


def regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    err = y_true_arr - y_pred_arr
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true_arr - y_true_arr.mean()) ** 2))
    r2 = float(1.0 - np.sum(err**2) / denom) if denom > 0 else np.nan
    directional_accuracy = float(np.mean(np.sign(y_true_arr) == np.sign(y_pred_arr)))
    sign_corr = float(pd.Series(np.sign(y_true_arr)).corr(pd.Series(np.sign(y_pred_arr))))
    if np.isnan(sign_corr):
        sign_corr = 0.0
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "directional_accuracy": directional_accuracy,
        "sign_correlation": sign_corr,
    }
