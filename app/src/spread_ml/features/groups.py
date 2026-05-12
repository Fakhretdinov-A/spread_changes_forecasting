from __future__ import annotations

from typing import Final

FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "spread_history": (
        "spread_level",
        "spread_change",
        "spread_lags",
    ),
    "rolling_statistics": (
        "spread_rolling_mean",
        "spread_rolling_std",
        "spread_rolling_zscore",
    ),
    "price_returns": (
        "price_returns",
    ),
    "price_ohlc_structure": (
        "candle_body",
        "candle_range",
        "wick_structure",
        "open_high_low_returns",
        "cross_contract_ohlc_spread",
    ),
    "volume_trade_activity": (
        "volume_level",
        "volume_change",
        "trade_level",
        "trade_change",
        "volume_trade_ratios",
    ),
    "derivatives_funding_maturity": (
        "funding",
        "ttm",
    ),
    "regime_technical_flags": (
        "bar_timing",
        "regime_flags",
    ),
}

ALL_FEATURE_GROUP_NAMES: Final[tuple[str, ...]] = tuple(FEATURE_GROUPS.keys())
