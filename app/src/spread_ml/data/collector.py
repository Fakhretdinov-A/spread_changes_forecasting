from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spread_ml.config.models import CollectConfig, ContractPolicyConfig
from spread_ml.core.logging import get_logger
from spread_ml.data.binance import BinanceFuturesClient, BinanceSettings
from spread_ml.domain.preprocessing import select_contract_panel


def _parse_expiry_from_symbol(symbol: str) -> pd.Timestamp | pd.NaT:
    # Supports suffix like BTCUSDT_250328
    match = re.search(r"(\d{6})$", symbol)
    if not match:
        return pd.NaT
    return pd.to_datetime(match.group(1), format="%y%m%d", utc=True)


def _rename_market_columns(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = frame.copy()
    out = out.rename(
        columns={
            "open": f"{prefix}_open",
            "high": f"{prefix}_high",
            "low": f"{prefix}_low",
            "close": f"{prefix}_close",
            "volume": f"{prefix}_volume",
            "number_of_trades": f"{prefix}_number_of_trades",
        }
    )
    return out


def _merge_contract_frame(
    perp: pd.DataFrame,
    qtr: pd.DataFrame,
    perp_mark: pd.DataFrame,
    qtr_mark: pd.DataFrame,
    funding: pd.DataFrame,
    index_frame: pd.DataFrame,
    base_asset: str,
    contract_symbol: str,
    expected_minutes: float,
) -> pd.DataFrame:
    frame = perp.merge(qtr, on="datetime", how="inner")
    frame = frame.merge(perp_mark[["datetime", "close"]].rename(columns={"close": "perp_mark_close"}), on="datetime", how="left")
    frame = frame.merge(qtr_mark[["datetime", "close"]].rename(columns={"close": "qtr_mark_close"}), on="datetime", how="left")

    index_ohlc_cols = [
        "index_open",
        "index_high",
        "index_low",
        "index_close",
    ]
    if "index_close" in index_frame.columns:
        index_cols = ["datetime"] + [c for c in index_ohlc_cols if c in index_frame.columns]
        frame = frame.merge(index_frame[index_cols], on="datetime", how="left")
    else:
        # Backward-compatible fallback for older pre-renamed index frames.
        frame = frame.merge(index_frame[["datetime", "close"]].rename(columns={"close": "index_close"}), on="datetime", how="left")

    frame = frame.merge(funding, on="datetime", how="left")

    frame = frame.sort_values("datetime").reset_index(drop=True)
    frame["funding_rate"] = frame["funding_rate"].ffill()
    frame["base_asset"] = base_asset
    frame["contract_symbol"] = contract_symbol
    frame["expiry_date"] = _parse_expiry_from_symbol(contract_symbol)
    frame["is_roll_bar"] = 0

    minutes_since_prev = frame["datetime"].diff().dt.total_seconds().div(60.0)
    frame["minutes_since_prev_bar"] = minutes_since_prev
    frame["is_after_gap"] = (minutes_since_prev > expected_minutes).astype(int)

    return frame


def _apply_contract_policy(
    df: pd.DataFrame,
    policy: ContractPolicyConfig,
    expected_minutes: float,
) -> pd.DataFrame:
    if policy.mode == "all":
        out = df.sort_values(["datetime", "base_asset", "contract_symbol"]).reset_index(drop=True)
        # For panel mode with multiple parallel contracts, roll bars are undefined by design.
        out["is_roll_bar"] = 0
        return out

    if "base_asset" not in df.columns:
        return select_contract_panel(df, policy=policy, expected_bar_minutes=expected_minutes)

    parts: list[pd.DataFrame] = []
    for _, part in df.groupby("base_asset", sort=False):
        selected = select_contract_panel(
            part,
            policy=policy,
            expected_bar_minutes=expected_minutes,
        )
        parts.append(selected)

    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["datetime", "base_asset"]).reset_index(drop=True)


def collect_dataset(config: CollectConfig) -> tuple[pd.DataFrame, list[Path]]:
    logger = get_logger(__name__)
    logger.info("collect.start", interval=config.interval, start=str(config.start_utc), end=str(config.end_utc))

    client = BinanceFuturesClient(
        BinanceSettings(
            base_url=config.binance.base_url,
            timeout_seconds=config.binance.timeout_seconds,
            max_retries=config.binance.max_retries,
        )
    )

    raw_dir = config.output_raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_paths: list[Path] = []

    all_frames: list[pd.DataFrame] = []

    for asset in config.assets:
        logger.info("collect.asset", base_asset=asset.base_asset, perp_symbol=asset.perp_symbol)

        perp = client.fetch_klines(asset.perp_symbol, config.interval, config.start_utc, config.end_utc)
        perp = _rename_market_columns(perp, "perp")
        perp_path = raw_dir / f"{asset.perp_symbol}_perp_klines.csv"
        perp.to_csv(perp_path, index=False)
        raw_paths.append(perp_path)

        if config.include_funding:
            funding = client.fetch_funding_rates(asset.perp_symbol, config.start_utc, config.end_utc)
        else:
            funding = pd.DataFrame(columns=["datetime", "funding_rate"])
        funding_path = raw_dir / f"{asset.perp_symbol}_funding.csv"
        funding.to_csv(funding_path, index=False)
        raw_paths.append(funding_path)

        if config.include_mark_prices:
            perp_mark = client.fetch_klines(
                asset.perp_symbol,
                config.interval,
                config.start_utc,
                config.end_utc,
                endpoint="/fapi/v1/markPriceKlines",
            )
        else:
            perp_mark = perp[["datetime", "perp_close"]].rename(columns={"perp_close": "close"})
        perp_mark_path = raw_dir / f"{asset.perp_symbol}_perp_mark.csv"
        perp_mark.to_csv(perp_mark_path, index=False)
        raw_paths.append(perp_mark_path)

        # Binance index endpoint uses same symbol for USDT-margined contracts.
        if config.include_index:
            index_raw = client.fetch_klines(
                asset.perp_symbol,
                config.interval,
                config.start_utc,
                config.end_utc,
                endpoint="/fapi/v1/indexPriceKlines",
            )
        else:
            index_raw = perp[
                [
                    "datetime",
                    "perp_open",
                    "perp_high",
                    "perp_low",
                    "perp_close",
                    "perp_volume",
                    "perp_number_of_trades",
                ]
            ].rename(
                columns={
                    "perp_open": "open",
                    "perp_high": "high",
                    "perp_low": "low",
                    "perp_close": "close",
                    "perp_volume": "volume",
                    "perp_number_of_trades": "number_of_trades",
                }
            )
        index_frame = _rename_market_columns(index_raw, "index")
        index_path = raw_dir / f"{asset.perp_symbol}_index.csv"
        index_raw.to_csv(index_path, index=False)
        raw_paths.append(index_path)

        for qtr_symbol in asset.quarterly_symbols:
            logger.info("collect.contract", qtr_symbol=qtr_symbol)
            qtr = client.fetch_klines(qtr_symbol, config.interval, config.start_utc, config.end_utc)
            qtr = _rename_market_columns(qtr, "qtr")
            qtr_path = raw_dir / f"{qtr_symbol}_qtr_klines.csv"
            qtr.to_csv(qtr_path, index=False)
            raw_paths.append(qtr_path)

            if config.include_mark_prices:
                qtr_mark = client.fetch_klines(
                    qtr_symbol,
                    config.interval,
                    config.start_utc,
                    config.end_utc,
                    endpoint="/fapi/v1/markPriceKlines",
                )
            else:
                qtr_mark = qtr[["datetime", "qtr_close"]].rename(columns={"qtr_close": "close"})
            qtr_mark_path = raw_dir / f"{qtr_symbol}_qtr_mark.csv"
            qtr_mark.to_csv(qtr_mark_path, index=False)
            raw_paths.append(qtr_mark_path)

            merged = _merge_contract_frame(
                perp=perp,
                qtr=qtr,
                perp_mark=perp_mark,
                qtr_mark=qtr_mark,
                funding=funding,
                index_frame=index_frame,
                base_asset=asset.base_asset,
                contract_symbol=qtr_symbol,
                expected_minutes=config.expected_bar_minutes,
            )
            all_frames.append(merged)

    if not all_frames:
        raise ValueError("No frames were produced during collection")

    final_df = pd.concat(all_frames, ignore_index=True)
    final_df = _apply_contract_policy(
        final_df,
        policy=config.contract_policy,
        expected_minutes=config.expected_bar_minutes,
    )
    final_df = final_df.drop(columns=["index_volume", "index_number_of_trades"], errors="ignore")

    config.output_merged_path.parent.mkdir(parents=True, exist_ok=True)
    if config.output_merged_path.suffix == ".parquet":
        final_df.to_parquet(config.output_merged_path, index=False)
    else:
        final_df.to_csv(config.output_merged_path, index=False)

    logger.info(
        "collect.finish",
        rows=int(len(final_df)),
        output_path=str(config.output_merged_path),
        raw_files=len(raw_paths),
    )
    return final_df, raw_paths
