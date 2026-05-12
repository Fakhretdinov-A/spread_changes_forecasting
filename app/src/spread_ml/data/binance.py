from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests  # type: ignore[import-untyped]


@dataclass(frozen=True)
class BinanceSettings:
    base_url: str
    timeout_seconds: int
    max_retries: int


class BinanceFuturesClient:
    def __init__(self, settings: BinanceSettings):
        self.settings = settings
        self.session = requests.Session()

    def _request(self, endpoint: str, params: dict[str, Any]) -> list[Any]:
        url = f"{self.settings.base_url.rstrip('/')}/{endpoint.lstrip('/')}"
        last_error: Exception | None = None
        last_body: str | None = None
        response: requests.Response | None = None
        for attempt in range(self.settings.max_retries):
            try:
                response = self.session.get(url, params=params, timeout=self.settings.timeout_seconds)
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, list):
                    return payload
                raise TypeError(f"Unexpected payload type from Binance: {type(payload)!r}")
            except Exception as exc:
                last_error = exc
                last_body = response.text[:500] if response is not None else None
                time.sleep(min(2**attempt, 8))
        details = f"Binance request failed: {endpoint} params={params}"
        if last_body:
            details = f"{details} body={last_body}"
        raise RuntimeError(details) from last_error

    @staticmethod
    def _to_ms(dt: datetime) -> int:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)

    @staticmethod
    def _market_identifier_param(endpoint: str) -> str:
        ep = endpoint.strip().lower()
        if ep.endswith("/indexpriceklines"):
            return "pair"
        return "symbol"

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        endpoint: str = "/fapi/v1/klines",
        limit: int = 1500,
    ) -> pd.DataFrame:
        start_ms = self._to_ms(start)
        end_ms = self._to_ms(end)

        rows: list[list[Any]] = []
        cursor = start_ms
        id_param = self._market_identifier_param(endpoint)
        while cursor < end_ms:
            payload = self._request(
                endpoint,
                {
                    id_param: symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": limit,
                },
            )
            if not payload:
                break
            rows.extend(payload)
            last_open = int(payload[-1][0])
            if last_open <= cursor:
                break
            cursor = last_open + 1

        if not rows:
            return pd.DataFrame()

        frame = pd.DataFrame(
            rows,
            columns=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_asset_volume",
                "number_of_trades",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
                "ignore",
            ],
        )
        frame["datetime"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
        keep_cols = [
            "datetime",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "number_of_trades",
        ]
        for col in ["open", "high", "low", "close", "volume", "number_of_trades"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame[keep_cols].sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)

    def fetch_funding_rates(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        limit: int = 1000,
    ) -> pd.DataFrame:
        start_ms = self._to_ms(start)
        end_ms = self._to_ms(end)
        rows: list[dict[str, Any]] = []

        cursor = start_ms
        while cursor < end_ms:
            payload = self._request(
                "/fapi/v1/fundingRate",
                {
                    "symbol": symbol,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": limit,
                },
            )
            if not payload:
                break
            rows.extend(payload)
            last = int(payload[-1]["fundingTime"])
            if last <= cursor:
                break
            cursor = last + 1

        if not rows:
            return pd.DataFrame(columns=["datetime", "funding_rate"])

        frame = pd.DataFrame(rows)
        frame["datetime"] = pd.to_datetime(frame["fundingTime"], unit="ms", utc=True)
        frame["funding_rate"] = pd.to_numeric(frame["fundingRate"], errors="coerce")
        return frame[["datetime", "funding_rate"]].sort_values("datetime").drop_duplicates("datetime")
