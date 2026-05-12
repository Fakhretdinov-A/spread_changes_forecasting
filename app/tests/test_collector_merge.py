from __future__ import annotations

import pandas as pd

from spread_ml.data.collector import _merge_contract_frame


def test_merge_contract_frame_keeps_index_ohlc_columns() -> None:
    dt = pd.date_range("2024-01-01", periods=3, freq="15min", tz="UTC")

    perp = pd.DataFrame(
        {
            "datetime": dt,
            "perp_open": [100.0, 101.0, 102.0],
            "perp_high": [101.0, 102.0, 103.0],
            "perp_low": [99.0, 100.0, 101.0],
            "perp_close": [100.5, 101.5, 102.5],
            "perp_volume": [10.0, 11.0, 12.0],
            "perp_number_of_trades": [100, 110, 120],
        }
    )
    qtr = pd.DataFrame(
        {
            "datetime": dt,
            "qtr_open": [99.5, 100.5, 101.5],
            "qtr_high": [100.5, 101.5, 102.5],
            "qtr_low": [98.5, 99.5, 100.5],
            "qtr_close": [100.0, 101.0, 102.0],
            "qtr_volume": [5.0, 6.0, 7.0],
            "qtr_number_of_trades": [50, 60, 70],
        }
    )
    perp_mark = pd.DataFrame({"datetime": dt, "close": [100.4, 101.4, 102.4]})
    qtr_mark = pd.DataFrame({"datetime": dt, "close": [99.9, 100.9, 101.9]})
    funding = pd.DataFrame({"datetime": dt, "funding_rate": [0.0001, 0.0001, 0.0001]})
    index_frame = pd.DataFrame(
        {
            "datetime": dt,
            "index_open": [100.1, 101.1, 102.1],
            "index_high": [101.1, 102.1, 103.1],
            "index_low": [99.1, 100.1, 101.1],
            "index_close": [100.2, 101.2, 102.2],
        }
    )

    out = _merge_contract_frame(
        perp=perp,
        qtr=qtr,
        perp_mark=perp_mark,
        qtr_mark=qtr_mark,
        funding=funding,
        index_frame=index_frame,
        base_asset="BTC",
        contract_symbol="BTCUSDT_250328",
        expected_minutes=15.0,
    )

    for col in ("index_open", "index_high", "index_low", "index_close"):
        assert col in out.columns
    assert out["index_open"].iloc[0] == 100.1
    assert out["index_high"].iloc[1] == 102.1
    assert out["index_low"].iloc[2] == 101.1
    assert out["index_close"].iloc[0] == 100.2

