from __future__ import annotations

import pandas as pd

from spread_ml.config.models import ContractPolicyConfig
from spread_ml.domain.preprocessing import select_contract_panel


def test_latest_available_keeps_new_contract_on_same_timestamp() -> None:
    df = pd.DataFrame(
        {
            "datetime": [
                "2022-03-22T13:45:00Z",
                "2022-03-22T13:45:00Z",
                "2022-03-22T14:00:00Z",
                "2022-03-22T14:00:00Z",
            ],
            "contract_symbol": [
                "BTCUSDT_220325",
                "BTCUSDT_220624",
                "BTCUSDT_220325",
                "BTCUSDT_220624",
            ],
            "expiry_date": [
                "2022-03-25T00:00:00Z",
                "2022-06-24T00:00:00Z",
                "2022-03-25T00:00:00Z",
                "2022-06-24T00:00:00Z",
            ],
            "perp_close": [42816.2, 42816.2, 42874.7, 42874.7],
            "qtr_close": [42828.3, 43416.4, 42894.1, 43520.9],
        }
    )

    out = select_contract_panel(
        df,
        policy=ContractPolicyConfig(mode="latest_available", prefer_nonexpired=True),
        expected_bar_minutes=15,
    )

    assert len(out) == 2
    assert out["contract_symbol"].tolist() == ["BTCUSDT_220624", "BTCUSDT_220624"]
    assert out["is_roll_bar"].tolist() == [0, 0]

