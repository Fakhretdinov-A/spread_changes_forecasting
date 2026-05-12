from __future__ import annotations

import pandas as pd

from spread_ml.domain.spread_analysis import rank_candidates


def test_rank_candidates_uses_adf_and_kpss_when_available() -> None:
    diagnostics = pd.DataFrame(
        {
            "candidate": ["stationary_candidate", "nonstationary_candidate"],
            "missing_share_pct": [0.0, 0.0],
            "abs_corr_log_price": [0.1, 0.1],
            "contract_std_cv": [0.2, 0.2],
            "contract_mean_cv": [0.3, 0.3],
        }
    ).set_index("candidate")
    stationarity = pd.DataFrame(
        {
            "candidate": ["stationary_candidate", "nonstationary_candidate"],
            "adf_level_pvalue": [0.01, 0.50],
            "kpss_level_pvalue": [0.10, 0.01],
        }
    ).set_index("candidate")

    ranked = rank_candidates(diagnostics, stationarity=stationarity)

    assert ranked.index[0] == "stationary_candidate"
    assert "adf_level_pvalue" in ranked.columns
    assert "kpss_level_pvalue" in ranked.columns
