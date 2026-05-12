from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.tsa.stattools import adfuller, coint, kpss


def candidate_summary_table(spreads: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name in spreads.columns:
        series = spreads[name].dropna()
        rows.append(
            {
                "candidate": name,
                "count": float(series.shape[0]),
                "missing_share_pct": float(spreads[name].isna().mean() * 100.0),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "median": float(series.median()),
                "p01": float(series.quantile(0.01)),
                "p05": float(series.quantile(0.05)),
                "p95": float(series.quantile(0.95)),
                "p99": float(series.quantile(0.99)),
            }
        )
    return pd.DataFrame(rows).set_index("candidate").sort_index()


def _safe_cv(series: pd.Series) -> float:
    mean_abs = float(np.abs(series.mean()))
    if mean_abs == 0.0 or np.isnan(mean_abs):
        return np.nan
    return float(series.std() / mean_abs)


def candidate_diagnostics(
    df: pd.DataFrame,
    spreads: pd.DataFrame,
    price_col: str = "index_close",
    contract_col: str = "contract_symbol",
    ttm_col: str = "ttm_days",
) -> pd.DataFrame:
    diagnostics: list[dict[str, float | str]] = []
    log_price = np.log(df[price_col])

    for name in spreads.columns:
        tmp = pd.DataFrame(
            {
                "spread": spreads[name],
                "log_price": log_price,
                "ttm_days": df[ttm_col],
                "contract_symbol": df[contract_col],
            }
        ).dropna()

        by_contract_std = tmp.groupby("contract_symbol")["spread"].std()
        by_contract_mean = tmp.groupby("contract_symbol")["spread"].mean()

        diagnostics.append(
            {
                "candidate": name,
                "missing_share_pct": float(spreads[name].isna().mean() * 100.0),
                "abs_corr_log_price": float(np.abs(tmp["spread"].corr(tmp["log_price"]))),
                "abs_corr_ttm_days": float(np.abs(tmp["spread"].corr(tmp["ttm_days"]))),
                "acf_1": float(tmp["spread"].autocorr(lag=1)),
                "acf_96": float(tmp["spread"].autocorr(lag=96)),
                "diff_acf_1": float(tmp["spread"].diff().dropna().autocorr(lag=1)),
                "contract_std_cv": _safe_cv(by_contract_std),
                "contract_mean_cv": _safe_cv(by_contract_mean),
            }
        )

    return pd.DataFrame(diagnostics).set_index("candidate").sort_index()


def rank_candidates(
    diagnostics: pd.DataFrame,
    rank_columns: Sequence[str] = (
        "missing_share_pct",
        "abs_corr_log_price",
        "contract_std_cv",
        "contract_mean_cv",
    ),
    stationarity: pd.DataFrame | None = None,
    stationarity_rank_columns: Sequence[tuple[str, bool]] = (
        ("adf_level_pvalue", True),
        ("kpss_level_pvalue", False),
    ),
) -> pd.DataFrame:
    ranked = diagnostics.copy()
    if stationarity is not None and not stationarity.empty:
        stationarity_indexed = stationarity.copy()
        if "candidate" in stationarity_indexed.columns:
            stationarity_indexed = stationarity_indexed.set_index("candidate")
        stationarity_cols = [
            col for col, _ in stationarity_rank_columns if col in stationarity_indexed.columns
        ]
        if stationarity_cols:
            ranked = ranked.join(stationarity_indexed[stationarity_cols], how="left")

    score = pd.Series(0.0, index=ranked.index)
    for col in rank_columns:
        ranks = ranked[col].rank(method="min", ascending=True)
        score = score + ranks.fillna(len(ranked) + 1)
    for col, ascending in stationarity_rank_columns:
        if col not in ranked.columns:
            continue
        ranks = ranked[col].rank(method="min", ascending=ascending)
        score = score + ranks.fillna(len(ranked) + 1)
    ranked["rank_score"] = score
    ranked["rank_position"] = ranked["rank_score"].rank(method="dense", ascending=True)
    return ranked.sort_values(["rank_score", "abs_corr_log_price", "contract_std_cv"])


def stationarity_test_table(spreads: pd.DataFrame, lb_lags: Sequence[int]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for name in spreads.columns:
        level = spreads[name].dropna()
        diff = level.diff().dropna()

        row: dict[str, float | str] = {"candidate": name, "n_level": float(len(level)), "n_diff": float(len(diff))}

        try:
            adf_level = adfuller(level, autolag="AIC")
            row["adf_level_stat"] = float(adf_level[0])
            row["adf_level_pvalue"] = float(adf_level[1])
        except Exception:
            row["adf_level_stat"] = np.nan
            row["adf_level_pvalue"] = np.nan

        try:
            adf_diff = adfuller(diff, autolag="AIC")
            row["adf_diff_stat"] = float(adf_diff[0])
            row["adf_diff_pvalue"] = float(adf_diff[1])
        except Exception:
            row["adf_diff_stat"] = np.nan
            row["adf_diff_pvalue"] = np.nan

        try:
            kpss_level = kpss(level, nlags="auto")
            row["kpss_level_stat"] = float(kpss_level[0])
            row["kpss_level_pvalue"] = float(kpss_level[1])
        except Exception:
            row["kpss_level_stat"] = np.nan
            row["kpss_level_pvalue"] = np.nan

        try:
            kpss_diff = kpss(diff, nlags="auto")
            row["kpss_diff_stat"] = float(kpss_diff[0])
            row["kpss_diff_pvalue"] = float(kpss_diff[1])
        except Exception:
            row["kpss_diff_stat"] = np.nan
            row["kpss_diff_pvalue"] = np.nan

        n = len(diff)
        for lag in lb_lags:
            lag = int(lag)
            if lag <= 0 or lag >= n:
                row[f"ljung_box_pvalue_lag_{lag}"] = np.nan
                continue
            q_stat = 0.0
            for k in range(1, lag + 1):
                rho = float(diff.autocorr(lag=k))
                if np.isnan(rho):
                    continue
                q_stat += (rho**2) / max(n - k, 1)
            q_stat *= n * (n + 2)
            row[f"ljung_box_pvalue_lag_{lag}"] = float(chi2.sf(q_stat, lag))

        rows.append(row)

    return pd.DataFrame(rows).set_index("candidate").sort_index()


def cointegration_test_by_contract(
    df: pd.DataFrame,
    left_col: str,
    right_col: str,
    contract_col: str = "contract_symbol",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | str]] = []
    for contract, grp in df.groupby(contract_col):
        tmp = grp[[left_col, right_col]].dropna()
        if len(tmp) < 50:
            continue
        try:
            stat, pvalue, crit = coint(tmp[left_col], tmp[right_col])
            rows.append(
                {
                    "contract_symbol": contract,
                    "n": len(tmp),
                    "coint_stat": float(stat),
                    "coint_pvalue": float(pvalue),
                    "crit_1pct": float(crit[0]),
                    "crit_5pct": float(crit[1]),
                    "crit_10pct": float(crit[2]),
                }
            )
        except Exception:
            rows.append(
                {
                    "contract_symbol": contract,
                    "n": len(tmp),
                    "coint_stat": np.nan,
                    "coint_pvalue": np.nan,
                    "crit_1pct": np.nan,
                    "crit_5pct": np.nan,
                    "crit_10pct": np.nan,
                }
            )

    detail = pd.DataFrame(rows).sort_values("contract_symbol")
    summary = pd.DataFrame(
        {
            "rows": [len(detail)],
            "share_pvalue_lt_005": [float((detail["coint_pvalue"] < 0.05).mean()) if len(detail) else np.nan],
            "median_pvalue": [float(detail["coint_pvalue"].median()) if len(detail) else np.nan],
        }
    )
    return detail, summary


def save_candidate_plot(spreads: pd.DataFrame, output_path: Path, rows: int = 20_000) -> None:
    subset = spreads.tail(rows).copy()
    subset = (subset - subset.mean()) / subset.std()
    fig, ax = plt.subplots(figsize=(16, 6))
    subset.plot(ax=ax, linewidth=1.0)
    ax.set_title("Normalized spread candidates")
    ax.set_xlabel("")
    ax.set_ylabel("z-score")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
