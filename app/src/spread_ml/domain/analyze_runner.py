from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from spread_ml.config.models import AnalyzeConfig
from spread_ml.core.artifacts import ArtifactStore
from spread_ml.core.io import save_json
from spread_ml.core.logging import get_logger
from spread_ml.domain.preprocessing import (
    add_target_columns,
    build_candidate_spreads,
    continuity_report,
    load_dataset,
    select_contract_panel,
)
from spread_ml.domain.spread_analysis import (
    candidate_diagnostics,
    candidate_summary_table,
    cointegration_test_by_contract,
    rank_candidates,
    save_candidate_plot,
    stationarity_test_table,
)


def run_spread_analysis(config: AnalyzeConfig, store: ArtifactStore) -> dict[str, Any]:
    logger = get_logger(__name__)

    df = load_dataset(config.dataset_path, expected_bar_minutes=config.expected_bar_minutes)
    df = select_contract_panel(
        df,
        policy=config.contract_policy,
        expected_bar_minutes=config.expected_bar_minutes,
    )
    continuity_summary, gaps = continuity_report(df, expected_minutes=config.expected_bar_minutes)

    spreads = build_candidate_spreads(df)
    spreads = spreads[[c for c in config.spread_candidates if c in spreads.columns]]
    summary = candidate_summary_table(spreads)
    diagnostics = candidate_diagnostics(df, spreads)
    stationarity = pd.DataFrame()
    coint_close_detail = pd.DataFrame()
    coint_close_summary = pd.DataFrame()
    coint_mark_detail = pd.DataFrame()
    coint_mark_summary = pd.DataFrame()

    if config.stationarity.enabled:
        try:
            stationarity = stationarity_test_table(spreads, lb_lags=config.stationarity.ljung_box_lags)
        except Exception as exc:
            logger.warning("analyze.stationarity_failed", error=str(exc))

    ranking = rank_candidates(
        diagnostics,
        stationarity=stationarity if not stationarity.empty else None,
    )

    selected_spread = config.selected_spread_override or str(ranking.index[0])

    df_with_targets = pd.concat([df, spreads], axis=1)
    df_with_targets = add_target_columns(df_with_targets, spread_col=selected_spread, horizons=config.horizons)

    if config.stationarity.enabled:
        try:
            coint_close_detail, coint_close_summary = cointegration_test_by_contract(
                df,
                left_col="perp_close",
                right_col="qtr_close",
            )
            coint_mark_detail, coint_mark_summary = cointegration_test_by_contract(
                df,
                left_col="perp_mark_close",
                right_col="qtr_mark_close",
            )
        except Exception as exc:
            logger.warning("analyze.cointegration_failed", error=str(exc))

    store.save_table(continuity_summary, "continuity_summary.csv")
    store.save_table(gaps, "gaps.csv")
    store.save_table(summary.reset_index(), "spread_candidate_summary.csv")
    store.save_table(diagnostics.reset_index(), "spread_candidate_diagnostics.csv")
    store.save_table(ranking.reset_index(), "spread_candidate_ranking.csv")

    if not stationarity.empty:
        store.save_table(stationarity.reset_index(), "stationarity_tests.csv")
    if not coint_close_detail.empty:
        store.save_table(coint_close_detail, "cointegration_close_detail.csv")
        store.save_table(coint_close_summary, "cointegration_close_summary.csv")
    if not coint_mark_detail.empty:
        store.save_table(coint_mark_detail, "cointegration_mark_detail.csv")
        store.save_table(coint_mark_summary, "cointegration_mark_summary.csv")

    store.save_table(df_with_targets, "dataset_with_targets.csv")

    selected_report = {
        "selected_spread": selected_spread,
        "horizons": config.horizons,
        "expected_bar_minutes": config.expected_bar_minutes,
        "top_ranked_candidates": ranking.head(5).reset_index().to_dict(orient="records"),
    }
    report_path = store.paths.config / "selected_spread_report.json"
    save_json(selected_report, report_path)

    plot_path = store.paths.plots / "spread_candidates_normalized.png"
    try:
        save_candidate_plot(spreads, plot_path)
    except Exception as exc:
        logger.warning("analyze.plot_failed", error=str(exc))

    logger.info(
        "analyze.finish",
        selected_spread=selected_spread,
        rows=int(len(df_with_targets)),
        ranking_rows=int(len(ranking)),
    )

    if config.auto_launch_streamlit:
        logger.info("analyze.launch_streamlit", host=config.streamlit_host, port=config.streamlit_port)
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"),
            "--server.address",
            config.streamlit_host,
            "--server.port",
            str(config.streamlit_port),
            "--",
            "--artifacts-root",
            str(config.artifacts_root),
        ]
        subprocess.Popen(cmd)

    return {
        "selected_spread": selected_spread,
        "report_path": str(report_path),
        "plot_path": str(plot_path),
        "rows": int(len(df_with_targets)),
    }
