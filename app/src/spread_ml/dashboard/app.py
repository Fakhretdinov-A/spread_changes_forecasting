from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _collect_run_dirs(artifacts_root: Path) -> list[Path]:
    runs: list[Path] = []
    if not artifacts_root.exists():
        return runs
    for stage_dir in artifacts_root.iterdir():
        if not stage_dir.is_dir():
            continue
        for run_dir in stage_dir.iterdir():
            if run_dir.is_dir():
                runs.append(run_dir)
    return sorted(runs)


def build_dashboard(artifacts_root: Path) -> None:
    st.set_page_config(page_title="Spread ML Dashboard", layout="wide")
    st.title("Spread ML Dashboard")
    st.caption(f"Artifacts root: {artifacts_root}")

    run_dirs = _collect_run_dirs(artifacts_root)
    if not run_dirs:
        st.warning("No run artifacts found.")
        return

    run_options = {f"{p.parent.name}/{p.name}": p for p in run_dirs}
    selected = st.selectbox("Select run", list(run_options.keys()))
    run_dir = run_options[selected]

    st.subheader("Run files")
    st.code("\n".join(str(p.relative_to(run_dir)) for p in sorted(run_dir.rglob("*")) if p.is_file()))

    tables_dir = run_dir / "tables"
    config_dir = run_dir / "config"

    st.subheader("Resolved config")
    resolved = config_dir / "resolved_config.json"
    if resolved.exists():
        st.json(resolved.read_text(encoding="utf-8"))
    else:
        st.info("No resolved_config.json in this run")

    baseline_results = _read_optional_csv(tables_dir / "baseline_results.csv")
    torch_results = _read_optional_csv(tables_dir / "torch_results.csv")
    ranking = _read_optional_csv(tables_dir / "spread_candidate_ranking.csv")
    stationarity = _read_optional_csv(tables_dir / "stationarity_tests.csv")

    if not ranking.empty:
        st.subheader("Spread ranking")
        st.dataframe(ranking, use_container_width=True)

    if not stationarity.empty:
        st.subheader("Stationarity tests")
        st.dataframe(stationarity, use_container_width=True)

    results_frames = []
    if not baseline_results.empty:
        tmp = baseline_results.copy()
        tmp["source"] = "baseline"
        results_frames.append(tmp)
    if not torch_results.empty:
        tmp = torch_results.copy()
        tmp["source"] = "torch"
        results_frames.append(tmp)

    if results_frames:
        results = pd.concat(results_frames, ignore_index=True)
        st.subheader("Model results")

        metric_col = st.selectbox(
            "Metric",
            [
                "valid_rmse",
                "test_rmse",
                "valid_directional_accuracy",
                "test_directional_accuracy",
                "valid_mae",
                "test_mae",
            ],
        )

        if metric_col in results.columns:
            fig = px.box(
                results,
                x="model_type",
                y=metric_col,
                color="source",
                points="all",
                title=f"{metric_col} by model",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(results.sort_values(["horizon", "valid_rmse"]).reset_index(drop=True), use_container_width=True)

    predictions = _read_optional_csv(tables_dir / "baseline_predictions.csv")
    if predictions.empty:
        predictions = _read_optional_csv(tables_dir / "torch_predictions.csv")

    if not predictions.empty:
        st.subheader("Predictions vs Actuals")
        preds = predictions.copy()
        if "datetime" in preds.columns:
            preds["datetime"] = pd.to_datetime(preds["datetime"], errors="coerce")

        available_h = sorted(preds["horizon"].dropna().unique().tolist())
        horizon = st.selectbox("Horizon", available_h)
        sub = preds[preds["horizon"] == horizon].copy().sort_values("datetime")

        if "split" in sub.columns:
            split = st.selectbox("Split", sorted(sub["split"].dropna().unique().tolist()))
            sub = sub[sub["split"] == split]

        if len(sub) > 5000:
            sub = sub.tail(5000)

        fig = px.line(sub, x="datetime", y=["y_true", "y_pred"], title="Predictions vs Actual")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub.head(200), use_container_width=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    args, _ = parser.parse_known_args()
    build_dashboard(args.artifacts_root)


if __name__ == "__main__":
    main()
