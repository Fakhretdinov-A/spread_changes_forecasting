from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import typer

from spread_ml.config import (
    load_analyze_config,
    load_collect_config,
    load_dashboard_config,
    load_train_config,
)
from spread_ml.core.logging import get_logger, setup_logging
from spread_ml.core.runtime import init_runtime
from spread_ml.data.collect_runner import run_data_collection
from spread_ml.domain.analyze_runner import run_spread_analysis
from spread_ml.training.runner import run_training

app = typer.Typer(help="Spread ML production CLI")


@app.command("collect")
def collect_cmd(config: Path = typer.Option(..., "--config", exists=True, readable=True)) -> None:
    cfg = load_collect_config(config)
    runtime = init_runtime(cfg.artifacts_root, run_prefix=cfg.run_prefix)
    logger = get_logger(__name__)

    runtime.store.save_resolved_config(cfg.model_dump(mode="json"))
    runtime.store.save_run_metadata({"run_id": runtime.run_id, "stage": "collect"})

    result = run_data_collection(cfg, runtime.store)
    logger.info("cli.collect.done", **result)


@app.command("analyze")
def analyze_cmd(config: Path = typer.Option(..., "--config", exists=True, readable=True)) -> None:
    cfg = load_analyze_config(config)
    runtime = init_runtime(cfg.artifacts_root, run_prefix=cfg.run_prefix)
    logger = get_logger(__name__)

    runtime.store.save_resolved_config(cfg.model_dump(mode="json"))
    runtime.store.save_run_metadata({"run_id": runtime.run_id, "stage": "analyze"})

    result = run_spread_analysis(cfg, runtime.store)
    logger.info("cli.analyze.done", **result)


@app.command("train")
def train_cmd(config: Path = typer.Option(..., "--config", exists=True, readable=True)) -> None:
    cfg = load_train_config(config)
    runtime = init_runtime(cfg.artifacts_root, run_prefix=cfg.run_prefix)
    logger = get_logger(__name__)

    runtime.store.save_resolved_config(cfg.model_dump(mode="json"))
    runtime.store.save_run_metadata({"run_id": runtime.run_id, "stage": "train"})

    result = run_training(cfg, runtime.store)
    runtime.store.save_table(
        pd.DataFrame({"feature_col": result["feature_cols"]}),
        "feature_list_used.csv",
    )
    logger.info("cli.train.done", **{k: v for k, v in result.items() if k != "feature_cols"})


@app.command("dashboard")
def dashboard_cmd(config: Path = typer.Option(..., "--config", exists=True, readable=True)) -> None:
    cfg = load_dashboard_config(config)

    # Dashboard command runs as standalone streamlit app.
    setup_logging(None)
    logger = get_logger(__name__)
    logger.info("cli.dashboard.start", artifacts_root=str(cfg.artifacts_root), host=cfg.host, port=cfg.port)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"),
        "--server.address",
        cfg.host,
        "--server.port",
        str(cfg.port),
        "--",
        "--artifacts-root",
        str(cfg.artifacts_root),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    app()
