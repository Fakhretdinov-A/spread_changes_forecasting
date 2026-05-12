from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from spread_ml.core.io import save_json


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    root: Path
    logs: Path
    tables: Path
    plots: Path
    models: Path
    config: Path


class ArtifactStore:
    def __init__(self, artifacts_root: Path, stage: str, run_id: str):
        run_root = artifacts_root / stage / run_id
        self.paths = RunPaths(
            run_id=run_id,
            root=run_root,
            logs=run_root / "logs",
            tables=run_root / "tables",
            plots=run_root / "plots",
            models=run_root / "models",
            config=run_root / "config",
        )
        for folder in [
            self.paths.root,
            self.paths.logs,
            self.paths.tables,
            self.paths.plots,
            self.paths.models,
            self.paths.config,
        ]:
            folder.mkdir(parents=True, exist_ok=True)

    def save_resolved_config(self, config: dict[str, Any]) -> Path:
        path = self.paths.config / "resolved_config.json"
        save_json(config, path)
        return path

    def save_run_metadata(self, metadata: dict[str, Any]) -> Path:
        path = self.paths.config / "run_metadata.json"
        save_json(metadata, path)
        return path

    def save_table(self, df: pd.DataFrame, filename: str) -> Path:
        path = self.paths.tables / filename
        if path.suffix == ".parquet":
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)
        return path

    def log_path(self) -> Path:
        return self.paths.logs / "run.log"
