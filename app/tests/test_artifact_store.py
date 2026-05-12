from __future__ import annotations

from pathlib import Path

import pandas as pd

from spread_ml.core.artifacts import ArtifactStore


def test_artifact_store_persists_tables_and_config(tmp_path: Path) -> None:
    store = ArtifactStore(artifacts_root=tmp_path, stage="train", run_id="run_1")

    cfg_path = store.save_resolved_config({"a": 1})
    meta_path = store.save_run_metadata({"run_id": "run_1"})
    tbl_path = store.save_table(pd.DataFrame({"x": [1, 2]}), "result.csv")

    assert cfg_path.exists()
    assert meta_path.exists()
    assert tbl_path.exists()
