from __future__ import annotations

from typing import Any

from spread_ml.config.models import CollectConfig
from spread_ml.core.artifacts import ArtifactStore
from spread_ml.core.logging import get_logger
from spread_ml.data.collector import collect_dataset


def run_data_collection(config: CollectConfig, store: ArtifactStore) -> dict[str, Any]:
    logger = get_logger(__name__)
    final_df, raw_paths = collect_dataset(config)

    store.save_table(final_df, "collected_dataset.csv")
    store.save_run_metadata(
        {
            "rows": int(len(final_df)),
            "raw_files": [str(p) for p in raw_paths],
            "output_merged_path": str(config.output_merged_path),
        }
    )
    logger.info("collect.runner_saved", rows=int(len(final_df)), raw_files=len(raw_paths))
    return {
        "rows": int(len(final_df)),
        "raw_file_count": len(raw_paths),
        "merged_output": str(config.output_merged_path),
    }
