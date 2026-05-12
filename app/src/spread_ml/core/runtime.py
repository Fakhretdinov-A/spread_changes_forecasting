from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from spread_ml.core.artifacts import ArtifactStore
from spread_ml.core.logging import get_logger, setup_logging
from spread_ml.core.time import make_run_id


@dataclass(frozen=True)
class RuntimeContext:
    run_id: str
    store: ArtifactStore


def init_runtime(artifacts_root: Path, run_prefix: str) -> RuntimeContext:
    run_id = make_run_id(run_prefix)
    store = ArtifactStore(artifacts_root=artifacts_root, stage=run_prefix, run_id=run_id)
    setup_logging(store.log_path())
    logger = get_logger(__name__)
    logger.info("runtime.init", run_id=run_id, stage=run_prefix, artifacts_root=str(artifacts_root))
    return RuntimeContext(run_id=run_id, store=store)
