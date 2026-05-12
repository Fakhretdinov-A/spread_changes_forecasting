from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spread_ml.config.models import SplitConfig
from spread_ml.domain.preprocessing import make_time_split


def test_time_split_has_no_overlap_and_respects_order() -> None:
    frame = pd.DataFrame({"x": np.arange(100)})
    split = make_time_split(frame, train_frac=0.7, valid_frac=0.15, purge_bars=5)

    train_set = set(split.train_idx.tolist())
    valid_set = set(split.valid_idx.tolist())
    test_set = set(split.test_idx.tolist())

    assert train_set.isdisjoint(valid_set)
    assert train_set.isdisjoint(test_set)
    assert valid_set.isdisjoint(test_set)

    if len(split.train_idx) and len(split.valid_idx):
        assert split.train_idx.max() < split.valid_idx.min()
    if len(split.valid_idx) and len(split.test_idx):
        assert split.valid_idx.max() < split.test_idx.min()


def test_explicit_time_split_uses_exact_boundaries_and_can_skip_validation() -> None:
    datetimes = pd.date_range("2023-01-01T00:00:00Z", periods=10, freq="15min")
    frame = pd.DataFrame({"datetime": datetimes, "x": np.arange(10)})
    split_cfg = SplitConfig.model_validate(
        {
            "train": {
                "start": "2023-01-01T00:00:00Z",
                "end": "2023-01-01T00:45:00Z",
            },
            "test": {
                "start": "2023-01-01T01:00:00Z",
                "end": "2023-01-01T02:15:00Z",
            },
        }
    )

    split = make_time_split(frame, split_config=split_cfg)

    assert split.train_idx.tolist() == [0, 1, 2, 3]
    assert split.valid_idx.tolist() == []
    assert split.test_idx.tolist() == [4, 5, 6, 7, 8, 9]
    assert split.metadata["split_mode"] == "explicit"


def test_explicit_time_split_raises_when_boundary_timestamp_is_missing() -> None:
    datetimes = pd.date_range("2023-01-01T00:00:00Z", periods=6, freq="1h")
    frame = pd.DataFrame({"datetime": datetimes, "x": np.arange(6)})
    split_cfg = SplitConfig.model_validate(
        {
            "train": {
                "start": "2023-01-01T00:00:00Z",
                "end": "2023-01-01T02:00:00Z",
            },
            "test": {
                "start": "2023-01-01T04:30:00Z",
                "end": "2023-01-01T05:00:00Z",
            },
        }
    )

    with pytest.raises(ValueError, match="Requested split boundary test.start"):
        make_time_split(frame, split_config=split_cfg)
