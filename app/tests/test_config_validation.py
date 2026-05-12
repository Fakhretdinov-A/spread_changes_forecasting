from __future__ import annotations

import pytest

from spread_ml.config.models import FeatureConfig


def test_feature_config_rejects_unknown_group() -> None:
    with pytest.raises(ValueError):
        FeatureConfig(include_groups=["spread_history", "unknown_group"])


def test_feature_config_accepts_known_groups() -> None:
    cfg = FeatureConfig(include_groups=["spread_history", "rolling_statistics"])
    assert cfg.include_groups == ["spread_history", "rolling_statistics"]
