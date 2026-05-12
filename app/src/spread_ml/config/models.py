from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, model_validator

from spread_ml.core.io import load_yaml
from spread_ml.features.groups import ALL_FEATURE_GROUP_NAMES


class BaseRunConfig(BaseModel):
    artifacts_root: Path = Path("artifacts")
    run_prefix: str
    expected_bar_minutes: PositiveFloat


class ContractPolicyConfig(BaseModel):
    mode: Literal["all", "latest_available", "nearest_expiry"] = "all"
    prefer_nonexpired: bool = True


class CollectAssetConfig(BaseModel):
    base_asset: str = "BTC"
    perp_symbol: str
    quarterly_symbols: list[str] = Field(default_factory=list)


class CollectBinanceConfig(BaseModel):
    base_url: str = "https://fapi.binance.com"
    timeout_seconds: PositiveInt = 30
    max_retries: PositiveInt = 3


class CollectConfig(BaseRunConfig):
    run_prefix: str = "collect"
    output_raw_dir: Path
    output_merged_path: Path
    start_utc: datetime
    end_utc: datetime
    interval: str
    assets: list[CollectAssetConfig]
    binance: CollectBinanceConfig = Field(default_factory=CollectBinanceConfig)
    include_mark_prices: bool = True
    include_funding: bool = True
    include_index: bool = True
    contract_policy: ContractPolicyConfig = Field(default_factory=ContractPolicyConfig)


class StationarityConfig(BaseModel):
    enabled: bool = True
    ljung_box_lags: list[int] = Field(default_factory=lambda: [12, 48])


class AnalyzeConfig(BaseRunConfig):
    run_prefix: str = "analyze"
    dataset_path: Path
    spread_candidates: list[str] = Field(
        default_factory=lambda: [
            "abs_close_spread",
            "log_close_spread",
            "basis_vs_index",
            "basis_vs_qtr"
        ]
    )
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 10])
    selected_spread_override: Optional[str] = None
    stationarity: StationarityConfig = Field(default_factory=StationarityConfig)
    contract_policy: ContractPolicyConfig = Field(default_factory=ContractPolicyConfig)
    auto_launch_streamlit: bool = False
    streamlit_host: str = "127.0.0.1"
    streamlit_port: int = 8501


class TimeRangeConfig(BaseModel):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def validate_range(self) -> "TimeRangeConfig":
        if self.start >= self.end:
            raise ValueError("start must be strictly earlier than end")
        return self


class SplitConfig(BaseModel):
    train_frac: Optional[float] = None
    valid_frac: Optional[float] = None
    train: Optional[TimeRangeConfig] = None
    valid: Optional[TimeRangeConfig] = None
    test: Optional[TimeRangeConfig] = None
    purge_bars: Optional[int] = None

    @model_validator(mode="after")
    def validate_split(self) -> "SplitConfig":
        has_fractional = self.train_frac is not None or self.valid_frac is not None
        has_explicit = self.train is not None or self.valid is not None or self.test is not None

        if has_fractional and has_explicit:
            raise ValueError("Use either fractional split fields or explicit time ranges, not both")

        if has_fractional:
            if self.train_frac is None or self.valid_frac is None:
                raise ValueError("Both train_frac and valid_frac must be set in fractional mode")
            if self.train_frac <= 0 or self.valid_frac <= 0:
                raise ValueError("train_frac and valid_frac must be positive")
            if self.train_frac + self.valid_frac >= 1:
                raise ValueError("train_frac + valid_frac must be < 1")
            return self

        if has_explicit:
            if self.train is None or self.test is None:
                raise ValueError("Explicit mode requires both train and test ranges")
            if self.valid is None:
                if self.train.end >= self.test.start:
                    raise ValueError("train range must end before test range starts")
            else:
                if self.train.end >= self.valid.start:
                    raise ValueError("train range must end before valid range starts")
                if self.valid.end >= self.test.start:
                    raise ValueError("valid range must end before test range starts")
            return self

        raise ValueError("Split config must define either fractional fields or explicit time ranges")
        return self


class FeatureConfig(BaseModel):
    include_groups: list[str] = Field(default_factory=lambda: list(ALL_FEATURE_GROUP_NAMES))
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 8, 16, 32, 64, 96])
    rolling_windows: list[int] = Field(default_factory=lambda: [4, 16, 32, 96])
    spread_change_windows: list[int] = Field(default_factory=lambda: [1, 4])
    price_return_windows: list[int] = Field(default_factory=lambda: [1, 4])

    @model_validator(mode="after")
    def validate_groups(self) -> "FeatureConfig":
        unknown = sorted(set(self.include_groups) - set(ALL_FEATURE_GROUP_NAMES))
        if unknown:
            raise ValueError(f"Unknown feature groups: {unknown}")
        return self


class OptunaConfig(BaseModel):
    enabled: bool = False
    n_trials: int = 20
    timeout_seconds: Optional[int] = None
    direction: Literal["minimize", "maximize"] = "minimize"
    metric: str = "valid_rmse"
    space: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    name: str
    model_type: Literal[
        "zero_change",
        "last_change",
        "ridge",
        "lasso",
        "elastic_net",
        "hist_gbrt",
        "random_forest",
        "mlp",
        "xgboost",
        "lightgbm",
        "arima",
        "arimax",
        "lstm",
        "gru",
        "lstm_attention",
        "lstm_decomposition",
        "transformer",
        "convlstm",
        "pso_deep_convlstm",
        "dlstm",
        "autoformer",
        "reformer",
        "informer",
        "fedformer",
    ]
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    optuna: OptunaConfig = Field(default_factory=OptunaConfig)


class TrainConfig(BaseRunConfig):
    run_prefix: str = "train"
    dataset_path: Path
    selected_spread: str = "log_close_spread"
    selected_spread_config_path: Optional[Path] = None
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 10])
    split: SplitConfig = Field(default_factory=SplitConfig)
    contract_policy: ContractPolicyConfig = Field(default_factory=ContractPolicyConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    models: list[ModelConfig]
    save_predictions: bool = True


class DashboardConfig(BaseModel):
    artifacts_root: Path = Path("artifacts")
    host: str = "127.0.0.1"
    port: int = 8501


def _load_and_validate(path: Path, schema: type[BaseModel]) -> BaseModel:
    payload = load_yaml(path)
    return schema.model_validate(payload)


def load_collect_config(path: Path) -> CollectConfig:
    return _load_and_validate(path, CollectConfig)  # type: ignore[return-value]


def load_analyze_config(path: Path) -> AnalyzeConfig:
    return _load_and_validate(path, AnalyzeConfig)  # type: ignore[return-value]


def load_train_config(path: Path) -> TrainConfig:
    return _load_and_validate(path, TrainConfig)  # type: ignore[return-value]


def load_dashboard_config(path: Path) -> DashboardConfig:
    return _load_and_validate(path, DashboardConfig)  # type: ignore[return-value]
