from __future__ import annotations

import copy
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from spread_ml.domain.preprocessing import (
    empty_regression_metrics,
    make_time_split,
    regression_metrics,
)

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_select_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preferred)


def describe_device(device: torch.device) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }
    if device.type == "cuda":
        payload["cuda_name"] = torch.cuda.get_device_name(device)
    return payload


def fit_feature_preprocessor(train_df: pd.DataFrame) -> Tuple[SimpleImputer, StandardScaler]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_imputed = imputer.fit_transform(train_df)
    scaler.fit(train_imputed)
    return imputer, scaler


def transform_features(
    df: pd.DataFrame,
    imputer: SimpleImputer,
    scaler: StandardScaler,
) -> np.ndarray:
    arr = imputer.transform(df)
    arr = scaler.transform(arr)
    return arr.astype(np.float32, copy=False)


def build_sequence_arrays(
    X: np.ndarray,
    y: np.ndarray,
    lookback: int,
    timestamps: Optional[Sequence[object]] = None,
    extra_metadata: Optional[Mapping[str, Sequence[object]]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    if len(X) != len(y):
        raise ValueError("X and y must have equal length")
    if len(X) < lookback:
        raise ValueError("Not enough rows to create even one sequence")

    seq_X = []
    seq_y = []
    metadata: Dict[str, List[object]] = {
        "row_index_end": [],
    }
    if timestamps is not None:
        metadata["timestamp_end"] = []
    if extra_metadata:
        for key in extra_metadata.keys():
            metadata[key] = []

    for end_idx in range(lookback - 1, len(X)):
        start_idx = end_idx - lookback + 1
        seq_X.append(X[start_idx : end_idx + 1])
        seq_y.append(y[end_idx])
        metadata["row_index_end"].append(end_idx)
        if timestamps is not None:
            metadata["timestamp_end"].append(timestamps[end_idx])
        if extra_metadata:
            for key, values in extra_metadata.items():
                metadata[key].append(values[end_idx])

    out_meta = {k: np.asarray(v) for k, v in metadata.items()}
    return np.stack(seq_X).astype(np.float32), np.asarray(seq_y, dtype=np.float32), out_meta


def build_sequence_metadata(
    length: int,
    lookback: int,
    timestamps: Optional[Sequence[object]] = None,
    extra_metadata: Optional[Mapping[str, Sequence[object]]] = None,
) -> Dict[str, np.ndarray]:
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    if length < lookback:
        raise ValueError("Not enough rows to create even one sequence")

    end_indices = np.arange(lookback - 1, length)
    metadata: Dict[str, np.ndarray] = {
        "row_index_end": end_indices,
    }
    if timestamps is not None:
        timestamps_arr = np.asarray(list(timestamps), dtype=object)
        metadata["timestamp_end"] = timestamps_arr[end_indices]
    if extra_metadata:
        for key, values in extra_metadata.items():
            values_arr = np.asarray(list(values), dtype=object)
            metadata[key] = values_arr[end_indices]
    return metadata


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class WindowedSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, lookback: int):
        if len(X) != len(y):
            raise ValueError("X and y must have equal length")
        if len(X) < lookback:
            raise ValueError("Not enough rows to create even one sequence")
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y.astype(np.float32, copy=False))
        self.lookback = int(lookback)
        self.length = len(X) - self.lookback + 1

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start_idx = idx
        end_idx = idx + self.lookback
        sequence = self.X[start_idx:end_idx]
        target = self.y[end_idx - 1].unsqueeze(0)
        return sequence, target


@dataclass
class StandardTargetScaler:
    mean_: float
    scale_: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean_) / self.scale_).astype(np.float32, copy=False)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return (values * self.scale_ + self.mean_).astype(np.float32, copy=False)


def fit_target_scaler(values: np.ndarray, strategy: str = "none") -> Optional[StandardTargetScaler]:
    strategy = str(strategy).lower()
    if strategy in {"none", "", "null"}:
        return None
    if strategy == "standard":
        mean_ = float(np.mean(values))
        scale_ = float(np.std(values))
        if not np.isfinite(scale_) or scale_ < 1e-12:
            scale_ = 1.0
        return StandardTargetScaler(mean_=mean_, scale_=scale_)
    raise ValueError(f"Unsupported target scaling strategy: {strategy}")


def _initialize_module_weights(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(param)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif "bias" in name:
            nn.init.zeros_(param)
            if ("bias_ih" in name or "bias_hh" in name) and param.ndim == 1 and param.numel() % 4 == 0:
                hidden = param.numel() // 4
                param.data[hidden : 2 * hidden] = 1.0
        elif "weight" in name and param.ndim >= 2:
            nn.init.xavier_uniform_(param)
        elif "weight" in name and param.ndim == 1:
            nn.init.ones_(param)


class TemporalAdditiveAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.score_proj = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence: torch.Tensor, query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.score_proj(torch.tanh(self.key_proj(sequence) + self.query_proj(query).unsqueeze(1))).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        weights = self.dropout(weights)
        context = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        return context, weights


class LearnedAttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(sequence).squeeze(-1), dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        return pooled, weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0, max_len: int = 2048):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_sizes: Sequence[int]):
        super().__init__()
        kernels = [int(k) for k in kernel_sizes if int(k) >= 1]
        if not kernels:
            raise ValueError("kernel_sizes must contain at least one positive integer")
        self.kernel_sizes = kernels

    def _moving_average(self, x: torch.Tensor, kernel_size: int) -> torch.Tensor:
        pad_left = (kernel_size - 1) // 2
        pad_right = kernel_size // 2
        x_t = x.transpose(1, 2)
        padded = F.pad(x_t, (pad_left, pad_right), mode="replicate")
        trend = F.avg_pool1d(padded, kernel_size=kernel_size, stride=1)
        return trend.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        trends = [self._moving_average(x, kernel_size=k) for k in self.kernel_sizes]
        trend = torch.stack(trends, dim=0).mean(dim=0)
        seasonal = x - trend
        return seasonal, trend


def _infer_feature_grid(
    input_dim: int,
    grid_height: Optional[int] = None,
    grid_width: Optional[int] = None,
) -> Tuple[int, int]:
    if grid_height is not None and grid_width is not None:
        height = int(grid_height)
        width = int(grid_width)
        if height < 1 or width < 1:
            raise ValueError("grid_height and grid_width must be positive")
        if height * width < input_dim:
            raise ValueError("grid_height * grid_width must be >= input_dim")
        return height, width

    if grid_height is not None:
        height = int(grid_height)
        if height < 1:
            raise ValueError("grid_height must be positive")
        return height, int(math.ceil(input_dim / height))

    if grid_width is not None:
        width = int(grid_width)
        if width < 1:
            raise ValueError("grid_width must be positive")
        return int(math.ceil(input_dim / width)), width

    height = int(math.floor(math.sqrt(input_dim)))
    height = max(height, 1)
    width = int(math.ceil(input_dim / height))
    return height, width


def _expand_channels(hidden_channels: object, num_layers: int) -> List[int]:
    if isinstance(hidden_channels, Sequence) and not isinstance(hidden_channels, (str, bytes)):
        channels = [int(value) for value in hidden_channels]
        if not channels:
            raise ValueError("hidden_channels sequence must not be empty")
        return channels
    return [int(hidden_channels)] * int(num_layers)


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be positive")
        self.hidden_channels = int(hidden_channels)
        self.gates = nn.Conv2d(
            in_channels=int(input_channels) + self.hidden_channels,
            out_channels=4 * self.hidden_channels,
            kernel_size=int(kernel_size),
            padding="same",
            bias=True,
        )
        self.input_peephole = nn.Parameter(torch.zeros(1, self.hidden_channels, 1, 1))
        self.forget_peephole = nn.Parameter(torch.zeros(1, self.hidden_channels, 1, 1))
        self.output_peephole = nn.Parameter(torch.zeros(1, self.hidden_channels, 1, 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        with torch.no_grad():
            start = self.hidden_channels
            end = 2 * self.hidden_channels
            self.gates.bias[start:end].fill_(1.0)

    def init_state(
        self,
        batch_size: int,
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = (batch_size, self.hidden_channels, height, width)
        hidden = torch.zeros(shape, device=device, dtype=dtype)
        cell = torch.zeros(shape, device=device, dtype=dtype)
        return hidden, cell

    def forward(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gates = self.gates(torch.cat([x, hidden], dim=1))
        input_gate, forget_gate, candidate, output_gate = gates.chunk(4, dim=1)
        input_gate = torch.sigmoid(input_gate + self.input_peephole * cell)
        forget_gate = torch.sigmoid(forget_gate + self.forget_peephole * cell)
        candidate = torch.tanh(candidate)
        cell_next = forget_gate * cell + input_gate * candidate
        output_gate = torch.sigmoid(output_gate + self.output_peephole * cell_next)
        hidden_next = output_gate * torch.tanh(cell_next)
        return hidden_next, cell_next


class ConvLSTMRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_channels: int | Sequence[int] = 16,
        num_layers: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.1,
        dense_hidden: int = 64,
        grid_height: Optional[int] = None,
        grid_width: Optional[int] = None,
        include_last_raw: bool = True,
    ):
        super().__init__()
        channels = _expand_channels(hidden_channels, num_layers=int(num_layers))
        if any(channel < 1 for channel in channels):
            raise ValueError("hidden_channels must be positive")

        self.input_dim = int(input_dim)
        self.grid_height, self.grid_width = _infer_feature_grid(
            input_dim=self.input_dim,
            grid_height=grid_height,
            grid_width=grid_width,
        )
        self.grid_size = self.grid_height * self.grid_width
        self.include_last_raw = bool(include_last_raw)
        self.dropout = nn.Dropout(float(dropout))

        cells: List[ConvLSTMCell] = []
        in_channels = 1
        for hidden_channel in channels:
            cells.append(
                ConvLSTMCell(
                    input_channels=in_channels,
                    hidden_channels=hidden_channel,
                    kernel_size=int(kernel_size),
                )
            )
            in_channels = hidden_channel
        self.cells = nn.ModuleList(cells)

        head_in = channels[-1] * 2
        if self.include_last_raw:
            head_in += self.input_dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, int(dense_hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(dense_hidden), 1),
        )
        _initialize_module_weights(self.head)

    def _to_feature_grid(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, input_dim = x.shape
        if input_dim != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {input_dim}")
        pad_size = self.grid_size - self.input_dim
        if pad_size > 0:
            x = F.pad(x, (0, pad_size))
        return x.view(batch_size, seq_len, 1, self.grid_height, self.grid_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = self._to_feature_grid(x)
        batch_size, seq_len, _, height, width = sequence.shape

        for layer_idx, cell in enumerate(self.cells):
            hidden, cell_state = cell.init_state(
                batch_size,
                height,
                width,
                device=sequence.device,
                dtype=sequence.dtype,
            )
            outputs: List[torch.Tensor] = []
            for step_idx in range(seq_len):
                hidden, cell_state = cell(sequence[:, step_idx], hidden, cell_state)
                outputs.append(hidden)
            sequence = torch.stack(outputs, dim=1)
            if layer_idx < len(self.cells) - 1:
                sequence = self.dropout(sequence)

        last_hidden = sequence[:, -1]
        avg_pool = last_hidden.mean(dim=(2, 3))
        max_pool = last_hidden.amax(dim=(2, 3))
        features = [avg_pool, max_pool]
        if self.include_last_raw:
            features.append(x[:, -1, :])
        return self.head(torch.cat(features, dim=1))


class PSODeepConvLSTMRegressor(ConvLSTMRegressor):
    def __init__(
        self,
        input_dim: int,
        hidden_channels: int | Sequence[int] = 16,
        num_layers: int = 6,
        kernel_size: int = 3,
        dropout: float = 0.1,
        dense_hidden: int = 64,
        grid_height: Optional[int] = None,
        grid_width: Optional[int] = None,
        include_last_raw: bool = True,
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
            dense_hidden=dense_hidden,
            grid_height=grid_height,
            grid_width=grid_width,
            include_last_raw=include_last_raw,
        )


class RecurrentRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        rnn_type: str = "lstm",
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        dense_hidden: int = 64,
        bidirectional: bool = False,
    ):
        super().__init__()
        rnn_type = rnn_type.lower()
        if rnn_type not in {"lstm", "gru"}:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_directions = 2 if bidirectional else 1
        self.encoder = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )
        head_in = hidden_size * self.num_directions
        if dense_hidden and dense_hidden > 0:
            self.head = nn.Sequential(
                nn.Linear(head_in, dense_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dense_hidden, 1),
            )
        else:
            self.head = nn.Linear(head_in, 1)
        _initialize_module_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, hidden = self.encoder(x)
        if self.rnn_type == "lstm":
            hidden_state = hidden[0]
        else:
            hidden_state = hidden

        if self.bidirectional:
            final_hidden = torch.cat([hidden_state[-2], hidden_state[-1]], dim=1)
        else:
            final_hidden = hidden_state[-1]
        return self.head(final_hidden)


class LSTMAttentionRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        dense_hidden: int = 64,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )
        attn_dim = hidden_size * self.num_directions
        self.attention = TemporalAdditiveAttention(attn_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(attn_dim * 2),
            nn.Linear(attn_dim * 2, dense_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dense_hidden, 1),
        )
        _initialize_module_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, hidden = self.encoder(x)
        hidden_state = hidden[0]
        if self.bidirectional:
            final_hidden = torch.cat([hidden_state[-2], hidden_state[-1]], dim=1)
        else:
            final_hidden = hidden_state[-1]
        context, _ = self.attention(outputs, final_hidden)
        features = torch.cat([final_hidden, context], dim=1)
        return self.head(features)


class LSTMDecompositionRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        dense_hidden: int = 64,
        bidirectional: bool = False,
        decomposition_kernel_sizes: Sequence[int] = (5, 15, 31),
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.decomposition = SeriesDecomposition(decomposition_kernel_sizes)
        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.seasonal_encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.trend_encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )
        head_in = hidden_size * self.num_directions * 2 + input_dim * 2
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, dense_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dense_hidden, 1),
        )
        _initialize_module_weights(self)

    def _final_hidden(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if self.bidirectional:
            return torch.cat([hidden_state[-2], hidden_state[-1]], dim=1)
        return hidden_state[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seasonal, trend = self.decomposition(x)
        _, seasonal_hidden = self.seasonal_encoder(seasonal)
        _, trend_hidden = self.trend_encoder(trend)

        seasonal_hidden_state = seasonal_hidden[0]
        trend_hidden_state = trend_hidden[0]
        seasonal_repr = self._final_hidden(seasonal_hidden_state)
        trend_repr = self._final_hidden(trend_hidden_state)

        last_seasonal = seasonal[:, -1, :]
        last_trend = trend[:, -1, :]
        features = torch.cat([seasonal_repr, trend_repr, last_seasonal, last_trend], dim=1)
        return self.head(features)


class TransformerRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        dense_hidden: int = 64,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position_encoding = PositionalEncoding(d_model=d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        try:
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers,
                enable_nested_tensor=False,
            )
        except TypeError:
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pooling = LearnedAttentionPooling(d_model, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dense_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dense_hidden, 1),
        )
        _initialize_module_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.position_encoding(x)
        encoded = self.encoder(x)
        pooled, _ = self.pooling(encoded)
        return self.head(pooled)


def make_sequence_model(input_dim: int, config: Mapping[str, object]) -> nn.Module:
    model_type = str(config.get("model_type", "lstm")).lower()
    common_kwargs = {
        "input_dim": input_dim,
        "hidden_size": int(config.get("hidden_size", 64)),
        "num_layers": int(config.get("num_layers", 1)),
        "dropout": float(config.get("dropout", 0.0)),
        "dense_hidden": int(config.get("dense_hidden", 64)),
        "bidirectional": bool(config.get("bidirectional", False)),
    }

    if model_type in {"lstm", "gru"}:
        return RecurrentRegressor(
            input_dim=input_dim,
            rnn_type=model_type,
            hidden_size=common_kwargs["hidden_size"],
            num_layers=common_kwargs["num_layers"],
            dropout=common_kwargs["dropout"],
            dense_hidden=common_kwargs["dense_hidden"],
            bidirectional=common_kwargs["bidirectional"],
        )
    if model_type == "lstm_attention":
        return LSTMAttentionRegressor(**common_kwargs)
    if model_type in {"lstm_decomposition", "dlstm"}:
        return LSTMDecompositionRegressor(
            **common_kwargs,
            decomposition_kernel_sizes=tuple(config.get("decomposition_kernel_sizes", (5, 15, 30, 60))),
        )
    if model_type in {"transformer", "autoformer", "reformer", "informer", "fedformer"}:
        return TransformerRegressor(
            input_dim=input_dim,
            d_model=int(config.get("d_model", 128)),
            nhead=int(config.get("nhead", 4)),
            num_layers=int(config.get("num_layers", 2)),
            dim_feedforward=int(config.get("dim_feedforward", 256)),
            dropout=float(config.get("dropout", 0.1)),
            dense_hidden=int(config.get("dense_hidden", 64)),
        )
    if model_type == "convlstm":
        return ConvLSTMRegressor(
            input_dim=input_dim,
            hidden_channels=config.get("hidden_channels", config.get("hidden_size", 16)),
            num_layers=int(config.get("num_layers", 2)),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=float(config.get("dropout", 0.1)),
            dense_hidden=int(config.get("dense_hidden", 64)),
            grid_height=config.get("grid_height"),  # type: ignore[arg-type]
            grid_width=config.get("grid_width"),  # type: ignore[arg-type]
            include_last_raw=bool(config.get("include_last_raw", True)),
        )
    if model_type == "pso_deep_convlstm":
        return PSODeepConvLSTMRegressor(
            input_dim=input_dim,
            hidden_channels=config.get("hidden_channels", config.get("hidden_size", 16)),
            num_layers=int(config.get("num_layers", 6)),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=float(config.get("dropout", 0.1)),
            dense_hidden=int(config.get("dense_hidden", 64)),
            grid_height=config.get("grid_height"),  # type: ignore[arg-type]
            grid_width=config.get("grid_width"),  # type: ignore[arg-type]
            include_last_raw=bool(config.get("include_last_raw", True)),
        )

    raise ValueError(f"Unsupported model_type: {model_type}")


def make_recurrent_model(input_dim: int, config: Mapping[str, object]) -> nn.Module:
    return make_sequence_model(input_dim=input_dim, config=config)


def make_optimizer(model: nn.Module, config: Mapping[str, object]) -> torch.optim.Optimizer:
    optimizer_name = str(config.get("optimizer", "adam")).lower()
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, object],
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    scheduler_name = str(config.get("scheduler", "none")).lower()
    if scheduler_name in {"none", "", "null"}:
        return None
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(config.get("scheduler_factor", 0.5)),
            patience=int(config.get("scheduler_patience", 2)),
            min_lr=float(config.get("scheduler_min_lr", 1e-6)),
        )
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config.get("max_epochs", 20)),
            eta_min=float(config.get("scheduler_min_lr", 1e-6)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def _progress(iterable, disable: bool = False, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, disable=disable, **kwargs)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
    clip_grad_norm: Optional[float] = None,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    scaler_enabled = device.type == "cuda" and use_amp
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    iterator = _progress(loader, desc="train", leave=False, disable=(tqdm is None))
    for batch_X, batch_y in iterator:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda" and use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                preds = model(batch_X)
                loss = criterion(preds, batch_y)
            scaler.scale(loss).backward()
            if clip_grad_norm is not None and clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            if clip_grad_norm is not None and clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()

        batch_size = batch_X.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_items += batch_size

    return total_loss / max(total_items, 1)


@torch.no_grad()
def predict_batches(
    model: nn.Module,
    loader: Optional[DataLoader],
    criterion: Optional[nn.Module],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    if loader is None:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32), None

    model.eval()
    preds_list = []
    target_list = []
    total_loss = 0.0
    total_items = 0

    iterator = _progress(loader, desc="eval", leave=False, disable=(tqdm is None))
    for batch_X, batch_y in iterator:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        preds = model(batch_X)
        preds_list.append(preds.detach().cpu().numpy().reshape(-1))
        target_list.append(batch_y.detach().cpu().numpy().reshape(-1))
        if criterion is not None:
            loss = criterion(preds, batch_y)
            batch_size = batch_X.size(0)
            total_loss += float(loss.detach().cpu()) * batch_size
            total_items += batch_size

    predictions = np.concatenate(preds_list) if preds_list else np.array([], dtype=np.float32)
    targets = np.concatenate(target_list) if target_list else np.array([], dtype=np.float32)
    mean_loss = (total_loss / total_items) if criterion is not None and total_items > 0 else None
    return predictions, targets, mean_loss


def build_loaders(
    train_X: np.ndarray,
    train_y: np.ndarray,
    valid_X: Optional[np.ndarray],
    valid_y: Optional[np.ndarray],
    test_X: np.ndarray,
    test_y: np.ndarray,
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    train_loader = DataLoader(
        SequenceDataset(train_X, train_y),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    valid_loader: Optional[DataLoader]
    if valid_X is not None and valid_y is not None:
        valid_loader = DataLoader(
            SequenceDataset(valid_X, valid_y),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
    else:
        valid_loader = None
    test_loader = DataLoader(
        SequenceDataset(test_X, test_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, valid_loader, test_loader


def build_loaders_from_datasets(
    train_dataset: Dataset,
    valid_dataset: Optional[Dataset],
    test_dataset: Dataset,
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    valid_loader: Optional[DataLoader]
    if valid_dataset is not None:
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
    else:
        valid_loader = None
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, valid_loader, test_loader


@dataclass
class SequenceExperimentArtifacts:
    result_row: Dict[str, object]
    history: pd.DataFrame
    valid_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    split_metadata: Dict[str, object]


def run_sequence_experiment(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    horizon: int,
    config: Mapping[str, object],
    device: Optional[torch.device] = None,
) -> SequenceExperimentArtifacts:
    cfg = copy.deepcopy(dict(config))
    device = device or auto_select_device(str(cfg.get("device", "auto")))
    lookback = int(cfg.get("lookback", 32))
    batch_size = int(cfg.get("batch_size", 256))
    num_workers = int(cfg.get("num_workers", 0))
    max_epochs = int(cfg.get("max_epochs", 20))
    patience = int(cfg.get("patience", 5))
    use_amp = bool(cfg.get("mixed_precision", True))
    random_seed = int(cfg.get("seed", 42))
    loss_name = str(cfg.get("loss", "mse")).lower()
    clip_grad_norm = cfg.get("clip_grad_norm")
    clip_grad_norm = float(clip_grad_norm) if clip_grad_norm is not None else None
    early_stopping_min_delta = float(cfg.get("early_stopping_min_delta", 0.0))
    target_scaling = str(cfg.get("target_scaling", "none")).lower()
    sequence_dataset_mode = str(cfg.get("sequence_dataset_mode", "lazy")).lower()

    seed_everything(random_seed)

    split = make_time_split(
        frame,
        split_config=cfg.get("split_config"),
        train_frac=float(cfg.get("train_frac", 0.7)),
        valid_frac=float(cfg.get("valid_frac", 0.15)),
        purge_bars=max(int(cfg.get("purge_bars", horizon)), horizon),
    )

    target_col = f"target_delta_h{horizon}"
    X = frame[list(feature_cols)].replace([np.inf, -np.inf], np.nan)
    y = frame[target_col].astype(float).to_numpy(dtype=np.float32)

    train_frame = frame.iloc[split.train_idx].reset_index(drop=True)
    valid_frame = frame.iloc[split.valid_idx].reset_index(drop=True)
    test_frame = frame.iloc[split.test_idx].reset_index(drop=True)
    has_valid = len(valid_frame) > 0
    early_stopping_enabled = bool(cfg.get("early_stopping", True)) and has_valid

    X_train_raw = X.iloc[split.train_idx].reset_index(drop=True)
    X_valid_raw = X.iloc[split.valid_idx].reset_index(drop=True)
    X_test_raw = X.iloc[split.test_idx].reset_index(drop=True)

    y_train = y[split.train_idx]
    y_valid = y[split.valid_idx]
    y_test = y[split.test_idx]

    imputer, scaler = fit_feature_preprocessor(X_train_raw)
    X_train = transform_features(X_train_raw, imputer, scaler)
    X_valid = transform_features(X_valid_raw, imputer, scaler) if has_valid else None
    X_test = transform_features(X_test_raw, imputer, scaler)

    _ = build_sequence_metadata(
        len(train_frame),
        lookback=lookback,
        timestamps=train_frame["datetime"].tolist(),
        extra_metadata={"contract_symbol": train_frame["contract_symbol"].tolist()},
    )
    valid_meta = (
        build_sequence_metadata(
            len(valid_frame),
            lookback=lookback,
            timestamps=valid_frame["datetime"].tolist(),
            extra_metadata={"contract_symbol": valid_frame["contract_symbol"].tolist()},
        )
        if has_valid
        else {
            "timestamp_end": np.array([], dtype=object),
            "contract_symbol": np.array([], dtype=object),
        }
    )
    test_meta = build_sequence_metadata(
        len(test_frame),
        lookback=lookback,
        timestamps=test_frame["datetime"].tolist(),
        extra_metadata={"contract_symbol": test_frame["contract_symbol"].tolist()},
    )

    train_seq_y = y_train[lookback - 1 :]
    valid_seq_y = y_valid[lookback - 1 :] if has_valid else np.array([], dtype=np.float32)
    test_seq_y = y_test[lookback - 1 :]

    target_scaler = fit_target_scaler(train_seq_y, strategy=target_scaling)
    if target_scaler is not None:
        y_train_scaled = target_scaler.transform(y_train)
        y_valid_scaled = target_scaler.transform(y_valid) if has_valid else None
        y_test_scaled = target_scaler.transform(y_test)
    else:
        y_train_scaled = y_train
        y_valid_scaled = y_valid if has_valid else None
        y_test_scaled = y_test

    if sequence_dataset_mode == "lazy":
        train_dataset = WindowedSequenceDataset(X_train, y_train_scaled, lookback=lookback)
        valid_dataset = (
            WindowedSequenceDataset(X_valid, y_valid_scaled, lookback=lookback)
            if has_valid and X_valid is not None and y_valid_scaled is not None
            else None
        )
        test_dataset = WindowedSequenceDataset(X_test, y_test_scaled, lookback=lookback)
        train_loader, valid_loader, test_loader = build_loaders_from_datasets(
            train_dataset,
            valid_dataset,
            test_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    elif sequence_dataset_mode == "materialized":
        train_seq_X, train_seq_y_scaled, _ = build_sequence_arrays(
            X_train,
            y_train_scaled,
            lookback=lookback,
            timestamps=train_frame["datetime"].tolist(),
            extra_metadata={"contract_symbol": train_frame["contract_symbol"].tolist()},
        )
        if has_valid and X_valid is not None and y_valid_scaled is not None:
            valid_seq_X, valid_seq_y_scaled, _ = build_sequence_arrays(
                X_valid,
                y_valid_scaled,
                lookback=lookback,
                timestamps=valid_frame["datetime"].tolist(),
                extra_metadata={"contract_symbol": valid_frame["contract_symbol"].tolist()},
            )
        else:
            valid_seq_X = None
            valid_seq_y_scaled = None
        test_seq_X, test_seq_y_scaled, _ = build_sequence_arrays(
            X_test,
            y_test_scaled,
            lookback=lookback,
            timestamps=test_frame["datetime"].tolist(),
            extra_metadata={"contract_symbol": test_frame["contract_symbol"].tolist()},
        )
        train_loader, valid_loader, test_loader = build_loaders(
            train_seq_X,
            train_seq_y_scaled,
            valid_seq_X,
            valid_seq_y_scaled,
            test_seq_X,
            test_seq_y_scaled,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    else:
        raise ValueError(f"Unsupported sequence_dataset_mode: {sequence_dataset_mode}")

    model = make_sequence_model(input_dim=X_train.shape[-1], config=cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    criterion = nn.MSELoss() if loss_name == "mse" else nn.SmoothL1Loss(beta=float(cfg.get("huber_beta", 1.0)))
    parameter_count = count_trainable_parameters(model)

    history_rows: List[Dict[str, object]] = []
    best_state = None
    best_valid_rmse = math.inf
    best_epoch = -1
    epochs_without_improvement = 0

    epoch_iterator = _progress(
        range(1, max_epochs + 1),
        desc=f"{cfg.get('experiment_name', cfg.get('model_type', 'rnn'))}_h{horizon}",
        leave=True,
        disable=(tqdm is None),
    )

    for epoch in epoch_iterator:
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            clip_grad_norm=clip_grad_norm,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])

        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": current_lr,
        }
        if has_valid:
            valid_pred_scaled, valid_true_scaled, valid_loss = predict_batches(model, valid_loader, criterion, device)
            if target_scaler is not None:
                valid_pred = target_scaler.inverse_transform(valid_pred_scaled)
                valid_true = target_scaler.inverse_transform(valid_true_scaled)
            else:
                valid_pred = valid_pred_scaled
                valid_true = valid_true_scaled
            valid_metrics = regression_metrics(valid_true, valid_pred)
            history_row["valid_loss"] = valid_loss
            history_row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
            history_rows.append(history_row)

            current_rmse = float(valid_metrics["rmse"])
            if early_stopping_enabled:
                if current_rmse < (best_valid_rmse - early_stopping_min_delta):
                    best_valid_rmse = current_rmse
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
            else:
                best_epoch = epoch
                if current_rmse < best_valid_rmse:
                    best_valid_rmse = current_rmse

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(current_rmse)
                else:
                    scheduler.step()

            if tqdm is not None:
                epoch_iterator.set_postfix(
                    {
                        "valid_rmse": f"{current_rmse:.6f}",
                        "best_rmse": f"{best_valid_rmse:.6f}",
                        "lr": f"{current_lr:.2e}",
                        "epoch": epoch,
                    }
                )

            if early_stopping_enabled and epochs_without_improvement >= patience:
                break
        else:
            history_row["valid_loss"] = np.nan
            history_row.update({f"valid_{k}": v for k, v in empty_regression_metrics().items()})
            history_rows.append(history_row)
            best_epoch = epoch

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(train_loss)
                else:
                    scheduler.step()

            if tqdm is not None:
                epoch_iterator.set_postfix(
                    {
                        "train_loss": f"{train_loss:.6f}",
                        "lr": f"{current_lr:.2e}",
                        "epoch": epoch,
                    }
                )

    if early_stopping_enabled and best_state is not None:
        model.load_state_dict(best_state)

    if has_valid:
        valid_pred_scaled, valid_true_scaled, valid_loss = predict_batches(model, valid_loader, criterion, device)
    else:
        valid_pred_scaled = np.array([], dtype=np.float32)
        valid_true_scaled = np.array([], dtype=np.float32)
        valid_loss = None
    test_pred_scaled, test_true_scaled, test_loss = predict_batches(model, test_loader, criterion, device)
    if target_scaler is not None and has_valid:
        valid_pred = target_scaler.inverse_transform(valid_pred_scaled)
        valid_true = target_scaler.inverse_transform(valid_true_scaled)
    else:
        valid_pred = valid_pred_scaled
        valid_true = valid_true_scaled
    if target_scaler is not None:
        test_pred = target_scaler.inverse_transform(test_pred_scaled)
        test_true = target_scaler.inverse_transform(test_true_scaled)
    else:
        test_pred = test_pred_scaled
        test_true = test_true_scaled
    valid_metrics = regression_metrics(valid_true, valid_pred) if has_valid else empty_regression_metrics()
    test_metrics = regression_metrics(test_true, test_pred)

    valid_predictions = (
        pd.DataFrame(
            {
                "datetime": pd.to_datetime(valid_meta["timestamp_end"]),
                "contract_symbol": valid_meta["contract_symbol"],
                "y_true": valid_true,
                "y_pred": valid_pred,
                "horizon": horizon,
                "experiment_name": str(cfg.get("experiment_name", cfg.get("model_type", "rnn"))),
                "split": "valid",
            }
        )
        if has_valid
        else pd.DataFrame()
    )
    test_predictions = pd.DataFrame(
        {
            "datetime": pd.to_datetime(test_meta["timestamp_end"]),
            "contract_symbol": test_meta["contract_symbol"],
            "y_true": test_true,
            "y_pred": test_pred,
            "horizon": horizon,
            "experiment_name": str(cfg.get("experiment_name", cfg.get("model_type", "rnn"))),
            "split": "test",
        }
    )

    result_row: Dict[str, object] = {
        "horizon": horizon,
        "experiment_name": str(cfg.get("experiment_name", cfg.get("model_type", "rnn"))),
        "model_type": str(cfg.get("model_type", "rnn")),
        "lookback": lookback,
        "hidden_size": int(cfg.get("hidden_size", 64)),
        "num_layers": int(cfg.get("num_layers", 1)),
        "dropout": float(cfg.get("dropout", 0.0)),
        "dense_hidden": int(cfg.get("dense_hidden", 64)),
        "bidirectional": bool(cfg.get("bidirectional", False)),
        "batch_size": batch_size,
        "lr": float(cfg.get("lr", 1e-3)),
        "weight_decay": float(cfg.get("weight_decay", 0.0)),
        "optimizer": str(cfg.get("optimizer", "adam")),
        "scheduler": str(cfg.get("scheduler", "none")),
        "loss": loss_name,
        "target_scaling": target_scaling,
        "sequence_dataset_mode": sequence_dataset_mode,
        "device": str(device),
        "parameter_count": parameter_count,
        "max_epochs": max_epochs,
        "best_epoch": best_epoch,
        "early_stopping_enabled": early_stopping_enabled,
        "patience": patience,
        "train_sequences": len(train_seq_y),
        "valid_sequences": len(valid_seq_y),
        "test_sequences": len(test_seq_y),
        "valid_loss": float(valid_loss) if valid_loss is not None else np.nan,
        "test_loss": test_loss,
        "clip_grad_norm": clip_grad_norm,
        "early_stopping_min_delta": early_stopping_min_delta,
    }
    for extra_key in [
        "d_model",
        "nhead",
        "dim_feedforward",
        "hidden_channels",
        "kernel_size",
        "grid_height",
        "grid_width",
        "include_last_raw",
        "decomposition_kernel_sizes",
        "fusion_hidden",
        "autoformer_top_k",
        "bucket_size",
        "num_hashes",
        "num_buckets",
        "informer_factor",
        "distil",
        "freq_top_k",
    ]:
        if extra_key in cfg:
            result_row[extra_key] = cfg[extra_key]
    result_row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
    result_row.update({f"test_{k}": v for k, v in test_metrics.items()})

    split_metadata = dict(split.metadata)
    split_metadata.update(
        {
            "lookback": lookback,
            "sequence_dataset_mode": sequence_dataset_mode,
            "train_sequence_rows": len(train_seq_y),
            "valid_sequence_rows": len(valid_seq_y),
            "test_sequence_rows": len(test_seq_y),
        }
    )

    return SequenceExperimentArtifacts(
        result_row=result_row,
        history=pd.DataFrame(history_rows),
        valid_predictions=valid_predictions,
        test_predictions=test_predictions,
        split_metadata=split_metadata,
    )


def run_experiment_suite(
    frames_by_horizon: Mapping[int, pd.DataFrame],
    feature_cols: Sequence[str],
    horizons: Sequence[int],
    experiments: Sequence[Mapping[str, object]],
    base_config: Optional[Mapping[str, object]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    base = dict(base_config or {})
    device = device or auto_select_device(str(base.get("device", "auto")))

    result_rows: List[Dict[str, object]] = []
    prediction_frames: List[pd.DataFrame] = []
    split_frames: List[pd.DataFrame] = []
    histories: Dict[str, pd.DataFrame] = {}

    for horizon in horizons:
        if int(horizon) not in frames_by_horizon:
            raise KeyError(f"Missing prepared frame for horizon={horizon}")
        horizon_frame = frames_by_horizon[int(horizon)]
        for exp in experiments:
            merged = dict(base)
            merged.update(dict(exp))
            name = str(merged.get("experiment_name", merged.get("model_type", "rnn")))
            artifact = run_sequence_experiment(
                frame=horizon_frame,
                feature_cols=feature_cols,
                horizon=int(horizon),
                config=merged,
                device=device,
            )
            result_rows.append(artifact.result_row)
            prediction_frames.append(artifact.valid_predictions)
            prediction_frames.append(artifact.test_predictions)
            split_frames.append(pd.DataFrame([artifact.split_metadata | {"horizon": horizon, "experiment_name": name}]))
            histories[f"{name}_h{horizon}"] = artifact.history

    results = pd.DataFrame(result_rows).sort_values(["horizon", "valid_rmse", "test_rmse"]).reset_index(drop=True)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    split_table = pd.concat(split_frames, ignore_index=True) if split_frames else pd.DataFrame()
    return results, predictions, split_table, histories


def save_json(payload: Mapping[str, object], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def cartesian_experiment_grid(
    base_config: Mapping[str, object],
    search_space: Mapping[str, Sequence[object]],
    experiment_name_prefix: str,
) -> List[Dict[str, object]]:
    keys = list(search_space.keys())
    values = [list(search_space[key]) for key in keys]
    configs: List[Dict[str, object]] = []
    for idx, combo in enumerate(itertools.product(*values), start=1):
        cfg = dict(base_config)
        cfg.update(dict(zip(keys, combo)))
        cfg["experiment_name"] = f"{experiment_name_prefix}_{idx:03d}"
        configs.append(cfg)
    return configs


def random_experiment_grid(
    base_config: Mapping[str, object],
    search_space: Mapping[str, Sequence[object]],
    experiment_name_prefix: str,
    n_samples: int,
    seed: int = 42,
) -> List[Dict[str, object]]:
    full_grid = cartesian_experiment_grid(base_config, search_space, experiment_name_prefix)
    if n_samples >= len(full_grid):
        return full_grid
    rng = random.Random(seed)
    sampled = rng.sample(full_grid, n_samples)
    for idx, cfg in enumerate(sampled, start=1):
        cfg["experiment_name"] = f"{experiment_name_prefix}_{idx:03d}"
    return sampled


def evaluate_prediction_table(
    predictions: pd.DataFrame,
    group_cols: Sequence[str] = ("horizon", "split"),
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    if predictions.empty:
        return pd.DataFrame()
    for keys, group in predictions.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: key for col, key in zip(group_cols, keys)}
        metrics = regression_metrics(group["y_true"].to_numpy(), group["y_pred"].to_numpy())
        row["rows"] = int(len(group))
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def make_ensemble_predictions(
    predictions: pd.DataFrame,
    experiment_names: Sequence[str],
    ensemble_name: str = "ensemble_mean",
) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    members = set(experiment_names)
    subset = predictions[predictions["experiment_name"].isin(members)].copy()
    if subset.empty:
        return pd.DataFrame()

    group_cols = ["datetime", "contract_symbol", "horizon", "split"]
    ensemble = (
        subset.groupby(group_cols, as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_pred=("y_pred", "mean"),
            member_count=("experiment_name", "nunique"),
        )
    )
    ensemble["experiment_name"] = ensemble_name
    return ensemble
