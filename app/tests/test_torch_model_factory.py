from __future__ import annotations

import pytest

from spread_ml.config.models import ModelConfig

torch = pytest.importorskip("torch")

from spread_ml.training.torch_sequence import make_sequence_model  # noqa: E402


@pytest.mark.parametrize(
    "model_type",
    [
        "convlstm",
        "pso_deep_convlstm",
        "dlstm",
        "autoformer",
        "reformer",
        "informer",
        "fedformer",
    ],
)
def test_model_config_accepts_frontier_torch_types(model_type: str) -> None:
    cfg = ModelConfig(name=f"{model_type}_test", model_type=model_type)
    assert cfg.model_type == model_type


@pytest.mark.parametrize(
    ("model_type", "params"),
    [
        (
            "convlstm",
            {
                "hidden_channels": 4,
                "num_layers": 1,
                "kernel_size": 3,
                "grid_width": 5,
            },
        ),
        (
            "pso_deep_convlstm",
            {
                "hidden_channels": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "grid_width": 5,
            },
        ),
        (
            "dlstm",
            {
                "hidden_size": 8,
                "num_layers": 1,
                "dense_hidden": 8,
                "decomposition_kernel_sizes": [3],
                "fusion_hidden": 8,
            },
        ),
        (
            "autoformer",
            {
                "d_model": 16,
                "num_layers": 1,
                "dim_feedforward": 32,
                "dense_hidden": 8,
                "decomposition_kernel_sizes": [3],
                "autoformer_top_k": 2,
            },
        ),
        (
            "reformer",
            {
                "d_model": 16,
                "num_layers": 1,
                "dim_feedforward": 32,
                "dense_hidden": 8,
                "bucket_size": 4,
                "num_hashes": 2,
                "num_buckets": 4,
            },
        ),
        (
            "informer",
            {
                "d_model": 16,
                "num_layers": 1,
                "dim_feedforward": 32,
                "dense_hidden": 8,
                "informer_factor": 2,
                "distil": False,
            },
        ),
        (
            "fedformer",
            {
                "d_model": 16,
                "num_layers": 1,
                "dim_feedforward": 32,
                "dense_hidden": 8,
                "decomposition_kernel_sizes": [3],
                "freq_top_k": 4,
            },
        ),
    ],
)
def test_sequence_model_factory_forward_pass(model_type: str, params: dict[str, object]) -> None:
    model = make_sequence_model(input_dim=10, config={"model_type": model_type, **params})
    x = torch.randn(2, 8, 10)

    with torch.no_grad():
        y = model(x)

    assert tuple(y.shape) == (2, 1)
