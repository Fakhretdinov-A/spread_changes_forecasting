# Spread ML

Framework for collecting futures market data, analyzing spread candidates, building forecasting datasets, and training models for spread prediction between perpetual and dated futures.

## Overview

The project provides a full workflow for:

1. Collecting Binance futures data for perpetual and quarterly contracts.
2. Merging raw market, mark, funding, and index series into a modeling dataset.
3. Evaluating candidate spread definitions and selecting a target spread.
4. Training baseline and sequence models on time-based splits.
5. Saving run artifacts for analysis, comparison, and dashboarding.

Core workflows are configuration-driven and run through a CLI.

## Main capabilities

- Config-based collection, analysis, training, and dashboard launch
- Support for multiple spread definitions
- Feature engineering for spread history, rolling statistics, OHLC structure, volume, funding, and maturity
- Baseline models with scikit-learn, XGBoost, and LightGBM
- Sequence models with PyTorch, including recurrent, decomposition, transformer, and ConvLSTM variants
- Optional Optuna-based hyperparameter search
- Streamlit dashboard for browsing run artifacts

## Project structure

```text
app/
  configs/
    collect/
    analyze/
    train/
    dashboard/
  src/spread_ml/
    cli/          CLI commands
    config/       Pydantic schemas and config loaders
    core/         runtime, logging, artifact management
    data/         Binance client and collection pipeline
    domain/       analysis, preprocessing, split logic
    features/     feature group definitions
    training/     baseline and torch training pipelines
    dashboard/    Streamlit dashboard
  tests/
```

## Installation

```bash
cd app
poetry install
```

## CLI commands

All commands are available through the Poetry script `spread-ml`.

### 1. Collect data

```bash
poetry run spread-ml collect --config configs/collect/example.yaml
```

### 2. Analyze spread candidates

```bash
poetry run spread-ml analyze --config configs/analyze/example.yaml
```

### 3. Train models

```bash
poetry run spread-ml train --config configs/train/example.yaml
```

### 4. Launch dashboard

```bash
poetry run spread-ml dashboard --config configs/dashboard/example.yaml
```

## Configuration

The project uses YAML configs validated by Pydantic.

Available config groups:

- `configs/collect/` for data collection
- `configs/analyze/` for spread analysis and target selection
- `configs/train/` for training scenarios
- `configs/dashboard/` for the Streamlit dashboard

Useful training examples:

- `configs/train/example.yaml`
- `configs/train/all_baselines.yaml`
- `configs/train/all_model_test.yaml`
- `configs/train/arima_arimax_example.yaml`
- `configs/train/no_validation_example.yaml`
- `configs/train/smoke.yaml`

## Run artifacts

Each command writes outputs to:

```text
artifacts/<stage>/<run_id>/
```

Typical contents include:

- resolved config
- run metadata
- log files
- result tables
- prediction files
- split metadata
- training histories
- plots and analysis reports

For collection runs, raw downloaded files are also stored in the artifact tree.

## Models

The training pipeline supports:

- `ridge`, `lasso`, `elastic_net`
- `xgboost`, `lightgbm`, `random_forest`
- `arima`, `arimax`
- `lstm`
- `lstm_attention`, `lstm_decomposition`
- `transformer`
- additional frontier model aliases supported by the model factory

## Data and split logic

- Modeling is based on explicit temporal ordering.
- Collection, analysis, and training all use the same structured artifact workflow.
- Contract selection behavior is controlled through `contract_policy`.
- Training supports explicit time ranges and purge logic to reduce leakage around split boundaries.

## Quality checks

```bash
poetry run pytest
poetry run ruff check src tests
poetry run mypy src
```
