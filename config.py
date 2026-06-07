"""Central configuration for the dynamic graph forecasting project.

A single source of truth for hyperparameters. Using dataclasses keeps the config
serializable (asdict) and IDE-friendly while remaining trivial to override from a
script or YAML.
"""
import datetime as _dt
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    """OHLCV download and universe selection."""

    # Subset of S&P 500 used for prototyping. Replace with full constituents
    # (loaded from a CSV) for production runs.
    tickers: list[str] = field(
        default_factory=lambda: [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM",
            "V", "JNJ", "WMT", "PG", "MA", "HD", "DIS", "BAC", "XOM", "CVX",
            "PFE", "KO", "PEP", "MRK", "ABBV", "T", "VZ", "INTC", "CSCO",
            "ORCL", "CRM", "ADBE",
        ]
    )
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"
    interval: str = "1d"


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
@dataclass
class FeatureConfig:
    """Per-asset technical features computed from OHLCV."""

    use_log_returns: bool = True
    use_log_volume: bool = True
    rolling_vol_window: int = 20      # rolling std of returns
    rsi_window: int = 14
    momentum_windows: tuple[int, ...] = (5, 20)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------
@dataclass
class GraphConfig:
    """Edge-construction hyperparameters shared across builders."""

    builder: Literal["granger", "correlation", "learnable"] = "granger"

    # Rolling window over which edges are estimated (trading days).
    edge_window: int = 60

    # Granger
    granger_max_lag: int = 5
    granger_p_threshold: float = 0.05

    # Correlation
    corr_top_k: int = 8                # keep top-k incoming edges per node
    corr_min_abs: float = 0.2          # absolute correlation floor

    # Learnable adjacency
    learnable_top_k: int = 8
    learnable_temperature: float = 1.0


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """GATv2 + GRU + MLP head."""

    hidden_dim: int = 64
    num_gnn_layers: int = 2
    num_attention_heads: int = 4
    gnn_dropout: float = 0.2

    temporal_window: int = 20          # T in z_v(t) = GRU(h_v(t-T+1), ..., h_v(t))
    gru_layers: int = 1
    gru_dropout: float = 0.1

    mlp_hidden_dim: int = 32
    mlp_num_components: int = 4        # K in additive head, supports interpretability


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TrainingConfig:
    """Optimization and walk-forward validation."""

    batch_size: int = 32               # number of (graph, target) snapshots per batch
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    loss: Literal["mse", "ic_weighted"] = "ic_weighted"

    # Walk-forward splits
    train_window_days: int = 252 * 3   # ~3 years
    val_window_days: int = 63          # ~3 months
    test_window_days: int = 63
    step_days: int = 63                # how far to advance between folds

    early_stopping_patience: int = 5
    seed: int = 42
    device: str = "cuda"               # falls back to "cpu" at runtime if unavailable


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
@dataclass
class LoggingConfig:
    use_wandb: bool = False
    wandb_project: str = "dgnn-equity-forecasting"
    wandb_entity: str | None = None
    log_every_n_steps: int = 50
    checkpoint_dir: str = "./checkpoints"
    run_id: str = field(default_factory=lambda: _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def default_config() -> Config:
    """Build the default Config object."""
    return Config()
