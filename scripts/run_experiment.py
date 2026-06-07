"""End-to-end runner for a single experiment.

Usage
-----
    python scripts/run_experiment.py --edge-builder granger --epochs 20

This trains the model on the first walk-forward fold and reports test metrics.
Use `benchmark_edges.py` for the full Phase 2 ablation across edge strategies.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import json
from torch.utils.data import DataLoader

# Make the project importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_meta import save_run_metadata
from config import default_config
from data import load_ohlcv, build_node_features, GraphSnapshotDataset
from data.dataset import collate_snapshots
from graph import GrangerEdgeBuilder, CorrelationEdgeBuilder, LearnableAdjacency
from models import DynamicGraphForecaster
from training import Trainer, walk_forward_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_edge_builder(name: str, cfg, num_nodes: int, embed_dim: int):
    """Factory for edge builders."""
    if name == "granger":
        return GrangerEdgeBuilder(cfg.graph)
    if name == "correlation":
        return CorrelationEdgeBuilder(cfg.graph)
    if name == "learnable":
        # Construction time only — actual nn.Module is wired into the model later.
        return LearnableAdjacency(cfg.graph, embed_dim=embed_dim, num_nodes=num_nodes)
    raise ValueError(f"Unknown edge builder: {name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--edge-builder", choices=["granger", "correlation", "learnable"], default="granger")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--loss", choices=["mse", "ic_weighted"], default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = default_config()
    cfg.graph.builder = args.edge_builder
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.seed is not None:
        cfg.training.seed = args.seed
    if args.loss is not None:
        cfg.training.loss = args.loss
    cfg.logging.use_wandb = args.use_wandb

    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    # Save run metadata BEFORE training starts so even crashed runs leave a trail.
    run_dir = f"./checkpoints/{cfg.logging.run_id}"
    save_run_metadata(cfg, run_dir)
    logger.info("Run metadata saved to %s/meta.json", run_dir)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    ohlcv, dates, tickers = load_ohlcv(
        tickers=cfg.data.tickers,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        interval=cfg.data.interval,
    )
    features, feature_names = build_node_features(ohlcv, cfg.features)
    N = features.shape[1]
    F_dim = features.shape[2]

    # Targets: next-step log return (already in features as feature[0]).
    targets = features[..., 0]
    logger.info("Universe: %d tickers; features: %s", N, feature_names)

    # ------------------------------------------------------------------
    # Walk-forward fold (use the first one for a single-experiment run)
    # ------------------------------------------------------------------
    folds = walk_forward_splits(
        total_length=features.shape[0],
        train_window=cfg.training.train_window_days,
        val_window=cfg.training.val_window_days,
        test_window=cfg.training.test_window_days,
        step=cfg.training.step_days,
    )
    if not folds:
        raise RuntimeError("Not enough data for a single walk-forward fold.")
    fold = folds[0]
    logger.info(
        "Using fold 0: train [%d, %d), val [%d, %d), test [%d, %d)",
        fold.train_start, fold.train_end,
        fold.val_start, fold.val_end,
        fold.test_start, fold.test_end,
    )

    # ------------------------------------------------------------------
    # Edge builder + datasets
    # ------------------------------------------------------------------
    edge_builder = build_edge_builder(cfg.graph.builder, cfg, num_nodes=N, embed_dim=F_dim)

    train_ds = GraphSnapshotDataset(
        features=features, targets=targets, edge_builder=edge_builder,
        temporal_window=cfg.model.temporal_window, edge_window=cfg.graph.edge_window,
        valid_indices=list(fold.train_indices()),
    )
    val_ds = GraphSnapshotDataset(
        features=features, targets=targets, edge_builder=edge_builder,
        temporal_window=cfg.model.temporal_window, edge_window=cfg.graph.edge_window,
        valid_indices=list(fold.val_indices()),
    )
    test_ds = GraphSnapshotDataset(
        features=features, targets=targets, edge_builder=edge_builder,
        temporal_window=cfg.model.temporal_window, edge_window=cfg.graph.edge_window,
        valid_indices=list(fold.test_indices()),
    )

    logger.info("Snapshot counts — train %d  val %d  test %d", len(train_ds), len(val_ds), len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True,
                              collate_fn=collate_snapshots, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False,
                            collate_fn=collate_snapshots, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False,
                             collate_fn=collate_snapshots, num_workers=0)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = DynamicGraphForecaster(
        node_feature_dim=F_dim,
        num_nodes=N,
        model_cfg=cfg.model,
        graph_cfg=cfg.graph,
    )
    if cfg.graph.builder == "learnable":
        # Re-use the same parametric module so gradients flow back into adjacency.
        assert isinstance(edge_builder, LearnableAdjacency)
        model.attach_learnable_adjacency(edge_builder)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    trainer = Trainer(model=model, optimizer=optimizer, train_cfg=cfg.training, log_cfg=cfg.logging)

    run_name = args.run_name or f"{cfg.graph.builder}_seed{cfg.training.seed}"
    logger.info("Starting training: %s", run_name)
    fit_out = trainer.fit(train_loader, val_loader, run_name=run_name)
    logger.info("Best val IC: %.4f", fit_out["best_val_ic"])

    test_metrics = trainer.evaluate(test_loader)
    logger.info("Test metrics — IC %.4f  ICIR %.3f  Sharpe %.3f",
                test_metrics["ic"], test_metrics["icir"], test_metrics["sharpe"])
    # Persist results next to the checkpoint
    results_dir = f"./results/{cfg.logging.run_id}"
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "single_run.json")
    with open(results_path, "w") as f:
        json.dump({
            "run_id": cfg.logging.run_id,
            "edge_builder": cfg.graph.builder,
            "seed": cfg.training.seed,
            "best_val_ic": fit_out["best_val_ic"],
            "test_metrics": test_metrics,
            "history": fit_out["history"],
        }, f, indent=2, default=str)
    logger.info("Results saved to %s", results_path)


if __name__ == "__main__":
    main()
