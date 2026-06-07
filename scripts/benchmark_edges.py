"""Phase 2 deliverable: benchmark edge-formation strategies.

Runs the same training/eval pipeline three times — once per edge builder —
under matched conditions, then prints a comparison table.

Usage
-----
    python scripts/benchmark_edges.py --epochs 10

Output
------
A CSV at `./results/edge_benchmark.csv` and a console table:

    builder       | val_IC | test_IC | test_ICIR | test_Sharpe
    --------------+--------+---------+-----------+------------
    granger       | ...    | ...     | ...       | ...
    correlation   | ...    | ...     | ...       | ...
    learnable     | ...    | ...     | ...       | ...
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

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

EDGE_STRATEGIES = ("granger", "correlation", "learnable")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--output", type=str, default=None, help="Output CSV path. Defaults to ./results/<run_id>/edge_benchmark.csv")
    return p.parse_args()


def build_edge_builder(name: str, cfg, num_nodes: int, embed_dim: int):
    if name == "granger":
        return GrangerEdgeBuilder(cfg.graph)
    if name == "correlation":
        return CorrelationEdgeBuilder(cfg.graph)
    if name == "learnable":
        return LearnableAdjacency(cfg.graph, embed_dim=embed_dim, num_nodes=num_nodes)
    raise ValueError(name)


def run_single(strategy: str, cfg, features, targets, fold, seed: int) -> dict:
    cfg.graph.builder = strategy
    cfg.training.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = features.shape[1]
    F_dim = features.shape[2]

    edge_builder = build_edge_builder(strategy, cfg, num_nodes=N, embed_dim=F_dim)

    def make_ds(indices):
        return GraphSnapshotDataset(
            features=features, targets=targets, edge_builder=edge_builder,
            temporal_window=cfg.model.temporal_window, edge_window=cfg.graph.edge_window,
            valid_indices=list(indices),
        )

    train_ds = make_ds(fold.train_indices())
    val_ds = make_ds(fold.val_indices())
    test_ds = make_ds(fold.test_indices())

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True,
                              collate_fn=collate_snapshots)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False,
                            collate_fn=collate_snapshots)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False,
                             collate_fn=collate_snapshots)

    model = DynamicGraphForecaster(
        node_feature_dim=F_dim, num_nodes=N,
        model_cfg=cfg.model, graph_cfg=cfg.graph,
    )
    if strategy == "learnable":
        assert isinstance(edge_builder, LearnableAdjacency)
        model.attach_learnable_adjacency(edge_builder)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    trainer = Trainer(model=model, optimizer=optimizer, train_cfg=cfg.training, log_cfg=cfg.logging)
    fit_out = trainer.fit(train_loader, val_loader, run_name=f"{strategy}_seed{seed}")
    test_metrics = trainer.evaluate(test_loader)

    return {
        "strategy": strategy,
        "seed": seed,
        "val_ic": fit_out["best_val_ic"],
        "test_ic": test_metrics["ic"],
        "test_icir": test_metrics["icir"],
        "test_sharpe": test_metrics["sharpe"],
    }


def main() -> None:
    args = parse_args()
    cfg = default_config()
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    
    # Save metadata for the whole benchmark (all 3 strategies, all seeds)
    run_dir = f"./checkpoints/{cfg.logging.run_id}"
    save_run_metadata(cfg, run_dir, extra={
        "script": "benchmark_edges.py",
        "strategies": list(EDGE_STRATEGIES),
        "seeds": args.seeds,
    })
    logger.info("Run metadata saved to %s/meta.json", run_dir)

    # Load data ONCE — same for all strategies. This is critical for a fair benchmark.
    ohlcv, _dates, _tickers = load_ohlcv(
        tickers=cfg.data.tickers,
        start_date=cfg.data.start_date,
        end_date=cfg.data.end_date,
        interval=cfg.data.interval,
    )
    features, _ = build_node_features(ohlcv, cfg.features)
    targets = features[..., 0]

    folds = walk_forward_splits(
        total_length=features.shape[0],
        train_window=cfg.training.train_window_days,
        val_window=cfg.training.val_window_days,
        test_window=cfg.training.test_window_days,
        step=cfg.training.step_days,
    )
    if not folds:
        raise RuntimeError("Not enough data for a walk-forward fold.")
    fold = folds[0]

    rows: list[dict] = []
    for strategy in EDGE_STRATEGIES:
        for seed in args.seeds:
            logger.info("===== %s | seed %d =====", strategy, seed)
            row = run_single(strategy, cfg, features, targets, fold, seed)
            rows.append(row)
            logger.info(
                "%s seed=%d  val_IC=%.4f  test_IC=%.4f  ICIR=%.3f  Sharpe=%.3f",
                strategy, seed, row["val_ic"], row["test_ic"], row["test_icir"], row["test_sharpe"],
            )

    # Aggregate across seeds (mean) for the headline table.
    by_strategy: dict[str, list[dict]] = {s: [] for s in EDGE_STRATEGIES}
    for r in rows:
        by_strategy[r["strategy"]].append(r)

    print("\n===== Edge Strategy Benchmark =====")
    print(f"{'strategy':<14} | {'val_IC':>8} | {'test_IC':>8} | {'test_ICIR':>9} | {'test_Sharpe':>11}")
    print("-" * 64)
    for s in EDGE_STRATEGIES:
        rs = by_strategy[s]
        val_ic = float(np.mean([r["val_ic"] for r in rs]))
        test_ic = float(np.mean([r["test_ic"] for r in rs]))
        test_icir = float(np.nanmean([r["test_icir"] for r in rs]))
        test_sharpe = float(np.nanmean([r["test_sharpe"] for r in rs]))
        print(f"{s:<14} | {val_ic:>8.4f} | {test_ic:>8.4f} | {test_icir:>9.3f} | {test_sharpe:>11.3f}")

    output_path = args.output or f"./results/{cfg.logging.run_id}/edge_benchmark.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote per-seed results to %s", output_path)


if __name__ == "__main__":
    main()
