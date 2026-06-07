"""PyTorch dataset producing rolling graph snapshots.

Each item is a sequence of T graph snapshots ending at time t, paired with the
target return at t+1. A snapshot at time s consists of:

    - x_s    : node features, shape (N, F)
    - edge_index_s, edge_weight_s : graph topology at time s (built lazily)

The edge construction is delegated to an `EdgeBuilder` so that this class is
agnostic to the graph strategy (Granger / correlation / learnable).

Notes
-----
For learnable adjacency the edge_index/edge_weight returned here are placeholders;
the model itself rebuilds the graph from node embeddings each forward pass. The
dataset still returns the placeholder so the collation interface stays uniform.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from graph.base import EdgeBuilder, EdgeSnapshot


class GraphSnapshotDataset(Dataset):
    """Rolling-window snapshot dataset.

    Parameters
    ----------
    features : np.ndarray, shape (T, N, F)
        Node features over time.
    targets : np.ndarray, shape (T, N)
        Per-asset next-step return target. targets[t] is the value to predict from
        information available at time t (i.e. it equals r_{t+1} in our convention).
    edge_builder : EdgeBuilder
        Strategy for building per-time graph snapshots.
    temporal_window : int
        Number of historical snapshots T fed to the temporal encoder.
    edge_window : int
        Lookback used by the edge builder when estimating dependencies.
    valid_indices : sequence of int, optional
        Restrict the dataset to these end-times t. When None, every t for which
        a full temporal_window and a target r_{t+1} exist is used.
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        edge_builder: EdgeBuilder,
        temporal_window: int,
        edge_window: int,
        valid_indices: Sequence[int] | None = None,
    ):
        if features.ndim != 3:
            raise ValueError(f"features must be 3D, got {features.shape}")
        if targets.shape != features.shape[:2]:
            raise ValueError(
                f"targets shape {targets.shape} must match features[:2] {features.shape[:2]}"
            )

        self.features = torch.from_numpy(features).float()      # (T, N, F)
        self.targets = torch.from_numpy(targets).float()        # (T, N)
        self.edge_builder = edge_builder
        self.temporal_window = temporal_window
        self.edge_window = edge_window
        self.T, self.N, self.F = features.shape

        # Each item ends at time `t` where:
        #   - t - temporal_window + 1 >= 0   (have full history)
        #   - t - edge_window + 1 >= 0       (have full edge window for snapshot at t)
        #   - t + 1 < T                      (target r_{t+1} exists)
        min_t = max(temporal_window - 1, edge_window - 1)
        max_t = self.T - 2  # inclusive
        all_indices = list(range(min_t, max_t + 1))
        if valid_indices is None:
            self.indices = all_indices
        else:
            allowed = set(all_indices)
            self.indices = [t for t in valid_indices if t in allowed]

        # Edge cache: mapping t -> EdgeSnapshot. Built lazily.
        self._edge_cache: dict[int, EdgeSnapshot] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def _get_snapshot(self, t: int) -> EdgeSnapshot:
        snap = self._edge_cache.get(t)
        if snap is None:
            window = self.features[t - self.edge_window + 1 : t + 1].numpy()  # (W, N, F)
            snap = self.edge_builder.build(window, t=t)
            self._edge_cache[t] = snap
        return snap

    def __getitem__(self, idx: int) -> dict:
        t = self.indices[idx]

        # Temporal window of node features (T_window, N, F)
        x_seq = self.features[t - self.temporal_window + 1 : t + 1].clone()

        # Single graph snapshot at t (Granger/correlation reuse it across the temporal
        # window — this is consistent with how DSF-GNN and THGNN apply their dynamic
        # graphs: the topology at t is the topology used to encode that t).
        snap = self._get_snapshot(t)

        # Target r_{t+1}
        y = self.targets[t + 1].clone()  # (N,)

        return {
            "x_seq": x_seq,                               # (T_w, N, F)
            "edge_index": snap.edge_index,                # (2, E)
            "edge_weight": snap.edge_weight,              # (E,)
            "y": y,                                       # (N,)
            "t": torch.tensor(t, dtype=torch.long),
        }


def collate_snapshots(batch: list[dict]) -> dict:
    """Stack a list of dataset items into a batched dict.

    Edge tensors have variable size E so we keep them as lists; the model handles
    each item in the batch sequentially or via PyG `Batch` (see trainer).
    """
    out = {
        "x_seq": torch.stack([b["x_seq"] for b in batch], dim=0),     # (B, T_w, N, F)
        "edge_index": [b["edge_index"] for b in batch],
        "edge_weight": [b["edge_weight"] for b in batch],
        "y": torch.stack([b["y"] for b in batch], dim=0),             # (B, N)
        "t": torch.stack([b["t"] for b in batch], dim=0),
    }
    return out
