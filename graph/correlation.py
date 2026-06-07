"""Pearson-correlation edge construction with top-k sparsification.

For each node v, we keep the top-k other assets by absolute Pearson correlation
of returns over the rolling window, provided correlation magnitude exceeds a floor.
Edges are directed (incoming to v) so the convention matches the Granger builder,
even though the underlying relation is symmetric.

Edge weight is the absolute correlation, in [0, 1].
"""
from __future__ import annotations

import numpy as np
import torch

from config import GraphConfig
from .base import EdgeBuilder, EdgeSnapshot


class CorrelationEdgeBuilder(EdgeBuilder):
    """Top-k absolute-correlation edge builder."""

    def __init__(self, cfg: GraphConfig, return_feature_index: int = 0):
        self.cfg = cfg
        self.return_feature_index = return_feature_index

    def build(self, window: np.ndarray, t: int) -> EdgeSnapshot:
        _, N, _ = window.shape
        returns = window[:, :, self.return_feature_index]  # (W, N)

        # Standardise columns; guard against zero variance.
        mu = returns.mean(axis=0, keepdims=True)
        sigma = returns.std(axis=0, keepdims=True)
        sigma_safe = np.where(sigma > 1e-12, sigma, 1.0)
        z = (returns - mu) / sigma_safe
        # If a column was constant force its correlations to zero.
        z[:, sigma[0] <= 1e-12] = 0.0

        corr = (z.T @ z) / returns.shape[0]  # (N, N)  — biased Pearson (ddof=0 std → divide by W)
        np.fill_diagonal(corr, 0.0)
        abs_corr = np.abs(corr)

        k = min(self.cfg.corr_top_k, N - 1)
        sources, targets, weights = [], [], []
        for v in range(N):
            scores = abs_corr[v]  # incoming candidates u for target v
            # argpartition gives us the top-k unsorted; we keep them all.
            if k <= 0:
                continue
            top_idx = np.argpartition(-scores, kth=k - 1)[:k]
            for u in top_idx:
                w = float(scores[u])
                if w < self.cfg.corr_min_abs:
                    continue
                sources.append(int(u))
                targets.append(int(v))
                weights.append(w)

        if not sources:
            sources = list(range(N))
            targets = list(range(N))
            weights = [1.0] * N

        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        return EdgeSnapshot(edge_index=edge_index, edge_weight=edge_weight)
