"""Granger causality edge construction with on-disk caching.

For each ordered pair (u, v) of assets, we test whether the past of u improves
prediction of v's returns. A directed edge u -> v is added when the F-test
p-value is below `p_threshold`. The edge weight is `-log(p)`, clipped.

Snapshots are cached on disk via joblib. The cache key includes the input
window content AND the relevant config (`max_lag`, `p_threshold`,
`return_feature_index`), so changing any of those auto-invalidates the cache.
The fallback self-loop graph (built when no edges pass the threshold) is
applied OUTSIDE the cache, so it stays cheap and doesn't pollute the keys.
"""
from __future__ import annotations

import logging
import os
import warnings

import numpy as np
import torch
from joblib import Memory

from config import GraphConfig

from .base import EdgeBuilder, EdgeSnapshot

logger = logging.getLogger(__name__)

# Cache lives under data/cache/granger/ — already in .gitignore.
# Override with the env var DGNN_CACHE_DIR if you want a shared cache between
# checkouts (e.g. on a workstation with multiple clones of the repo).
_CACHE_DIR = os.environ.get("DGNN_CACHE_DIR", "./data/cache/granger")
_memory = Memory(_CACHE_DIR, verbose=0)


@_memory.cache
def _granger_edges_impl(
    window: np.ndarray,
    max_lag: int,
    p_threshold: float,
    return_feature_index: int,
) -> tuple[list[int], list[int], list[float], int]:
    """Pure-function Granger snapshot — cacheable by joblib.

    Returns plain Python lists plus N. We do NOT cache torch tensors here so
    that the cache files stay device-agnostic and pickle cleanly.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    W, N, _ = window.shape
    returns = window[:, :, return_feature_index]

    if W < max_lag * 3:
        logger.warning("Granger window W=%d is small for max_lag=%d", W, max_lag)

    sources: list[int] = []
    targets: list[int] = []
    weights: list[float] = []

    var_per_asset = returns.var(axis=0)
    active = np.where(var_per_asset > 1e-12)[0]

    for v in active:
        for u in active:
            if u == v:
                continue
            paired = np.column_stack([returns[:, v], returns[:, u]])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = grangercausalitytests(paired, maxlag=max_lag, verbose=False)
                except Exception:  # noqa: BLE001 — broad due to statsmodels' exceptions
                    continue

            p_values = [res[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1)]
            p = float(min(p_values))
            if p < p_threshold:
                sources.append(int(u))
                targets.append(int(v))
                weights.append(float(min(-np.log(max(p, 1e-9)), 20.0)))

    return sources, targets, weights, N


class GrangerEdgeBuilder(EdgeBuilder):
    """Rolling Granger causality edge builder with on-disk cache."""

    def __init__(self, cfg: GraphConfig, return_feature_index: int = 0):
        self.cfg = cfg
        self.return_feature_index = return_feature_index

    def build(self, window: np.ndarray, t: int) -> EdgeSnapshot:
        sources, targets, weights, N = _granger_edges_impl(
            window,
            self.cfg.granger_max_lag,
            self.cfg.granger_p_threshold,
            self.return_feature_index,
        )

        if not sources:
            # Empty graph — fall back to self-loops so the GAT layer still has edges.
            sources = list(range(N))
            targets = list(range(N))
            weights = [1.0] * N

        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        return EdgeSnapshot(edge_index=edge_index, edge_weight=edge_weight)