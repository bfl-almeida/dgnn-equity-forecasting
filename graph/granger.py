"""Granger causality edge construction.

For each ordered pair (u, v) of assets, we test whether the past of u improves
prediction of v's returns. A directed edge u -> v is added when the F-test
p-value is below `p_threshold`. The edge weight is `-log(p)`, clipped, so stronger
causal links carry more weight in GATv2's edge-aware aggregation.

Notes
-----
- This is O(N^2) per snapshot; for the full S&P 500 (N=500) consider:
    * sub-sampling assets per snapshot
    * caching with a longer rebuild interval
    * top-k sparsification per node (kept here)
- We test on the log-return channel only (feature index 0 by convention from
  `build_node_features` when `use_log_returns=True`, which is the default).
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import torch

from config import GraphConfig
from .base import EdgeBuilder, EdgeSnapshot

logger = logging.getLogger(__name__)


class GrangerEdgeBuilder(EdgeBuilder):
    """Rolling Granger causality edge builder."""

    def __init__(self, cfg: GraphConfig, return_feature_index: int = 0):
        self.cfg = cfg
        self.return_feature_index = return_feature_index

    def build(self, window: np.ndarray, t: int) -> EdgeSnapshot:
        try:
            from statsmodels.tsa.stattools import grangercausalitytests
        except ImportError as exc:  # pragma: no cover
            raise ImportError("statsmodels is required for Granger edges.") from exc

        W, N, _ = window.shape
        returns = window[:, :, self.return_feature_index]  # (W, N)

        if W < self.cfg.granger_max_lag * 3:
            logger.warning("Granger window W=%d is small for max_lag=%d", W, self.cfg.granger_max_lag)

        sources, targets, weights = [], [], []

        # Pre-compute variances; skip near-constant series to avoid singular fits.
        var_per_asset = returns.var(axis=0)
        active = np.where(var_per_asset > 1e-12)[0]

        for v in active:
            for u in active:
                if u == v:
                    continue
                # statsmodels expects a 2-D array where column 0 is the variable being
                # predicted (v) and column 1 is the candidate cause (u).
                paired = np.column_stack([returns[:, v], returns[:, u]])

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        res = grangercausalitytests(
                            paired,
                            maxlag=self.cfg.granger_max_lag,
                            verbose=False,
                        )
                    except Exception:  # noqa: BLE001 — broad due to statsmodels' exceptions
                        continue

                # Take the minimum p-value across lags 1..max_lag.
                p_values = [res[lag][0]["ssr_ftest"][1] for lag in range(1, self.cfg.granger_max_lag + 1)]
                p = float(min(p_values))

                if p < self.cfg.granger_p_threshold:
                    sources.append(int(u))
                    targets.append(int(v))
                    # -log(p) clipped to [0, 20] for numerical stability.
                    weights.append(float(min(-np.log(max(p, 1e-9)), 20.0)))

        if not sources:
            # Empty graph — fall back to self-loops so the GAT layer still has edges.
            sources = list(range(N))
            targets = list(range(N))
            weights = [1.0] * N

        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        return EdgeSnapshot(edge_index=edge_index, edge_weight=edge_weight)
