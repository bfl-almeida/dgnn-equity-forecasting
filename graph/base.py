"""Common interface for edge-construction strategies.

All edge builders (Granger, correlation, learnable) implement the same `build`
method so the dataset and trainer can stay agnostic. This is the seam Phase 2
benchmarks across.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class EdgeSnapshot:
    """A single graph snapshot in PyG-style sparse format.

    Attributes
    ----------
    edge_index : torch.LongTensor, shape (2, E)
        Source/target node indices. Convention: column k is the directed edge
        edge_index[0, k] -> edge_index[1, k] (source -> target).
    edge_weight : torch.FloatTensor, shape (E,)
        Per-edge scalar weights (e.g. -log(p) for Granger, |corr| for correlation).
        These are passed to GATv2Conv via the `edge_attr` argument.
    """

    edge_index: torch.LongTensor
    edge_weight: torch.FloatTensor


class EdgeBuilder(ABC):
    """Abstract edge-construction strategy.

    Subclasses see a feature window (W, N, F) ending at time t and return a single
    `EdgeSnapshot`. Builders are stateless across calls — any caching is the
    dataset's responsibility.
    """

    @abstractmethod
    def build(self, window: np.ndarray, t: int) -> EdgeSnapshot:
        """Build one graph snapshot.

        Parameters
        ----------
        window : np.ndarray, shape (W, N, F)
            Feature window ending at and including time t.
        t : int
            Absolute time index, supplied for logging or non-stationary builders.
        """
        raise NotImplementedError
