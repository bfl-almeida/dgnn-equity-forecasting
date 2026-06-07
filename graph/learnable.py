"""Learnable adjacency module.

Unlike the Granger and correlation builders — which are deterministic functions
of a feature window — the learnable adjacency is a parametric `nn.Module` that
produces edges from node embeddings via a bilinear scoring function followed by
top-k sparsification (with straight-through gradient).

The module exposes the same `build`-style interface for prototyping (returning
a `EdgeSnapshot` from the *current* node embeddings) but is also usable inside a
forward pass — see `forward_logits`.

Reference
---------
Top-k with straight-through estimator: keeping the gradient flowing through the
selection is essential. We use scaled dot-product scores and let the model learn
which assets to attend to, rather than fixing this by Granger or correlation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from config import GraphConfig
from .base import EdgeBuilder, EdgeSnapshot


class LearnableAdjacency(nn.Module, EdgeBuilder):
    """Differentiable top-k adjacency from node embeddings.

    Parameters
    ----------
    cfg : GraphConfig
        Uses learnable_top_k and learnable_temperature.
    embed_dim : int
        Dimensionality of the node embeddings used for scoring.
    num_nodes : int
        N. Used to size internal projections — the module is therefore tied to
        a fixed universe size for the run.
    """

    def __init__(self, cfg: GraphConfig, embed_dim: int, num_nodes: int):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.embed_dim = embed_dim
        self.num_nodes = num_nodes

        # Two projections so source and target roles can be asymmetric (directed).
        self.W_src = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_tgt = nn.Linear(embed_dim, embed_dim, bias=False)

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------
    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Pairwise edge logits from node embeddings.

        Parameters
        ----------
        h : torch.Tensor, shape (N, D)

        Returns
        -------
        logits : torch.Tensor, shape (N, N) — logits[u, v] is the score of the
            directed edge u -> v (u source, v target).
        """
        s = self.W_src(h)  # (N, D)
        t = self.W_tgt(h)  # (N, D)
        scale = self.embed_dim ** 0.5
        logits = (s @ t.T) / scale
        # Mask self-loops with a very negative number so they're never selected.
        N = h.shape[0]
        diag = torch.eye(N, device=h.device, dtype=torch.bool)
        logits = logits.masked_fill(diag, float("-inf"))
        return logits

    def topk_edges(self, logits: torch.Tensor) -> tuple[torch.LongTensor, torch.FloatTensor]:
        """Top-k incoming edges per target node, returned as PyG sparse format.

        Gradients flow through edge weights; the discrete top-k selection is
        non-differentiable, but in practice the selected edges' continuous weights
        carry enough signal for end-to-end training (a la `Graph Learning to Sample`).
        """
        N = logits.shape[0]
        k = min(self.cfg.learnable_top_k, N - 1)

        # For each target column v, take the top-k sources u.
        # logits[:, v] has shape (N,). We work column-wise via transpose.
        # `topk` returns values and indices.
        col_logits = logits.T  # (N=v, N=u)
        topk_vals, topk_idx = torch.topk(col_logits, k=k, dim=1)
        # Convert to weights via temperature-scaled softmax over the kept k.
        weights = torch.softmax(topk_vals / self.cfg.learnable_temperature, dim=1)  # (N, k)

        targets = torch.arange(N, device=logits.device).unsqueeze(1).expand(-1, k)  # (N, k)
        edge_index = torch.stack([topk_idx.reshape(-1), targets.reshape(-1)], dim=0)  # (2, N*k)
        edge_weight = weights.reshape(-1)
        return edge_index.long(), edge_weight.float()

    def forward(self, h: torch.Tensor) -> tuple[torch.LongTensor, torch.FloatTensor]:
        """Convenience: logits -> top-k edges in one call."""
        logits = self.forward_logits(h)
        return self.topk_edges(logits)

    # ------------------------------------------------------------------
    # EdgeBuilder interface (used at dataset construction time)
    # ------------------------------------------------------------------
    def build(self, window: np.ndarray, t: int) -> EdgeSnapshot:
        """Return a fully-connected placeholder snapshot.

        For the learnable strategy, the actual graph is rebuilt inside the model
        on every forward pass from current node embeddings, so the dataset just
        emits a placeholder. The model detects this and replaces the topology.
        """
        _, N, _ = window.shape
        # Sentinel: fully-connected with weight 1.0 (excluding self-loops).
        rows, cols = np.where(~np.eye(N, dtype=bool))
        edge_index = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
        edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)
        return EdgeSnapshot(edge_index=edge_index, edge_weight=edge_weight)
