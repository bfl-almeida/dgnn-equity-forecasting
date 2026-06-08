"""Dynamic Graph Forecaster — GATv2 + GRU + additive MLP head.

The full forward pass for a single graph snapshot at time t:

    x_seq         : (B, T_w, N, F)        # node features over the temporal window
    edge_index_t  : (2, E)                # graph at time t
    edge_weight_t : (E,)

    For each timestep s in t-T_w+1 .. t:
        h_s = GATv2( x_s, edge_index_t, edge_weight_t )   # message passing
    z = GRU( [h_{t-T_w+1}, ..., h_t] )                    # temporal aggregation
    r̂ = AdditiveHead( z )                                 # K decomposable signals

The graph snapshot at t is reused across the T_w timesteps (THGNN-style). The
formula in the project notes — h_v^(ℓ+1)(t) using N(v,t) — could be extended to
per-timestep graphs, but we keep one snapshot per item to make Granger feasible.

For the learnable adjacency builder, the topology is rebuilt inside the model
each forward from the most recent node embedding.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATv2Conv
    from torch_geometric.utils import add_self_loops
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "torch_geometric is required. Install via "
        "`pip install torch_geometric` (see PyG docs for matching torch wheels)."
    ) from exc

from config import ModelConfig, GraphConfig
from .temporal import GRUTemporalEncoder
from graph.learnable import LearnableAdjacency


class AdditiveHead(nn.Module):
    """K-component additive output head supporting interpretability.

    r̂_v = sum_{k=1..K} phi_k(z_v),  with phi_k a small MLP per component.

    Each component's contribution is exposed via `forward_components`, enabling
    the "additive interpretable signals" claim: predictions decompose into K
    components, each tied to a learned cross-asset pattern.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_components: int):
        super().__init__()
        self.num_components = num_components
        self.components = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_components)
            ]
        )

    def forward_components(self, z: torch.Tensor) -> torch.Tensor:
        """Return per-component contributions, shape (..., K)."""
        outs = [head(z).squeeze(-1) for head in self.components]
        return torch.stack(outs, dim=-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward_components(z).sum(dim=-1)


class _GATv2Stack(nn.Module):
    """Stack of GATv2 layers with residual connections and dropout."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First layer: in_dim -> hidden_dim (heads concatenated -> hidden)
        head_dim = hidden_dim // num_heads
        if head_dim * num_heads != hidden_dim:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.layers.append(
            GATv2Conv(
                in_channels=in_dim,
                out_channels=head_dim,
                heads=num_heads,
                concat=True,
                dropout=dropout,
                edge_dim=1,           # we pass scalar edge weights as edge_attr
                add_self_loops=False,
            )
        )
        self.norms.append(nn.LayerNorm(hidden_dim))

        for _ in range(num_layers - 1):
            self.layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=head_dim,
                    heads=num_heads,
                    concat=True,
                    dropout=dropout,
                    edge_dim=1,
                    add_self_loops=False,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Apply stacked GATv2 layers.

        Parameters
        ----------
        x : (N, in_dim)
        edge_index : (2, E)
        edge_weight : (E,) — passed as edge_attr of shape (E, 1)
        """
        edge_attr = edge_weight.view(-1, 1)
        h = x
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            h_new = layer(h, edge_index, edge_attr=edge_attr)
            h_new = norm(h_new)
            h_new = F.elu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            # Residual after the first layer (dimensions match from then on).
            if i > 0:
                h_new = h_new + h
            h = h_new
        return h


class DynamicGraphForecaster(nn.Module):
    """Full architecture: GATv2 stack -> GRU temporal encoder -> additive MLP head."""

    def __init__(
        self,
        node_feature_dim: int,
        num_nodes: int,
        model_cfg: ModelConfig,
        graph_cfg: GraphConfig,
    ):
        super().__init__()
        self.cfg = model_cfg
        self.graph_cfg = graph_cfg
        self.num_nodes = num_nodes

        self.gnn = _GATv2Stack(
            in_dim=node_feature_dim,
            hidden_dim=model_cfg.hidden_dim,
            num_layers=model_cfg.num_gnn_layers,
            num_heads=model_cfg.num_attention_heads,
            dropout=model_cfg.gnn_dropout,
        )

        self.temporal = GRUTemporalEncoder(
            input_dim=model_cfg.hidden_dim,
            hidden_dim=model_cfg.hidden_dim,
            num_layers=model_cfg.gru_layers,
            dropout=model_cfg.gru_dropout,
        )

        self.head = AdditiveHead(
            in_dim=model_cfg.hidden_dim,
            hidden_dim=model_cfg.mlp_hidden_dim,
            num_components=model_cfg.mlp_num_components,
        )

        # Optional learnable adjacency. Wired in at runtime by the trainer when
        # graph_cfg.builder == "learnable".
        self.learnable_adj: Optional[LearnableAdjacency] = None

    def attach_learnable_adjacency(self, module: LearnableAdjacency) -> None:
        """Inject a learnable-adjacency module after construction."""
        self.learnable_adj = module

    # ------------------------------------------------------------------
    def _gnn_per_timestep(
        self,
        x_seq: torch.Tensor,                     # (T_w, N, F)
        edge_index: torch.Tensor,                # (2, E)
        edge_weight: torch.Tensor,               # (E,)
    ) -> torch.Tensor:
        """Apply the GATv2 stack to each timestep using the same graph."""
        T_w = x_seq.shape[0]
        outs = []
        for s in range(T_w):
            h_s = self.gnn(x_seq[s], edge_index, edge_weight)  # (N, hidden)
            outs.append(h_s)
        return torch.stack(outs, dim=0)  # (T_w, N, hidden)

    # ------------------------------------------------------------------
    def forward(
        self,
        x_seq: torch.Tensor,                     # (B, T_w, N, F)
        edge_index_list: list[torch.Tensor],     # length B, each (2, E_b)
        edge_weight_list: list[torch.Tensor],    # length B, each (E_b,)
        return_components: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Returns
        -------
        r_hat : (B, N) predicted next-step returns. If `return_components` is set,
            a (B, N, K) tensor of per-component contributions is returned instead.
        """
        B, T_w, N, F_dim = x_seq.shape
        if N != self.num_nodes:
            raise ValueError(f"Expected N={self.num_nodes}, got {N}")

        device = x_seq.device
        h_seq_batch = []
        for b in range(B):
            edge_index = edge_index_list[b].to(device)
            edge_weight = edge_weight_list[b].to(device)

            # If using learnable adjacency, rebuild from the most recent timestep's
            # node features. Gradients flow through the adjacency module's parameters
            # (W_src, W_tgt), so end-to-end training updates the graph itself.
            if self.learnable_adj is not None:
                base = x_seq[b, -1]                              # (N, F)
                edge_index, edge_weight = self.learnable_adj(base)

            # NEW: pre-add self-loops once per batch item. Matches the original
            # GATv2Conv(add_self_loops=True, fill_value="mean") default semantics.
            edge_index, edge_weight = add_self_loops(
                edge_index,
                edge_attr=edge_weight,
                fill_value="mean",
                num_nodes=self.num_nodes,
            )

            h_seq = self._gnn_per_timestep(
                x_seq[b],         # (T_w, N, F)
                edge_index,
                edge_weight,
            )  # (T_w, N, hidden)
            h_seq_batch.append(h_seq)

        h_seq_batch = torch.stack(h_seq_batch, dim=0)  # (B, T_w, N, hidden)
        z = self.temporal(h_seq_batch)                  # (B, N, hidden)

        if return_components:
            return self.head.forward_components(z)      # (B, N, K)
        return self.head(z)                             # (B, N)
