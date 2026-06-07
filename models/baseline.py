"""GCN + LSTM baseline.

Phase 1 deliverable retained for benchmarking. Same skeleton as the main model
but with GCN (no attention) and LSTM (instead of GRU). Useful to measure the
value added by the GATv2 + Granger combination versus a strong, well-tuned
non-attentional baseline.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
except ImportError as exc:  # pragma: no cover
    raise ImportError("torch_geometric is required for the GCN baseline.") from exc

from config import ModelConfig


class GCNLSTMBaseline(nn.Module):
    """GCN encoder per timestep, LSTM aggregator, linear head."""

    def __init__(self, node_feature_dim: int, num_nodes: int, model_cfg: ModelConfig):
        super().__init__()
        self.num_nodes = num_nodes
        self.cfg = model_cfg

        self.gcn1 = GCNConv(node_feature_dim, model_cfg.hidden_dim, add_self_loops=True)
        self.gcn2 = GCNConv(model_cfg.hidden_dim, model_cfg.hidden_dim, add_self_loops=True)
        self.norm = nn.LayerNorm(model_cfg.hidden_dim)
        self.dropout = model_cfg.gnn_dropout

        self.lstm = nn.LSTM(
            input_size=model_cfg.hidden_dim,
            hidden_size=model_cfg.hidden_dim,
            num_layers=model_cfg.gru_layers,
            batch_first=True,
            dropout=model_cfg.gru_dropout if model_cfg.gru_layers > 1 else 0.0,
        )
        self.head = nn.Linear(model_cfg.hidden_dim, 1)

    def forward(
        self,
        x_seq: torch.Tensor,                     # (B, T_w, N, F)
        edge_index_list: list[torch.Tensor],
        edge_weight_list: list[torch.Tensor],
    ) -> torch.Tensor:
        B, T_w, N, _ = x_seq.shape
        device = x_seq.device

        outs_b = []
        for b in range(B):
            edge_index = edge_index_list[b].to(device)
            edge_weight = edge_weight_list[b].to(device)
            h_seq = []
            for s in range(T_w):
                h = F.elu(self.gcn1(x_seq[b, s], edge_index, edge_weight))
                h = F.dropout(h, p=self.dropout, training=self.training)
                h = self.norm(self.gcn2(h, edge_index, edge_weight))
                h_seq.append(h)
            h_seq = torch.stack(h_seq, dim=0)  # (T_w, N, hidden)

            # LSTM per node
            x = h_seq.permute(1, 0, 2)         # (N, T_w, hidden)
            out, _ = self.lstm(x)              # (N, T_w, hidden)
            z = out[:, -1, :]                  # (N, hidden)
            r_hat = self.head(z).squeeze(-1)   # (N,)
            outs_b.append(r_hat)

        return torch.stack(outs_b, dim=0)      # (B, N)
