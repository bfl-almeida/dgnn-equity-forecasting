"""GRU-based temporal encoder.

Aggregates a sequence of T per-node embeddings into a single per-node vector
z_v(t) = GRU(h_v(t-T+1), ..., h_v(t)). The same GRU weights are shared across
nodes — nodes are treated as independent sequences from the GRU's perspective.

Implementation: we fold the node dimension into the batch dimension so PyTorch's
fused cuDNN GRU kernel handles all N sequences in parallel.
"""
from __future__ import annotations

import torch
from torch import nn


class GRUTemporalEncoder(nn.Module):
    """Per-node GRU encoder with optional output projection."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        output_dim: int | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.output_dim = output_dim or hidden_dim
        self.proj = (
            nn.Identity() if self.output_dim == hidden_dim else nn.Linear(hidden_dim, self.output_dim)
        )

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        """Encode a sequence of node embeddings.

        Parameters
        ----------
        h_seq : torch.Tensor, shape (B, T_w, N, D_in)

        Returns
        -------
        z : torch.Tensor, shape (B, N, D_out)
        """
        if h_seq.dim() != 4:
            raise ValueError(f"Expected (B, T_w, N, D_in), got {h_seq.shape}")

        B, T_w, N, D = h_seq.shape
        # Move N into the batch dim: (B, T_w, N, D) -> (B*N, T_w, D)
        x = h_seq.permute(0, 2, 1, 3).reshape(B * N, T_w, D)
        out, _ = self.gru(x)            # (B*N, T_w, hidden)
        last = out[:, -1, :]            # (B*N, hidden) — final timestep
        z = self.proj(last)             # (B*N, output)
        return z.view(B, N, self.output_dim)
