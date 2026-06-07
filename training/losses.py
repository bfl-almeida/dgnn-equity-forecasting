"""Loss functions for return forecasting.

Two options are exposed:

- `mse_loss`: standard mean squared error on cross-sectional returns.
- `ic_weighted_mse_loss`: MSE weighted by a soft penalty that grows when the
  cross-sectional Spearman/Pearson rank correlation between predictions and
  targets is poor. This nudges the model toward producing useful *rankings*
  (which is what trading strategies actually consume) rather than only matching
  magnitudes.

Both losses operate on tensors of shape (B, N).
"""
from __future__ import annotations

import torch


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2)


def _pearson_corr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation along the last dimension."""
    xm = x - x.mean(dim=-1, keepdim=True)
    ym = y - y.mean(dim=-1, keepdim=True)
    num = (xm * ym).sum(dim=-1)
    denom = torch.sqrt((xm ** 2).sum(dim=-1) * (ym ** 2).sum(dim=-1) + eps)
    return num / (denom + eps)


def ic_weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    ic_weight: float = 1.0,
) -> torch.Tensor:
    """MSE plus a (1 - IC) penalty averaged over the batch.

    Pearson is used (differentiable). Spearman would require a soft ranking and
    is left as future work.
    """
    base = mse_loss(pred, target)
    ic = _pearson_corr(pred, target)              # (B,)
    ic_penalty = (1.0 - ic).mean()
    return base + ic_weight * ic_penalty
