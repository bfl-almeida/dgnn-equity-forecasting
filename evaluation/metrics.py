"""Financial evaluation metrics.

We compute metrics in the cross-section first (per timestep) and then aggregate
in time. This matches the standard quant convention for IC / ICIR and is the
correct level for ranking-based signals.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def _per_timestep_spearman(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-row Spearman rank correlation. NaNs returned where either row is constant."""
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} and target {target.shape} must match")
    T = pred.shape[0]
    out = np.empty(T, dtype=np.float64)
    for t in range(T):
        if np.std(pred[t]) < 1e-12 or np.std(target[t]) < 1e-12:
            out[t] = np.nan
            continue
        rho, _ = spearmanr(pred[t], target[t])
        out[t] = rho
    return out


def information_coefficient(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean cross-sectional Spearman rank correlation across time.

    Parameters
    ----------
    pred, target : np.ndarray, shape (T, N)
    """
    rhos = _per_timestep_spearman(pred, target)
    rhos = rhos[~np.isnan(rhos)]
    if rhos.size == 0:
        return float("nan")
    return float(np.mean(rhos))


def ic_information_ratio(pred: np.ndarray, target: np.ndarray) -> float:
    """ICIR = mean(IC_t) / std(IC_t)."""
    rhos = _per_timestep_spearman(pred, target)
    rhos = rhos[~np.isnan(rhos)]
    if rhos.size < 2 or np.std(rhos) < 1e-12:
        return float("nan")
    return float(np.mean(rhos) / np.std(rhos))


def sharpe_ratio_from_signals(
    pred: np.ndarray,
    target: np.ndarray,
    long_short_quantile: float = 0.2,
    annualisation: float = np.sqrt(252.0),
) -> float:
    """Sharpe of a simple long-short top/bottom-quantile portfolio.

    At each timestep we go long the top `q` fraction of assets ranked by
    `pred[t]` and short the bottom `q`, equally weighted within each leg. The
    realised PnL at t is the average of `target[t]` across the long leg minus
    the same across the short leg. The result is annualised assuming daily data.

    Parameters
    ----------
    pred, target : np.ndarray, shape (T, N)
    long_short_quantile : float
        Fraction of assets per leg (default 0.2 = top/bottom 20%).
    annualisation : float
        sqrt of trading days per year. Override for non-daily data.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} and target {target.shape} must match")
    T, N = pred.shape
    k = max(1, int(round(long_short_quantile * N)))

    pnl = np.zeros(T, dtype=np.float64)
    for t in range(T):
        order = np.argsort(pred[t])
        short_leg = order[:k]
        long_leg = order[-k:]
        pnl[t] = target[t][long_leg].mean() - target[t][short_leg].mean()

    mean = float(np.mean(pnl))
    std = float(np.std(pnl))
    if std < 1e-12:
        return float("nan")
    return mean / std * annualisation
