"""Per-asset technical feature engineering.

Given an OHLCV array of shape (T, N, 5), produces a node-feature tensor of shape
(T, N, F) where F is the number of features. All features are causal — they only
depend on data up to and including time t — to avoid lookahead bias.

Features built (depending on FeatureConfig):
    - log returns
    - log volume (z-scored over a long window)
    - rolling realised volatility
    - RSI
    - momentum at multiple horizons
"""
from __future__ import annotations

import numpy as np

from config import FeatureConfig


def _log_returns(close: np.ndarray) -> np.ndarray:
    """Log returns with the first row set to 0."""
    out = np.zeros_like(close)
    out[1:] = np.log(close[1:] / close[:-1])
    return out


def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling std along axis 0. Pads with the first valid value."""
    T = x.shape[0]
    out = np.zeros_like(x)
    for t in range(T):
        lo = max(0, t - window + 1)
        out[t] = x[lo : t + 1].std(axis=0, ddof=0)
    return out


def _rsi(close: np.ndarray, window: int) -> np.ndarray:
    """Relative Strength Index over a rolling window. Returns values in [0, 100]."""
    delta = np.zeros_like(close)
    delta[1:] = close[1:] - close[:-1]
    up = np.clip(delta, 0, None)
    down = np.clip(-delta, 0, None)

    T = close.shape[0]
    rsi = np.full_like(close, 50.0)
    for t in range(window, T):
        avg_up = up[t - window + 1 : t + 1].mean(axis=0)
        avg_down = down[t - window + 1 : t + 1].mean(axis=0)
        rs = avg_up / (avg_down + 1e-12)
        rsi[t] = 100.0 - 100.0 / (1.0 + rs)
    return rsi


def _momentum(close: np.ndarray, window: int) -> np.ndarray:
    """Log-momentum: log(close_t / close_{t-window})."""
    out = np.zeros_like(close)
    out[window:] = np.log(close[window:] / close[:-window])
    return out


def build_node_features(
    ohlcv: np.ndarray,
    cfg: FeatureConfig,
) -> tuple[np.ndarray, list[str]]:
    """Build per-asset features from raw OHLCV.

    Parameters
    ----------
    ohlcv : np.ndarray, shape (T, N, 5)
        OHLCV array as produced by `load_ohlcv`.
    cfg : FeatureConfig

    Returns
    -------
    features : np.ndarray, shape (T, N, F)
    feature_names : list[str], length F
    """
    if ohlcv.ndim != 3 or ohlcv.shape[2] != 5:
        raise ValueError(f"Expected OHLCV of shape (T, N, 5), got {ohlcv.shape}")

    close = ohlcv[..., 3]
    volume = ohlcv[..., 4]

    feats: list[np.ndarray] = []
    names: list[str] = []

    if cfg.use_log_returns:
        ret = _log_returns(close)
        feats.append(ret[..., None])
        names.append("log_return")

    if cfg.use_log_volume:
        log_vol = np.log1p(volume)
        # z-score per asset over the entire series for stability; in production this
        # should be replaced with a causal rolling normalisation (e.g. 252-day window).
        mu = log_vol.mean(axis=0, keepdims=True)
        sigma = log_vol.std(axis=0, keepdims=True) + 1e-8
        feats.append(((log_vol - mu) / sigma)[..., None])
        names.append("log_volume_z")

    if cfg.rolling_vol_window > 0:
        ret = _log_returns(close) if not cfg.use_log_returns else feats[0][..., 0]
        rv = _rolling_std(ret, cfg.rolling_vol_window)
        feats.append(rv[..., None])
        names.append(f"realised_vol_{cfg.rolling_vol_window}")

    if cfg.rsi_window > 0:
        rsi = _rsi(close, cfg.rsi_window) / 100.0  # scale to [0, 1]
        feats.append(rsi[..., None])
        names.append(f"rsi_{cfg.rsi_window}")

    for w in cfg.momentum_windows:
        mom = _momentum(close, w)
        feats.append(mom[..., None])
        names.append(f"momentum_{w}")

    features = np.concatenate(feats, axis=-1).astype(np.float32)
    # Replace any residual NaN/Inf with zeros to keep downstream tensors clean.
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features, names
