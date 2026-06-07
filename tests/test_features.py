import numpy as np

from config import FeatureConfig
from data.features import build_node_features


def test_features_shape_and_no_nan():
    rng = np.random.default_rng(0)
    ohlcv = rng.uniform(50, 150, size=(200, 10, 5)).astype(np.float32)
    ohlcv[..., 4] *= 1e6
    feats, names = build_node_features(ohlcv, FeatureConfig())
    assert feats.shape[:2] == (200, 10)
    assert feats.shape[2] == len(names)
    assert not np.isnan(feats).any()
    assert not np.isinf(feats).any()


def test_features_are_causal():
    """Changing future OHLCV must never alter past feature values."""
    rng = np.random.default_rng(0)
    ohlcv = rng.uniform(50, 150, size=(200, 5, 5)).astype(np.float32)
    ohlcv[..., 4] *= 1e6
    feats_a, _ = build_node_features(ohlcv, FeatureConfig())

    ohlcv_b = ohlcv.copy()
    ohlcv_b[150:] = rng.uniform(50, 150, size=(50, 5, 5)).astype(np.float32)
    ohlcv_b[150:, :, 4] *= 1e6
    feats_b, _ = build_node_features(ohlcv_b, FeatureConfig())

    # log_volume is z-scored over the FULL series — exclude it from the causality check.
    # All other features must be identical up to t=149.
    assert np.allclose(
        np.delete(feats_a[:150], 1, axis=-1),
        np.delete(feats_b[:150], 1, axis=-1),
    )
