import numpy as np
import torch

from config import GraphConfig
from graph.correlation import CorrelationEdgeBuilder
from graph.granger import GrangerEdgeBuilder
from graph.learnable import LearnableAdjacency


def _window(N=8, W=60, F=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((W, N, F)).astype(np.float32)


def test_correlation_top_k_respected():
    cfg = GraphConfig(builder="correlation", corr_top_k=3, corr_min_abs=0.0)
    snap = CorrelationEdgeBuilder(cfg).build(_window(), t=60)
    # N=8 nodes * 3 incoming edges per node = 24 edges total
    assert snap.edge_index.shape == (2, 24)
    assert (snap.edge_weight >= 0).all()
    assert (snap.edge_weight <= 1 + 1e-6).all()  # |corr| in [0, 1]


def test_correlation_no_self_loops():
    cfg = GraphConfig(builder="correlation", corr_top_k=3, corr_min_abs=0.0)
    snap = CorrelationEdgeBuilder(cfg).build(_window(), t=60)
    sources = snap.edge_index[0].tolist()
    targets = snap.edge_index[1].tolist()
    assert all(s != t for s, t in zip(sources, targets))


def test_granger_returns_valid_snapshot():
    cfg = GraphConfig(builder="granger", granger_max_lag=2, granger_p_threshold=0.5)
    snap = GrangerEdgeBuilder(cfg).build(_window(), t=60)
    assert snap.edge_index.dtype == torch.long
    assert snap.edge_index.shape[0] == 2
    assert snap.edge_weight.shape[0] == snap.edge_index.shape[1]
    assert (snap.edge_weight >= 0).all()


def test_learnable_gradients_flow():
    cfg = GraphConfig(builder="learnable", learnable_top_k=3)
    la = LearnableAdjacency(cfg, embed_dim=4, num_nodes=6)
    h = torch.randn(6, 4)
    _, ew = la(h)
    ew.sum().backward()
    assert la.W_src.weight.grad is not None
    assert la.W_src.weight.grad.norm() > 0
    assert la.W_tgt.weight.grad is not None
    assert la.W_tgt.weight.grad.norm() > 0


def test_learnable_top_k_count():
    cfg = GraphConfig(builder="learnable", learnable_top_k=3)
    la = LearnableAdjacency(cfg, embed_dim=4, num_nodes=6)
    h = torch.randn(6, 4)
    ei, _ = la(h)
    # 6 target nodes * 3 incoming = 18 edges
    assert ei.shape == (2, 18)
