import torch

from config import default_config
from models.gnn import DynamicGraphForecaster


def test_forward_backward_shapes():
    cfg = default_config()
    cfg.model.hidden_dim = 16
    cfg.model.temporal_window = 5
    cfg.model.num_attention_heads = 2

    N, F = 6, 4
    model = DynamicGraphForecaster(F, N, cfg.model, cfg.graph)

    x_seq = torch.randn(2, 5, N, F)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_weight = torch.ones(4)

    pred = model(x_seq, [edge_index, edge_index], [edge_weight, edge_weight])
    assert pred.shape == (2, N)

    pred.sum().backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


def test_additive_head_consistency():
    cfg = default_config()
    cfg.model.hidden_dim = 16
    cfg.model.temporal_window = 5
    cfg.model.num_attention_heads = 2

    N, F = 6, 4
    model = DynamicGraphForecaster(F, N, cfg.model, cfg.graph)
    model.eval()

    x_seq = torch.randn(2, 5, N, F)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_weight = torch.ones(4)

    with torch.no_grad():
        pred = model(x_seq, [edge_index, edge_index], [edge_weight, edge_weight])
        comps = model(
            x_seq, [edge_index, edge_index], [edge_weight, edge_weight], return_components=True
        )
    assert comps.shape == (2, N, cfg.model.mlp_num_components)
    assert torch.allclose(comps.sum(dim=-1), pred, atol=1e-5)
