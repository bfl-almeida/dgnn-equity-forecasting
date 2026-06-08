"""
Benchmark baseline harness for the DGNN forecaster.

Track B — Step 1: 01_baseline
Measures one train iter (forward + backward + grad-clip + optimizer step) on
synthetic data, then runs cProfile on a single iter to identify hot calls.

USAGE
    uv run python scripts/benchmark_baseline.py

OUTPUTS
    results/baseline/<timestamp>/summary.txt   (timing + env capture)
    results/baseline/<timestamp>/cprofile.txt  (pstats top 30 by cumulative time)

The doc `docs/performance/01_baseline.md` is written by hand from these outputs.
"""
from __future__ import annotations

import cProfile
import io
import os
import platform
import pstats
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch_geometric

# Make the repo root importable when running as `python scripts/benchmark_baseline.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import default_config  # noqa: E402
from models.gnn import DynamicGraphForecaster  # noqa: E402


# ----------------------------------------------------------------------
# Synthetic workload — matches the real config defaults.
#   B   = TrainingConfig.batch_size
#   T_w = ModelConfig.temporal_window
#   N   = len(DataConfig.tickers)
#   F   = FeatureConfig defaults (log_ret + log_vol + vol + rsi + 2 momentum)
#   K   = GraphConfig.corr_top_k
# ----------------------------------------------------------------------
B = 32
T_w = 20
N = 30
F = 6
K = 8

# Timing parameters
WARMUP_ITERS = 3
TIMED_ITERS = 10
SEED = 42
GRAD_CLIP_NORM = 1.0


def _make_topk_graph(device: torch.device, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One random directed top-K graph over n nodes (no self-loops)."""
    src = torch.arange(n, device=device).repeat_interleave(k)
    dst = torch.empty(n * k, dtype=torch.long, device=device)
    for i in range(n):
        others = torch.tensor([j for j in range(n) if j != i], device=device)
        choice = others[torch.randperm(n - 1)[:k]]
        dst[i * k:(i + 1) * k] = choice
    edge_index = torch.stack([src, dst], dim=0)
    edge_weight = torch.rand(edge_index.size(1), device=device).abs() + 1e-3
    return edge_index, edge_weight


def make_synthetic_batch(
    device: torch.device,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Build one synthetic train batch matching the production forward signature.

    Returns
    -------
    x                : [B, T_w, N, F] node features
    edge_index_list  : list of length B, each [2, N*K]
    edge_weight_list : list of length B, each [N*K]
    target           : [B, N] next-step returns
    """
    torch.manual_seed(SEED)
    x = torch.randn(B, T_w, N, F, device=device)
    edge_index_list: list[torch.Tensor] = []
    edge_weight_list: list[torch.Tensor] = []
    for _ in range(B):
        ei, ew = _make_topk_graph(device, N, K)
        edge_index_list.append(ei)
        edge_weight_list.append(ew)
    target = torch.randn(B, N, device=device)
    return x, edge_index_list, edge_weight_list, target


def one_train_iter(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    edge_index_list: list[torch.Tensor],
    edge_weight_list: list[torch.Tensor],
    target: torch.Tensor,
) -> float:
    """One full train iter: forward + MSE loss + backward + grad clip + step."""
    optimizer.zero_grad(set_to_none=True)
    pred = model(x, edge_index_list, edge_weight_list)  # (B, N)
    loss = torch.nn.functional.mse_loss(pred, target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
    optimizer.step()
    return loss.item()


def capture_env() -> dict[str, str]:
    """Capture hardware + library versions for the writeup."""
    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_sha = "unknown"

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "cpu": platform.processor() or "unknown",
        "logical_cores": str(os.cpu_count()),
        "git_sha": git_sha,
    }


def main() -> None:
    device = torch.device("cpu")
    out_dir = Path("results") / "baseline" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    config = default_config()

    torch.manual_seed(SEED)
    model = DynamicGraphForecaster(
        node_feature_dim=F,
        num_nodes=N,
        model_cfg=config.model,
        graph_cfg=config.graph,
    ).to(device)
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    x, edge_index_list, edge_weight_list, target = make_synthetic_batch(device)

    env = capture_env()
    n_params = sum(p.numel() for p in model.parameters())

    # ------------------------------------------------------------------
    # Pass 1: clean timing (no profiler running).
    # ------------------------------------------------------------------
    print("Warmup...")
    for _ in range(WARMUP_ITERS):
        one_train_iter(model, optimizer, x, edge_index_list, edge_weight_list, target)

    print(f"Timing {TIMED_ITERS} iters...")
    timings: list[float] = []
    for i in range(TIMED_ITERS):
        t0 = time.perf_counter()
        one_train_iter(model, optimizer, x, edge_index_list, edge_weight_list, target)
        dt = time.perf_counter() - t0
        timings.append(dt)
        print(f"  iter {i + 1:2d}: {dt:.3f} s")

    timings_sorted = sorted(timings)
    t_min = timings_sorted[0]
    t_med = median(timings_sorted)
    t_p90 = timings_sorted[int(0.9 * len(timings_sorted))]
    t_max = timings_sorted[-1]

    # ------------------------------------------------------------------
    # Pass 2: cProfile on a single iter. The wall-clock here is overhead-tainted
    # — use the table for call breakdown only, not for seconds.
    # ------------------------------------------------------------------
    print("\nProfiling one iter under cProfile...")
    profiler = cProfile.Profile()
    profiler.enable()
    one_train_iter(model, optimizer, x, edge_index_list, edge_weight_list, target)
    profiler.disable()

    cprofile_buf = io.StringIO()
    pstats.Stats(profiler, stream=cprofile_buf).strip_dirs().sort_stats(
        "cumulative"
    ).print_stats(30)
    cprofile_text = cprofile_buf.getvalue()

    # ------------------------------------------------------------------
    # Write outputs.
    # ------------------------------------------------------------------
    summary_lines = [
        "DGNN baseline — Track B Step 1",
        "=" * 60,
        "",
        "## Environment",
    ]
    for k, v in env.items():
        summary_lines.append(f"  {k:>16}: {v}")
    summary_lines += [
        "",
        "## Workload (synthetic)",
        f"  batch_size     : {B}",
        f"  temporal_window: {T_w}",
        f"  num_nodes      : {N}",
        f"  node_features  : {F}",
        f"  neighbours/node: {K}",
        f"  model_params   : {n_params:,}",
        "",
        "## Train iter wall-clock (forward + backward + grad clip + optimizer step)",
        f"  iters timed : {TIMED_ITERS} (after {WARMUP_ITERS} warmup)",
        f"  min         : {t_min:.3f} s",
        f"  median      : {t_med:.3f} s",
        f"  p90         : {t_p90:.3f} s",
        f"  max         : {t_max:.3f} s",
        "",
        "## Raw iter timings (s)",
        "  " + ", ".join(f"{t:.3f}" for t in timings),
        "",
    ]
    summary_text = "\n".join(summary_lines)

    (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    (out_dir / "cprofile.txt").write_text(cprofile_text, encoding="utf-8")

    print()
    print(summary_text)
    print("Top 30 calls by cumulative time:")
    print(cprofile_text)
    print(f"\nWritten to: {out_dir}")


if __name__ == "__main__":
    main()