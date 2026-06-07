# DGNN Equity Forecasting

> **Status:** Phase 2 — dynamic graph construction with benchmarking of three edge strategies.

A GATv2-based **dynamic graph neural network** for short-term equity return forecasting on S&P 500 assets, with time-varying edges derived from rolling Granger causality.

---

## Architecture

```
OHLCV  ──►  Node features x_v(t)
                   │
                   ▼
         Edge construction E(t)        ← { Granger | Correlation | Learnable }
                   │
                   ▼
            GATv2 layer(s)              ← dynamic attention over neighbours
                   │
                   ▼
          GRU temporal encoder          ← aggregates T-step node history
                   │
                   ▼
             MLP additive head          ← K decomposable interpretable signals
                   │
                   ▼
        Predicted next-step returns r̂_{v,t+1}
```

**Two levels of dynamism:**

| Level | Mechanism | Question answered |
|---|---|---|
| Graph topology | Rolling Granger causality | Which assets have a predictive link in this window? |
| Edge weights | GATv2 attention | Given the link, how much weight given current node states? |

**Key design choices:**
- **GATv2 over GAT** — GAT computes static attention (rank-1); GATv2 fixes the operation order to produce target-conditioned dynamic attention, which is essential for non-stationary financial data.
- **Granger over correlation** — Granger captures directional predictive lead-lag relationships that correlation discards.
- **Additive output head** — K parallel MLPs whose outputs sum to the final prediction. Each component is interpretable as a learned cross-asset pattern.
- **Walk-forward validation, never k-fold** — k-fold on time series creates lookahead bias.
- **Evaluation metrics:** Information Coefficient (IC, Spearman), ICIR (IC mean / IC std), long-short Sharpe.

---

## Quick Start

```bash
# 1. Create the environment (CPU build; ~5–15 min first time)
mamba env create -f environment.yml
mamba activate dgnn

# 2. Run the test suite
make test

# 3. Smoke-test the pipeline end-to-end (2 training epochs, ~30 tickers)
make smoke
```

---

## Project Structure

```
config.py               # Single source of truth for all hyperparameters
data/                   # OHLCV loading + feature engineering + dataset
graph/                  # Edge builders: Granger, Correlation, Learnable
models/                 # DynamicGraphForecaster (GATv2 + GRU + AdditiveHead)
training/               # Trainer, walk-forward splits, loss functions
evaluation/             # IC, ICIR, Sharpe metrics
scripts/
  run_experiment.py     # Single edge-strategy experiment
  benchmark_edges.py    # Phase 2 ablation across all three strategies
tests/                  # Pytest suite (~9 tests)
notebooks/              # Exploration notebooks (added during analysis phase)
```

---

## Make Targets

| Target | Description |
|---|---|
| `make env` | Create the mamba environment |
| `make test` | Run the full test suite with coverage |
| `make cover` | Run tests and open the HTML coverage report |
| `make lint` | Run ruff linter |
| `make fmt` | Auto-format with ruff |
| `make smoke` | End-to-end pipeline smoke test (2 epochs, correlation builder) |
| `make benchmark` | Full Phase 2 ablation — all three edge strategies (15–30 min) |
| `make clean` | Remove cache and build artefacts |

> **Windows users:** `make clean` uses POSIX `find`/`rm`. Run via Git Bash, WSL, or replace with `make clean-ps` (PowerShell target included).

---

## Evaluation

| Metric | Definition | Why it matters |
|---|---|---|
| IC | Mean cross-sectional Spearman ρ between predictions and realised returns | Standard quant ranking metric |
| ICIR | IC mean / IC std | Signal consistency / Sharpe of the IC series |
| Sharpe | Annualised Sharpe of a top/bottom-20% long-short portfolio | Tradeable strategy quality |

MSE is the training loss. IC is the early-stopping criterion.

---

## Phase Roadmap

- [x] **Phase 1** — GCN + LSTM baseline
- [x] **Phase 2** — Dynamic graph (GATv2 + Granger) + edge-strategy benchmarking
- [ ] **Phase 3** — Full S&P 500 universe, regime-conditioned edge rebuilding, live paper trading

---

*Personal R&D project — Bruno Almeida*
