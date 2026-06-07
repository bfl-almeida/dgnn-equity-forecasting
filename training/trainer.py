"""Training loop with early stopping and lightweight logging.

Designed to work with both the GATv2 forecaster and the GCN+LSTM baseline since
they share the same forward signature.
"""
from __future__ import annotations

import logging
import os
from typing import Callable, Optional

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import TrainingConfig, LoggingConfig
from .losses import mse_loss, ic_weighted_mse_loss
from evaluation.metrics import information_coefficient, ic_information_ratio, sharpe_ratio_from_signals

logger = logging.getLogger(__name__)


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available — falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _resolve_loss(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if name == "mse":
        return mse_loss
    if name == "ic_weighted":
        return ic_weighted_mse_loss
    raise ValueError(f"Unknown loss: {name}")


class Trainer:
    """Trains a model with early stopping on validation IC."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        train_cfg: TrainingConfig,
        log_cfg: LoggingConfig,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cfg = train_cfg
        self.log_cfg = log_cfg
        self.device = _resolve_device(train_cfg.device)
        self.loss_fn = _resolve_loss(train_cfg.loss)
        self.model.to(self.device)

        self._wandb = None
        if log_cfg.use_wandb:
            try:
                import wandb
                self._wandb = wandb
            except ImportError:
                logger.warning("wandb not installed; continuing without logging.")

    # ------------------------------------------------------------------
    def _step(self, batch: dict, train: bool) -> tuple[float, torch.Tensor, torch.Tensor]:
        x_seq = batch["x_seq"].to(self.device)
        y = batch["y"].to(self.device)
        edge_index_list = batch["edge_index"]
        edge_weight_list = batch["edge_weight"]

        if train:
            self.optimizer.zero_grad()

        pred = self.model(x_seq, edge_index_list, edge_weight_list)
        loss = self.loss_fn(pred, y)

        if train:
            loss.backward()
            if self.cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
            self.optimizer.step()

        return float(loss.item()), pred.detach().cpu(), y.detach().cpu()

    # ------------------------------------------------------------------
    def _run_epoch(self, loader: DataLoader, train: bool, desc: str) -> dict[str, float]:
        self.model.train(train)
        losses: list[float] = []
        all_pred: list[torch.Tensor] = []
        all_y: list[torch.Tensor] = []

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in tqdm(loader, desc=desc, leave=False):
                loss, pred, y = self._step(batch, train=train)
                losses.append(loss)
                all_pred.append(pred)
                all_y.append(y)

        pred_cat = torch.cat(all_pred, dim=0).numpy()
        y_cat = torch.cat(all_y, dim=0).numpy()
        ic = information_coefficient(pred_cat, y_cat)
        icir = ic_information_ratio(pred_cat, y_cat)
        return {
            "loss": float(sum(losses) / max(len(losses), 1)),
            "ic": float(ic),
            "icir": float(icir),
        }

    # ------------------------------------------------------------------
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        run_name: str = "run",
    ) -> dict:
        if self._wandb is not None:
            self._wandb.init(
                project=self.log_cfg.wandb_project,
                entity=self.log_cfg.wandb_entity,
                name=run_name,
                reinit=True,
            )

        best_val_ic = -float("inf")
        best_state: Optional[dict] = None
        epochs_without_improve = 0
        history: list[dict] = []

        for epoch in range(1, self.cfg.epochs + 1):
            train_metrics = self._run_epoch(train_loader, train=True, desc=f"train ep{epoch}")
            val_metrics = self._run_epoch(val_loader, train=False, desc=f"val   ep{epoch}")

            if self.scheduler is not None:
                self.scheduler.step()

            row = {"epoch": epoch}
            row.update({f"train_{k}": v for k, v in train_metrics.items()})
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            history.append(row)

            logger.info(
                "ep %d | train loss %.4f IC %.4f | val loss %.4f IC %.4f ICIR %.3f",
                epoch,
                train_metrics["loss"], train_metrics["ic"],
                val_metrics["loss"], val_metrics["ic"], val_metrics["icir"],
            )
            if self._wandb is not None:
                self._wandb.log(row)

            if val_metrics["ic"] > best_val_ic:
                best_val_ic = val_metrics["ic"]
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= self.cfg.early_stopping_patience:
                    logger.info("Early stopping at epoch %d (no val IC improvement).", epoch)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        if self._wandb is not None:
            self._wandb.finish()

        ckpt_path = os.path.join(
                                self.log_cfg.checkpoint_dir,
                                self.log_cfg.run_id,
                                f"{run_name}.pt",
                                )
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({"model_state": self.model.state_dict(), "history": history}, ckpt_path)
        logger.info("Saved best checkpoint to %s", ckpt_path)

        return {"best_val_ic": best_val_ic, "history": history, "checkpoint": ckpt_path}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        all_pred: list[torch.Tensor] = []
        all_y: list[torch.Tensor] = []
        for batch in tqdm(loader, desc="test", leave=False):
            x_seq = batch["x_seq"].to(self.device)
            y = batch["y"].to(self.device)
            pred = self.model(x_seq, batch["edge_index"], batch["edge_weight"])
            all_pred.append(pred.detach().cpu())
            all_y.append(y.detach().cpu())

        pred_cat = torch.cat(all_pred, dim=0).numpy()
        y_cat = torch.cat(all_y, dim=0).numpy()
        ic = information_coefficient(pred_cat, y_cat)
        icir = ic_information_ratio(pred_cat, y_cat)
        sharpe = sharpe_ratio_from_signals(pred_cat, y_cat)
        return {"ic": float(ic), "icir": float(icir), "sharpe": float(sharpe)}
