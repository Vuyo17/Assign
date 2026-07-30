"""
Training / evaluation engine for the MLP traffic-speed experiments.

A single call to :func:`run_experiment` trains one (learning rate, batch size,
hidden size, seed) configuration for a fixed number of epochs and returns the
per-epoch loss curves together with the summary metrics used for model
selection.

Implementation note
-------------------
The models here are tiny (at most 1 793 parameters) and the dataset fits
comfortably in memory, so ``torch.utils.data.DataLoader`` would spend most of
the wall-clock time on Python-side batching overhead rather than on the
arithmetic we actually want to measure.  Mini-batches are therefore formed by
indexing pre-loaded tensors with a fresh random permutation each epoch, which
is mathematically identical to ``DataLoader(shuffle=True, drop_last=False)``
but makes the reported *training time* a fair reflection of the optimisation
cost of each configuration.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from data import NodeData
from model import MLP, count_parameters
from stats_utils import convergence_epoch


def set_seed(seed: int) -> None:
    """Seed every RNG that can influence a run (init order + batch order)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class RunResult:
    """Everything recorded for one training run."""

    node: str
    lr: float
    batch_size: int
    hidden_size: int
    seed: int
    epochs: int
    n_parameters: int
    train_time_s: float          # robust estimate: median epoch time x epochs
    train_time_wall_s: float = 0.0   # raw sum of epoch times (audit)
    train_cpu_s: float = 0.0         # process CPU time, summed over threads
    epoch_time_max_s: float = 0.0    # slowest single epoch (outlier detection)
    train_loss: list[float] = field(default_factory=list)  # MSE, standardised
    val_loss: list[float] = field(default_factory=list)     # MSE, standardised

    # --- summary metrics (all evaluated at the final epoch) ---------------
    final_train_mse: float = 0.0
    final_val_mse: float = 0.0
    final_val_rmse_mph: float = 0.0
    final_val_mae_mph: float = 0.0
    best_val_mse: float = 0.0
    best_epoch: int = 0
    epochs_to_converge: int = 0
    val_pred_mph: np.ndarray | None = None

    def as_row(self) -> dict:
        """Flat dict for the results CSV (loss curves are stored separately)."""
        return {
            "node": self.node,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "hidden_size": self.hidden_size,
            "seed": self.seed,
            "epochs": self.epochs,
            "n_parameters": self.n_parameters,
            "train_time_s": self.train_time_s,
            "train_time_wall_s": self.train_time_wall_s,
            "train_cpu_s": self.train_cpu_s,
            "epoch_time_max_s": self.epoch_time_max_s,
            "final_train_mse": self.final_train_mse,
            "final_val_mse": self.final_val_mse,
            "final_val_rmse_mph": self.final_val_rmse_mph,
            "final_val_mae_mph": self.final_val_mae_mph,
            "best_val_mse": self.best_val_mse,
            "best_epoch": self.best_epoch,
            "epochs_to_converge": self.epochs_to_converge,
        }


@torch.no_grad()
def _evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Full-split MSE on the standardised scale, plus the raw predictions."""
    model.eval()
    pred = model(x)
    return float(nn.functional.mse_loss(pred, y).item()), pred


def run_experiment(
    d: NodeData,
    lr: float,
    batch_size: int,
    hidden_size: int,
    seed: int,
    epochs: int,
    keep_predictions: bool = False,
) -> RunResult:
    """Train one configuration for ``epochs`` epochs and return its results."""
    set_seed(seed)

    model = MLP(input_size=d.x_train.shape[1], hidden_size=hidden_size)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    x_tr, y_tr = d.x_train, d.y_train
    n = x_tr.shape[0]

    train_curve: list[float] = []
    val_curve: list[float] = []
    epoch_times: list[float] = []

    cpu_start = time.process_time()
    for _ in range(epochs):
        t_epoch = time.perf_counter()
        model.train()
        perm = torch.randperm(n)
        running, seen = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]

            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()

            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]

        epoch_times.append(time.perf_counter() - t_epoch)
        train_curve.append(running / seen)          # running average over the epoch
        val_mse, _ = _evaluate(model, d.x_val, d.y_val)
        val_curve.append(val_mse)
    cpu_time = time.process_time() - cpu_start

    # Reported training time is the MEDIAN epoch time scaled to the full run.
    # The raw sum is kept for audit.  A plain sum is not usable here: these
    # runs share a machine with three sibling worker processes, and a single
    # scheduler stall or performance-counter glitch in one epoch (one was
    # observed at ~28 000 s) would otherwise dominate a criterion that model
    # selection depends on.  The median is unaffected by such an epoch.
    et = np.asarray(epoch_times)
    train_time = float(np.median(et)) * epochs

    # Final-epoch metrics on both splits (train MSE recomputed in eval mode so
    # that it is directly comparable with the validation figure).
    final_train_mse, _ = _evaluate(model, x_tr, y_tr)
    final_val_mse, val_pred = _evaluate(model, d.x_val, d.y_val)

    pred_mph = val_pred.squeeze(1).numpy() * d.std + d.mean
    err = pred_mph - d.y_val_mph

    best_epoch = int(np.argmin(val_curve))
    return RunResult(
        node=d.node,
        lr=lr,
        batch_size=batch_size,
        hidden_size=hidden_size,
        seed=seed,
        epochs=epochs,
        n_parameters=count_parameters(x_tr.shape[1], hidden_size),
        train_time_s=train_time,
        train_time_wall_s=float(et.sum()),
        train_cpu_s=float(cpu_time),
        epoch_time_max_s=float(et.max()),
        train_loss=train_curve,
        val_loss=val_curve,
        final_train_mse=final_train_mse,
        final_val_mse=final_val_mse,
        final_val_rmse_mph=float(np.sqrt(np.mean(err**2))),
        final_val_mae_mph=float(np.mean(np.abs(err))),
        best_val_mse=float(val_curve[best_epoch]),
        best_epoch=best_epoch + 1,
        epochs_to_converge=convergence_epoch(val_curve),
        val_pred_mph=pred_mph if keep_predictions else None,
    )
