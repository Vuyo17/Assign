"""
Parallel experiment driver.

Every experiment in this study is a ``(node, lr, batch_size, hidden_size,
seed, epochs)`` tuple.  :func:`run_grid` farms those tuples out to a process
pool (the models are small, so process-level parallelism scales far better
than intra-op threading) and writes two artefacts per experiment set:

*   ``<name>_runs.csv``  -- one row per run with all summary metrics;
*   ``<name>_curves.npz`` -- the per-epoch train/validation loss curves,
    keyed by ``"<node>|<lr>|<bs>|<hidden>|<seed>|train"`` / ``...|val``.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Threads per worker process.  8 physical cores / 4 workers = 2 each; this was
# measured to be the fastest configuration for these model sizes.
THREADS_PER_WORKER = 2
N_WORKERS = 4

_CACHE: dict[str, object] = {}


def _init_worker() -> None:
    torch.set_num_threads(THREADS_PER_WORKER)


def _get_node(node: str):
    """Per-process cache so the CSV is parsed once per worker, not per run."""
    from data import prepare_node

    if node not in _CACHE:
        _CACHE[node] = prepare_node(node)
    return _CACHE[node]


def _work(task: tuple) -> tuple[dict, np.ndarray, np.ndarray]:
    from train import run_experiment

    node, lr, bs, hidden, seed, epochs = task
    torch.set_num_threads(THREADS_PER_WORKER)
    d = _get_node(node)
    r = run_experiment(d, lr=lr, batch_size=bs, hidden_size=hidden,
                       seed=seed, epochs=epochs)
    return r.as_row(), np.asarray(r.train_loss), np.asarray(r.val_loss)


def curve_key(row: dict, split: str) -> str:
    return (f"{row['node']}|{row['lr']}|{row['batch_size']}|"
            f"{row['hidden_size']}|{row['seed']}|{split}")


def run_grid(tasks: list[tuple], name: str, verbose: bool = True) -> pd.DataFrame:
    """Execute ``tasks`` in parallel and persist the results."""
    rows: list[dict] = []
    curves: dict[str, np.ndarray] = {}

    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker) as pool:
        for i, (row, tr, va) in enumerate(pool.map(_work, tasks), start=1):
            rows.append(row)
            curves[curve_key(row, "train")] = tr
            curves[curve_key(row, "val")] = va
            if verbose:
                print(
                    f"[{i:4d}/{len(tasks)}] node={row['node']} "
                    f"lr={row['lr']:<7} bs={row['batch_size']:<4} "
                    f"h={row['hidden_size']:<4} seed={row['seed']} "
                    f"val_mse={row['final_val_mse']:.5f} "
                    f"rmse={row['final_val_rmse_mph']:.3f} mph "
                    f"({row['train_time_s']:.1f}s est / "
                    f"{row['train_time_wall_s']:.1f}s wall)",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"{name}_runs.csv", index=False)
    np.savez_compressed(RESULTS_DIR / f"{name}_curves.npz", **curves)
    if verbose:
        print(f"\nwrote {RESULTS_DIR / (name + '_runs.csv')} ({len(df)} runs)")
    return df
