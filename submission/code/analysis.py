"""
Aggregation and model-selection logic.

Kept separate from plotting and from the experiment drivers so that the
selection rule is a single, auditable function rather than something buried in
a figure script.

The selection rule (Section 4.5 of the report) implements the four criteria in
the brief in an explicit, reproducible order:

1.  **Validation performance.**  Rank the 48 configurations by mean final-epoch
    validation MSE over the three seeds.
2.  **Statistical indistinguishability.**  Seed-to-seed noise is not
    negligible with only three runs, so instead of blindly taking the rank-1
    configuration we form a *candidate set* with the one-standard-error rule:
    every configuration whose mean validation MSE is within one standard error
    of the best configuration's mean is treated as tied on criterion 1.
3.  **Stability.**  Within the candidate set, discard configurations whose
    across-seed standard deviation exceeds the candidate-set median -- an
    unstable configuration is a worse engineering choice even at equal mean.
4.  **Training time (tie-break) and convergence.**  Among the survivors, take
    the one with the lowest mean training time; convergence speed
    (``epochs_to_converge``) is reported alongside and used to break any
    remaining tie.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CONFIG_KEYS = ["lr", "batch_size", "hidden_size"]


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-seed runs into one row per (node, configuration)."""
    g = runs.groupby(["node"] + CONFIG_KEYS, as_index=False)
    agg = g.agg(
        n_seeds=("seed", "count"),
        n_parameters=("n_parameters", "first"),
        val_mse_mean=("final_val_mse", "mean"),
        val_mse_std=("final_val_mse", "std"),
        val_rmse_mean=("final_val_rmse_mph", "mean"),
        val_rmse_std=("final_val_rmse_mph", "std"),
        val_mae_mean=("final_val_mae_mph", "mean"),
        train_mse_mean=("final_train_mse", "mean"),
        best_val_mse_mean=("best_val_mse", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
        converge_epoch_mean=("epochs_to_converge", "mean"),
        time_mean=("train_time_s", "mean"),
        time_std=("train_time_s", "std"),
        cpu_time_mean=("train_cpu_s", "mean"),
        wall_time_mean=("train_time_wall_s", "mean"),
        epoch_time_max=("epoch_time_max_s", "max"),
    )
    # Coefficient of variation across seeds: a scale-free stability measure.
    agg["val_mse_cv_pct"] = 100.0 * agg["val_mse_std"] / agg["val_mse_mean"]
    # Positive => the model does better on training data than validation data.
    agg["generalisation_gap"] = agg["val_mse_mean"] - agg["train_mse_mean"]
    return agg.sort_values(["node", "val_mse_mean"]).reset_index(drop=True)


@dataclass
class Selection:
    """Outcome of the selection rule, with the audit trail."""

    node: str
    chosen: pd.Series
    rank1: pd.Series
    candidates: pd.DataFrame     # step 2: within one standard error of the best
    stable: pd.DataFrame         # step 3: candidates at/below median seed std
    se_threshold: float

    def describe(self) -> str:
        c = self.chosen
        return (f"node {self.node}: lr={c['lr']}, batch={int(c['batch_size'])}, "
                f"hidden={int(c['hidden_size'])} "
                f"(val MSE {c['val_mse_mean']:.5f} +/- {c['val_mse_std']:.5f}, "
                f"RMSE {c['val_rmse_mean']:.3f} mph, {c['time_mean']:.1f} s)")


def select_best(agg_node: pd.DataFrame) -> Selection:
    """Apply the four-step selection rule to one node's aggregated results."""
    a = agg_node.sort_values("val_mse_mean").reset_index(drop=True)
    rank1 = a.iloc[0]

    # Step 2 -- one-standard-error rule.
    se = rank1["val_mse_std"] / np.sqrt(rank1["n_seeds"])
    threshold = rank1["val_mse_mean"] + se
    candidates = a[a["val_mse_mean"] <= threshold].copy()

    # Step 3 -- stability filter (median across-seed std of the candidate set).
    median_std = candidates["val_mse_std"].median()
    stable = candidates[candidates["val_mse_std"] <= median_std].copy()
    if stable.empty:                                   # cannot happen with a median
        stable = candidates.copy()

    # Step 4 -- cheapest to train; convergence speed breaks any remaining tie.
    stable = stable.sort_values(["time_mean", "converge_epoch_mean"])
    chosen = stable.iloc[0]

    return Selection(
        node=str(rank1["node"]),
        chosen=chosen,
        rank1=rank1,
        candidates=candidates,
        stable=stable,
        se_threshold=float(threshold),
    )


def marginal_effects(agg_node: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Mean +/- std of the key metrics for each level of each hyper-parameter,
    marginalising over the other two (a main-effects view of the grid)."""
    out = {}
    for k in CONFIG_KEYS:
        out[k] = (
            agg_node.groupby(k)
            .agg(
                val_rmse_mean=("val_rmse_mean", "mean"),
                val_rmse_min=("val_rmse_mean", "min"),
                val_rmse_max=("val_rmse_mean", "max"),
                val_mse_mean=("val_mse_mean", "mean"),
                seed_std_mean=("val_mse_std", "mean"),
                time_mean=("time_mean", "mean"),
                converge_mean=("converge_epoch_mean", "mean"),
                gap_mean=("generalisation_gap", "mean"),
                n_configs=("val_mse_mean", "count"),
            )
            .reset_index()
        )
    return out


def load_curves(npz_path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as z:
        return {k: z[k] for k in z.files}


def mean_curve(curves: dict[str, np.ndarray], node: str, lr: float, bs: int,
               hidden: int, split: str, seeds=(0, 1, 2)) -> np.ndarray:
    """Seed-averaged loss curve for one configuration."""
    stack = [curves[f"{node}|{lr}|{bs}|{hidden}|{s}|{split}"] for s in seeds]
    return np.mean(np.vstack(stack), axis=0)
