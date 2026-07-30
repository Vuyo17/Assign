"""
Data loading, windowing, splitting and scaling for the METR-LA traffic-speed
forecasting experiments.

Design decisions (all justified in the report):

*   **Task.** Given the previous ``W = 12`` speed readings (60 minutes) for a
    single sensor, predict the reading at horizon ``h = 1`` (+5 minutes).
*   **Split.** A *chronological* 80:20 train:validation split.  The series is
    cut at ``t_split = floor(0.8 * T)``; every window whose *target* index is
    ``< t_split`` is a training window, every window whose target index is
    ``>= t_split`` is a validation window.  No training target is ever drawn
    from the validation period, so there is no look-ahead leakage.  The first
    few validation windows legitimately read their *inputs* from the tail of
    the training period -- at deployment time the recent past is always
    available, so this is not leakage.
*   **Scaling.** Standardisation (z-score).  The mean and standard deviation
    are estimated on the training portion of the series *only* and then
    applied to both splits, as required by the brief.
*   **Missing data.** METR-LA encodes missing readings as ``0.0``.  Following
    the configuration agreed for this study, zeros are retained and treated as
    ordinary speed observations; no window is discarded and no imputation is
    performed.  ``zero_mask`` records where they occur so that the effect of
    this choice can be quantified in the report's sensitivity appendix.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Repository layout: <root>/code/data.py, <root>/../metr-la.csv
DEFAULT_CSV = Path(__file__).resolve().parents[2] / "metr-la.csv"

WINDOW = 12          # input window size (12 x 5 min = 1 hour), fixed by the brief
HORIZON = 1          # predict t+1 (i.e. +5 minutes)
TRAIN_FRACTION = 0.8


@dataclass
class NodeData:
    """Windowed, scaled tensors for one sensor node plus the metadata needed
    to convert predictions back to miles per hour."""

    node: str
    x_train: torch.Tensor      # (n_train, WINDOW)  standardised
    y_train: torch.Tensor      # (n_train, 1)       standardised
    x_val: torch.Tensor        # (n_val, WINDOW)
    y_val: torch.Tensor        # (n_val, 1)
    mean: float                # training-set mean  (mph)
    std: float                 # training-set std   (mph)
    y_val_mph: np.ndarray      # (n_val,) validation targets in mph
    persistence_mph: np.ndarray  # (n_val,) last observed value of each window
    val_zero_mask: np.ndarray  # (n_val,) True where the window contains a 0.0

    @property
    def n_train(self) -> int:
        return self.x_train.shape[0]

    @property
    def n_val(self) -> int:
        return self.x_val.shape[0]


def load_series(node: str, csv_path: Path | str = DEFAULT_CSV) -> pd.Series:
    """Return the raw speed series (mph) for one sensor id."""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if node not in df.columns:
        raise KeyError(f"sensor {node!r} not in {list(df.columns)}")
    return df[node].astype("float64")


def _make_windows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sliding windows over a 1-D array.

    Returns ``(X, y, target_index)`` where ``X[i] = values[t-WINDOW : t]``,
    ``y[i] = values[t]`` and ``target_index[i] = t`` for
    ``t = WINDOW + HORIZON - 1, ..., len(values) - 1``.
    """
    t0 = WINDOW + HORIZON - 1
    idx = np.arange(t0, len(values))
    # window i ends HORIZON steps before its target
    offsets = np.arange(-WINDOW - HORIZON + 1, -HORIZON + 1)
    X = values[idx[:, None] + offsets[None, :]]
    y = values[idx]
    return X, y, idx


def prepare_node(
    node: str,
    csv_path: Path | str = DEFAULT_CSV,
    train_fraction: float = TRAIN_FRACTION,
) -> NodeData:
    """Build the train/validation tensors for one sensor node."""
    series = load_series(node, csv_path)
    values = series.to_numpy()
    T = len(values)

    t_split = int(np.floor(train_fraction * T))

    # --- scaling statistics: TRAINING PORTION OF THE SERIES ONLY -----------
    train_values = values[:t_split]
    mean = float(train_values.mean())
    std = float(train_values.std(ddof=0))
    if std == 0.0:                                  # pathological, never hit here
        std = 1.0

    X, y, target_idx = _make_windows(values)
    is_train = target_idx < t_split

    Xs = (X - mean) / std
    ys = (y - mean) / std

    x_train = torch.tensor(Xs[is_train], dtype=torch.float32)
    y_train = torch.tensor(ys[is_train], dtype=torch.float32).unsqueeze(1)
    x_val = torch.tensor(Xs[~is_train], dtype=torch.float32)
    y_val = torch.tensor(ys[~is_train], dtype=torch.float32).unsqueeze(1)

    # Persistence baseline: predict the most recently observed value, i.e. the
    # last column of the (unscaled) input window.
    persistence_mph = X[~is_train][:, -1].copy()
    y_val_mph = y[~is_train].copy()

    # Windows in which a 0.0 (METR-LA's missing code) appears anywhere.
    val_block = np.concatenate([X[~is_train], y[~is_train][:, None]], axis=1)
    val_zero_mask = (val_block == 0.0).any(axis=1)

    return NodeData(
        node=node,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        mean=mean,
        std=std,
        y_val_mph=y_val_mph,
        persistence_mph=persistence_mph,
        val_zero_mask=val_zero_mask,
    )


def persistence_metrics(d: NodeData) -> dict[str, float]:
    """RMSE / MAE (mph) and standardised MSE of the last-value baseline."""
    err = d.persistence_mph - d.y_val_mph
    return {
        "val_rmse_mph": float(np.sqrt(np.mean(err**2))),
        "val_mae_mph": float(np.mean(np.abs(err))),
        "val_mse_scaled": float(np.mean((err / d.std) ** 2)),
    }


if __name__ == "__main__":  # quick sanity check
    for n in ("716339", "737529", "773906"):
        d = prepare_node(n)
        print(
            f"{n}: train={d.n_train} val={d.n_val} "
            f"mean={d.mean:.3f} std={d.std:.3f} "
            f"persistence={persistence_metrics(d)}"
        )
