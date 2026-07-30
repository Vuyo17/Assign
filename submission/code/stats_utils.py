"""Small statistics helpers, implemented here to keep the dependency set to
numpy / pandas / matplotlib / torch."""

from __future__ import annotations

import numpy as np
import pandas as pd


def moving_average(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred moving average with edge padding (output length == input)."""
    x = np.asarray(x, dtype=float)
    if k <= 1 or k > len(x):
        return x
    pad = k // 2
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), np.ones(k) / k,
                       mode="valid")[: len(x)]


def convergence_epoch(curve, tol: float = 0.01, smooth: int = 5) -> int:
    """First epoch (1-indexed) at which the validation curve has come within
    ``tol`` (relative) of its own best value.

    The curve is smoothed with a centred 5-epoch moving average first.  Without
    smoothing, mini-batch noise makes high-learning-rate curves oscillate by
    more than 1 % indefinitely, so any "stays inside a band from here on"
    criterion never triggers and reports the full budget for a curve that has
    visibly been flat for 70 epochs.  Smoothing measures what we actually want
    to know -- when the *trend* stopped improving.
    """
    s = moving_average(np.asarray(curve, dtype=float), smooth)
    target = s.min() * (1.0 + tol)
    hits = np.nonzero(s <= target)[0]
    return int(hits[0]) + 1 if len(hits) else len(s)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (Pearson correlation of the mid-ranks)."""
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
