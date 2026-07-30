"""
Step 6 -- choose the six configurations carried forward to Question 2.

The brief asks for six configurations selected "based on your findings in
question 1".  Picking the six best Q1 configurations would answer only a
narrow question (do the winners stay winners?), so the six are split between
two purposes:

*   **Three transfer candidates** -- the best Q1 configuration at each batch
    size (32, 64, 128).  These are all strong on node 716339 but sit at
    different points on the accuracy/training-cost trade-off, so they test
    whether the *set* of good configurations transfers.
*   **Three single-axis probes** around the Q1 optimum -- learning rate one
    grid step down, one step up, and hidden nodes one step up.  These test
    whether the *location* of the optimum moves when the target series
    changes, which is the question the node comparison actually turns on.

Duplicates are removed and the list is back-filled from the Q1 leaderboard if
the two rules happen to overlap, so exactly six configurations are always
produced.  The result is written to ``results/q2_configs.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis import select_best
from run_q1 import BATCH_SIZES, HIDDEN_SIZES, LEARNING_RATES

RESULTS = Path(__file__).resolve().parent / "results"
N_CONFIGS = 6


def _step(levels: tuple, value, delta: int):
    """Neighbouring grid level, clamped to the ends of the range."""
    ordered = sorted(levels)
    i = min(max(ordered.index(value) + delta, 0), len(ordered) - 1)
    return ordered[i]


def main() -> None:
    agg = pd.read_csv(RESULTS / "q1_configs.csv")
    agg["node"] = agg["node"].astype(str)
    sel = select_best(agg)
    opt = sel.chosen
    o_lr, o_bs, o_h = opt["lr"], int(opt["batch_size"]), int(opt["hidden_size"])

    picks: list[tuple] = []
    reasons: list[str] = []

    def add(lr, bs, h, why):
        key = (float(lr), int(bs), int(h))
        if key not in picks:
            picks.append(key)
            reasons.append(why)

    # (a) transfer candidates -- best Q1 configuration at each batch size
    for bs in BATCH_SIZES:
        best = agg[agg.batch_size == bs].sort_values("val_mse_mean").iloc[0]
        add(best["lr"], bs, int(best["hidden_size"]),
            f"best Q1 configuration at batch size {bs} "
            f"(val RMSE {best['val_rmse_mean']:.3f} mph)")

    # (b) single-axis probes around the Q1 optimum
    add(_step(LEARNING_RATES, o_lr, -1), o_bs, o_h,
        "Q1 optimum with learning rate one grid step lower")
    add(_step(LEARNING_RATES, o_lr, +1), o_bs, o_h,
        "Q1 optimum with learning rate one grid step higher")
    add(o_lr, o_bs, _step(HIDDEN_SIZES, o_h, +1),
        "Q1 optimum with hidden nodes one grid step higher")

    # (c) back-fill from the Q1 leaderboard if the rules overlapped
    for _, row in agg.sort_values("val_mse_mean").iterrows():
        if len(picks) >= N_CONFIGS:
            break
        add(row["lr"], int(row["batch_size"]), int(row["hidden_size"]),
            f"back-fill: next best Q1 configuration "
            f"(val RMSE {row['val_rmse_mean']:.3f} mph)")

    picks, reasons = picks[:N_CONFIGS], reasons[:N_CONFIGS]

    payload = {
        "q1_optimum": {"lr": o_lr, "batch_size": o_bs, "hidden_size": o_h},
        "configs": [{"lr": lr, "batch_size": bs, "hidden_size": h,
                     "rationale": why}
                    for (lr, bs, h), why in zip(picks, reasons)],
    }
    (RESULTS / "q2_configs.json").write_text(json.dumps(payload, indent=2))

    print(f"Q1 optimum: lr={o_lr}, batch={o_bs}, hidden={o_h}\n")
    for i, ((lr, bs, h), why) in enumerate(zip(picks, reasons), start=1):
        print(f"  C{i}: lr={lr:<7} bs={bs:<4} h={h:<4}  -- {why}")


if __name__ == "__main__":
    main()
