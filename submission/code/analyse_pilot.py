"""
Step 2 -- turn the pilot runs into a justified epoch budget.

Reads ``results/pilot_runs.csv`` / ``results/pilot_curves.npz``, produces
Figure 2 (validation loss over 100 epochs for the five bracketing
configurations) and writes ``results/epoch_budget.json``, which ``run_q1.py``
and ``run_q2.py`` then read.

Decision rule
-------------
For each pilot configuration, smooth the seed-averaged validation curve with a
centred 5-epoch moving average and find the first epoch at which it comes
within 1 % of its own best value (``stats_utils.convergence_epoch``).  The
budget is the maximum of those epochs over all five configurations -- i.e.
long enough for the slowest-learning corner of the grid -- plus a 50 % safety
margin, rounded up to the next multiple of 10 and capped at the 100 epochs the
pilot actually observed.

The margin matters because the budget is applied to 48 configurations, not
just these five, and because the pilot deliberately samples the corners rather
than the interior of the grid.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vizstyle as vs
from analysis import load_curves, mean_curve
from run_pilot import NODE, PILOT_CONFIGS, PILOT_EPOCHS, SEEDS
from stats_utils import convergence_epoch, moving_average

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

SAFETY_MARGIN = 1.5   # budget = 1.5 x the slowest observed convergence epoch


def main() -> None:
    vs.apply_style()
    FIGURES.mkdir(exist_ok=True)
    curves = load_curves(RESULTS / "pilot_curves.npz")

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax_val, ax_zoom = axes

    for i, (lr, bs, h) in enumerate(PILOT_CONFIGS):
        val = mean_curve(curves, NODE, lr, bs, h, "val", SEEDS)
        tr = mean_curve(curves, NODE, lr, bs, h, "train", SEEDS)
        smooth = moving_average(val, 5)
        ce = convergence_epoch(val)
        rows.append({"lr": lr, "batch_size": bs, "hidden_size": h,
                     "convergence_epoch": ce,
                     "val_mse_at_convergence": float(val[ce - 1]),
                     "val_mse_final": float(val[-1]),
                     "best_epoch": int(np.argmin(val)) + 1,
                     "best_val_mse": float(val.min()),
                     "smoothed_min": float(smooth.min())})

        st = vs.series_style(i)
        label = f"lr={lr}, bs={bs}, h={h}"
        epochs = np.arange(1, PILOT_EPOCHS + 1)
        ax_val.plot(epochs, val, color=st["color"], dashes=st["dashes"],
                    label=label, linewidth=2.0)
        ax_val.plot(epochs, tr, color=st["color"], dashes=st["dashes"],
                    linewidth=0.9, alpha=0.45)
        # the zoom panel shows the smoothed trend the decision rule acts on
        ax_zoom.plot(epochs, val, color=st["color"], linewidth=0.7, alpha=0.25)
        ax_zoom.plot(epochs, smooth, color=st["color"], dashes=st["dashes"],
                     label=label, linewidth=2.0)
        ax_zoom.plot([ce], [smooth[ce - 1]], marker="o", markersize=7,
                     markerfacecolor="none", markeredgecolor=st["color"],
                     markeredgewidth=1.6, linestyle="none")

    df = pd.DataFrame(rows)
    slowest = int(df["convergence_epoch"].max())
    budget = int(np.ceil(slowest * SAFETY_MARGIN / 10.0) * 10)
    budget = min(budget, PILOT_EPOCHS)

    vs.titled(ax_val, "Pilot: loss over 100 epochs, node 716339",
              "bold = validation, faint = training (seed-averaged, 3 seeds)")
    ax_val.set_xlabel("Epoch")
    ax_val.set_ylabel("MSE (standardised)")
    ax_val.set_yscale("log")
    ax_val.legend(loc="upper right", ncol=1)

    vs.titled(ax_zoom, f"Chosen budget = {budget} epochs",
              "bold = 5-epoch moving average, rings = 1%-of-best convergence point")
    ax_zoom.set_xlabel("Epoch")
    ax_zoom.set_ylabel("Validation MSE (standardised)")
    lo = min(r["best_val_mse"] for r in rows)
    ax_zoom.set_ylim(lo * 0.985, lo * 1.14)
    ax_zoom.axvline(budget, color=vs.HIGHLIGHT, linewidth=1.4, dashes=(4, 2))
    ax_zoom.annotate(f"budget = {budget}", xy=(budget, lo * 1.135),
                     xytext=(-6, 0), textcoords="offset points", ha="right",
                     color=vs.HIGHLIGHT, fontsize=8, va="top")
    ax_zoom.legend(loc="lower left", fontsize=7)

    fig.tight_layout()
    vs.save(fig, FIGURES / "fig02_epoch_budget.png")

    df.to_csv(RESULTS / "pilot_summary.csv", index=False)
    (RESULTS / "epoch_budget.json").write_text(json.dumps({
        "epochs": budget,
        "slowest_convergence_epoch": slowest,
        "safety_margin": SAFETY_MARGIN,
        "rule": ("max over the five pilot configurations of the first epoch at "
                 "which the 5-epoch moving average of seed-averaged validation "
                 "MSE comes within 1% of its own best value, times a 1.5 safety "
                 "margin, rounded up to a multiple of 10 and capped at 100"),
        "per_config_convergence_epoch": {
            f"lr={r['lr']},bs={r['batch_size']},h={r['hidden_size']}":
                int(r["convergence_epoch"]) for r in rows},
    }, indent=2))

    print(df.to_string(index=False))
    print(f"\nslowest convergence epoch: {slowest} -> budget {budget}")


if __name__ == "__main__":
    main()
