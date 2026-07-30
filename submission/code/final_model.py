"""
Step 5 -- retrain the selected configuration and benchmark it against the
persistence (last-value) baseline.

Produces Figure 8 and ``results/final_model.json``.

The persistence model predicts ``y_hat(t+1) = y(t)``.  On a 5-minute-ahead
task it is a genuinely strong baseline, so beating it is the real test of
whether the MLP has learned anything.  We report:

*   RMSE and MAE in mph on the full validation split;
*   the same metrics split by traffic regime (congested vs free-flow), because
    node 716339 is strongly bimodal and the aggregate figure hides where the
    error actually lives;
*   a *sensitivity check* restricted to validation windows containing no 0 mph
    readings.  Zeros are METR-LA's missing-data code; this study retains them
    as ordinary observations (see the report, Section 3.2), and this check
    quantifies how much of the headline error that decision accounts for.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import vizstyle as vs
from data import persistence_metrics, prepare_node
from run_q1 import EPOCHS, NODE, SEEDS
from train import run_experiment

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

CONGESTION_THRESHOLD = 40.0   # mph; the trough between the two modes of node 716339


def _metrics(pred: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    err = pred - actual
    return {"rmse_mph": float(np.sqrt(np.mean(err**2))),
            "mae_mph": float(np.mean(np.abs(err))),
            "n": int(len(err))}


def main() -> None:
    vs.apply_style()
    torch.set_num_threads(4)
    sel = json.loads((RESULTS / "q1_selection.json").read_text())["chosen"]
    lr, bs, h = sel["lr"], int(sel["batch_size"]), int(sel["hidden_size"])
    print(f"retraining selected configuration: lr={lr}, batch={bs}, hidden={h}, "
          f"{EPOCHS} epochs")

    d = prepare_node(NODE)
    runs = [run_experiment(d, lr, bs, h, seed, EPOCHS, keep_predictions=True)
            for seed in SEEDS]

    # Report the median-performing seed so the figure reflects a typical run
    # rather than a lucky one.
    order = np.argsort([r.final_val_mse for r in runs])
    median_run = runs[order[len(order) // 2]]
    pred = median_run.val_pred_mph
    actual = d.y_val_mph
    persist = d.persistence_mph

    congested = actual < CONGESTION_THRESHOLD
    clean = ~d.val_zero_mask
    # The congested bucket necessarily contains every zero-coded reading, so the
    # regime split is repeated on zero-free windows to show that the congestion
    # advantage is not just an artefact of the missing-data code.
    scopes = {
        "all": np.ones_like(congested),
        "congested": congested,
        "free_flow": ~congested,
        "zero_free_windows": clean,
        "congested_zero_free": congested & clean,
        "free_flow_zero_free": (~congested) & clean,
    }

    out = {
        "config": {"lr": lr, "batch_size": bs, "hidden_size": h,
                   "epochs": EPOCHS, "n_parameters": median_run.n_parameters},
        "seeds": {
            "val_rmse_mph": [r.final_val_rmse_mph for r in runs],
            "val_mae_mph": [r.final_val_mae_mph for r in runs],
            "val_mse_scaled": [r.final_val_mse for r in runs],
            "train_time_s": [r.train_time_s for r in runs],
        },
        "mlp": {k: _metrics(pred[m], actual[m]) for k, m in scopes.items()},
        "persistence": {k: _metrics(persist[m], actual[m])
                        for k, m in scopes.items()},
        "persistence_full_split": persistence_metrics(d),
        "congestion_threshold_mph": CONGESTION_THRESHOLD,
        "zero_free_fraction": float(clean.mean()),
        "zero_share_of_congested": float(
            (actual[congested] == 0.0).mean()),
    }
    for scope in scopes:
        p = out["persistence"][scope]["rmse_mph"]
        m = out["mlp"][scope]["rmse_mph"]
        out.setdefault("skill_vs_persistence_pct", {})[scope] = 100.0 * (p - m) / p

    (RESULTS / "final_model.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(RESULTS / "final_predictions.npz",
                        pred=pred, actual=actual, persistence=persist,
                        zero_free=clean)

    # ------------------------------------------------------------ figure 8
    fig = plt.figure(figsize=(10.2, 6.6))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.34)

    # (A) a two-day slice of the validation period
    axA = fig.add_subplot(gs[0, :])
    seg = slice(1200, 1200 + 576)          # 576 x 5 min = 48 h
    t = np.arange(seg.stop - seg.start) * 5 / 60.0
    axA.plot(t, actual[seg], color=vs.INK_SECONDARY, linewidth=1.6,
             label="observed", zorder=3)
    axA.plot(t, pred[seg], color=vs.SERIES[0], dashes=(5, 2), linewidth=1.6,
             label="MLP", zorder=4)
    axA.plot(t, persist[seg], color=vs.SERIES[1], dashes=(1.6, 1.6),
             linewidth=1.2, label="persistence", zorder=2)
    axA.set_xlabel("Hours from start of slice")
    axA.set_ylabel("Speed (mph)")
    axA.set_xlim(0, t[-1])
    axA.legend(loc="lower left", ncol=3)
    vs.titled(axA, "A  48 hours of the validation period",
              f"node {NODE}; selected MLP (lr={lr}, batch={bs}, hidden={h}) "
              f"vs the last-value baseline")

    # (B) predicted vs observed
    axB = fig.add_subplot(gs[1, 0])
    axB.plot(actual, pred, linestyle="none", marker="o", markersize=1.6,
             color=vs.SERIES[0], alpha=0.18, markeredgewidth=0)
    axB.plot([0, 72], [0, 72], color=vs.REFERENCE, linewidth=1.2, dashes=(4, 2))
    axB.set_xlabel("Observed (mph)")
    axB.set_ylabel("Predicted (mph)")
    axB.set_xlim(-2, 74)
    axB.set_ylim(-2, 74)
    vs.titled(axB, "B  Predicted vs observed")

    # (C) error distribution
    axC = fig.add_subplot(gs[1, 1])
    bins = np.linspace(-25, 25, 61)
    axC.hist(persist - actual, bins=bins, histtype="step", linewidth=1.6,
             color=vs.SERIES[1], label="persistence", density=True)
    axC.hist(pred - actual, bins=bins, histtype="step", linewidth=1.6,
             color=vs.SERIES[0], label="MLP", density=True)
    axC.set_xlabel("Prediction error (mph)")
    axC.set_ylabel("Density")
    axC.set_yscale("log")
    axC.legend(loc="upper right")
    vs.titled(axC, "C  Error distribution")

    # (D) RMSE by regime
    axD = fig.add_subplot(gs[1, 2])
    bar_scopes = ["all", "congested", "free_flow", "congested_zero_free",
                  "free_flow_zero_free"]
    names = ["All", f"<{CONGESTION_THRESHOLD:.0f}", f"≥{CONGESTION_THRESHOLD:.0f}",
             f"<{CONGESTION_THRESHOLD:.0f}\nno 0", f"≥{CONGESTION_THRESHOLD:.0f}\nno 0"]
    x = np.arange(len(bar_scopes))
    w = 0.38
    axD.bar(x - w / 2 - 0.01,
            [out["persistence"][s]["rmse_mph"] for s in bar_scopes],
            width=w, color=vs.SERIES[1], label="persistence")
    axD.bar(x + w / 2 + 0.01, [out["mlp"][s]["rmse_mph"] for s in bar_scopes],
            width=w, color=vs.SERIES[0], label="MLP")
    for i, s in enumerate(bar_scopes):
        axD.annotate(f"{out['persistence'][s]['rmse_mph']:.1f}",
                     xy=(i - w / 2 - 0.01, out["persistence"][s]["rmse_mph"]),
                     xytext=(0, 2.5), textcoords="offset points", ha="center",
                     fontsize=6.2, color=vs.INK_SECONDARY)
        axD.annotate(f"{out['mlp'][s]['rmse_mph']:.1f}",
                     xy=(i + w / 2 + 0.01, out["mlp"][s]["rmse_mph"]),
                     xytext=(0, 2.5), textcoords="offset points", ha="center",
                     fontsize=6.2, color=vs.INK_SECONDARY)
    axD.set_xticks(x, names, fontsize=6.5)
    axD.set_xlabel("Speed regime (mph)")
    axD.set_ylabel("Validation RMSE (mph)")
    axD.set_ylim(0, max(out["persistence"][s]["rmse_mph"]
                        for s in bar_scopes) * 1.3)
    axD.legend(loc="upper right", fontsize=7)
    axD.grid(axis="x", visible=False)
    vs.titled(axD, "D  RMSE by traffic regime")

    fig.suptitle("Figure 8  Selected model vs the persistence baseline, node 716339",
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    vs.save(fig, FIGURES / "fig08_final_vs_persistence.png")

    print(json.dumps({k: out[k] for k in ("mlp", "persistence",
                                          "skill_vs_persistence_pct")}, indent=2))


if __name__ == "__main__":
    main()
