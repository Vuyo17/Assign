"""
Step 4 -- analysis of the Question 1 grid (node 716339).

Produces Figures 3-7 and the result tables quoted in the report:

    fig03  train/validation loss curves, one panel per hyper-parameter
    fig04  main effects of each hyper-parameter on the four selection criteria
    fig05  validation RMSE heatmaps (learning rate x hidden nodes, per batch size)
    fig06  stability vs. accuracy, with the selection rule drawn on the plot
    fig07  overfitting check: generalisation gap and best-epoch position

    results/q1_configs.csv          all 48 configurations, aggregated
    results/q1_top10.csv            leaderboard
    results/q1_marginals_*.csv      main-effect tables
    results/q1_selection.json       the chosen configuration + audit trail
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vizstyle as vs
from analysis import aggregate, load_curves, marginal_effects, mean_curve, select_best
from data import persistence_metrics, prepare_node
from run_q1 import BATCH_SIZES, EPOCHS, HIDDEN_SIZES, LEARNING_RATES, NODE, SEEDS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

# Reference point held fixed when varying one hyper-parameter in Figure 3.
REF_LR, REF_BS, REF_HIDDEN = 0.001, 64, 64


# ---------------------------------------------------------------- figure 3
def fig_loss_curves(curves: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7), sharey=True)
    epochs = np.arange(1, EPOCHS + 1)

    panels = [
        ("Learning rate", "lr", LEARNING_RATES,
         lambda v: (v, REF_BS, REF_HIDDEN), f"batch={REF_BS}, hidden={REF_HIDDEN}"),
        ("Batch size", "batch_size", BATCH_SIZES,
         lambda v: (REF_LR, v, REF_HIDDEN), f"lr={REF_LR}, hidden={REF_HIDDEN}"),
        ("Hidden nodes", "hidden_size", HIDDEN_SIZES,
         lambda v: (REF_LR, REF_BS, v), f"lr={REF_LR}, batch={REF_BS}"),
    ]

    floor = np.inf
    for ax, (name, _key, levels, make, held) in zip(axes, panels):
        for i, v in enumerate(levels):
            lr, bs, h = make(v)
            st = vs.series_style(i)
            val = mean_curve(curves, NODE, lr, bs, h, "val", SEEDS)
            tr = mean_curve(curves, NODE, lr, bs, h, "train", SEEDS)
            floor = min(floor, val.min(), tr.min())
            ax.plot(epochs, val, color=st["color"], dashes=st["dashes"],
                    linewidth=2.0, label=f"{v}")
            ax.plot(epochs, tr, color=st["color"], dashes=st["dashes"],
                    linewidth=0.9, alpha=0.4)
        vs.titled(ax, f"{name}", held)
        ax.set_xlabel("Epoch")
        ax.legend(title=name, loc="upper right", ncol=2)
        ax.set_xlim(1, EPOCHS)

    # All curves fall by an order of magnitude in the first two epochs, which
    # on a full-range axis compresses every difference that matters into a
    # single line.  The axis is therefore clipped to the converged region; the
    # caption says so, and Figure 2 shows the full descent.
    for ax in axes:
        ax.set_ylim(floor * 0.98, floor * 1.32)

    axes[0].set_ylabel("MSE (standardised)")
    fig.suptitle("Figure 3  Training (faint) and validation (bold) loss, node 716339, "
                 "seed-averaged over 3 runs",
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    vs.save(fig, FIGURES / "fig03_loss_curves.png")


# ---------------------------------------------------------------- figure 4
def fig_main_effects(agg: pd.DataFrame) -> None:
    metrics = [
        ("val_rmse_mean", "Validation RMSE (mph)", "lower is better"),
        ("val_mse_std", "Across-seed SD of val MSE", "stability, lower is better"),
        ("time_mean", "Training time (s)", f"{EPOCHS} epochs, 2 CPU threads"),
        ("converge_epoch_mean", "Epochs to converge",
         "within 1% of own best val loss"),
    ]
    keys = [("lr", "Learning rate"), ("batch_size", "Batch size"),
            ("hidden_size", "Hidden nodes")]

    fig, axes = plt.subplots(len(metrics), 3, figsize=(10.4, 11.0))
    rng = np.random.default_rng(0)

    for r, (metric, ylabel, note) in enumerate(metrics):
        for c, (key, kname) in enumerate(keys):
            ax = axes[r, c]
            levels = sorted(agg[key].unique())
            data = [agg.loc[agg[key] == lv, metric].to_numpy() for lv in levels]
            bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                            medianprops=dict(color=vs.INK, linewidth=1.6),
                            whiskerprops=dict(color=vs.AXIS, linewidth=1.0),
                            capprops=dict(color=vs.AXIS, linewidth=1.0),
                            flierprops=dict(marker="", linestyle="none"))
            for patch in bp["boxes"]:
                patch.set(facecolor="#cde2fb", edgecolor=vs.SERIES[0], linewidth=1.2)
            for j, vals in enumerate(data, start=1):
                jitter = rng.uniform(-0.13, 0.13, size=len(vals))
                ax.plot(j + jitter, vals, linestyle="none", marker="o",
                        markersize=3.2, color=vs.SERIES[0], alpha=0.55,
                        markeredgewidth=0)
            ax.set_xticks(range(1, len(levels) + 1))
            ax.set_xticklabels([str(lv) for lv in levels])
            ax.set_xlabel(kname)
            if c == 0:
                ax.set_ylabel(f"{ylabel}\n({note})")
            if r == 0:
                vs.titled(ax, kname)
            # Seed-to-seed variance spans orders of magnitude across the grid;
            # the other three criteria do not, so only this row is log-scaled.
            if metric == "val_mse_std":
                ax.set_yscale("log")

    fig.suptitle("Figure 4  Main effect of each hyper-parameter on the four "
                 "selection criteria (48 configurations, node 716339)",
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    vs.save(fig, FIGURES / "fig04_main_effects.png")


# ---------------------------------------------------------------- figure 5
def fig_heatmaps(agg: pd.DataFrame, sel) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6))
    piv = {bs: agg[agg.batch_size == bs].pivot(index="lr", columns="hidden_size",
                                               values="val_rmse_mean")
           for bs in BATCH_SIZES}
    vmin = min(p.to_numpy().min() for p in piv.values())
    vmax = max(p.to_numpy().max() for p in piv.values())

    for ax, bs in zip(axes, BATCH_SIZES):
        p = piv[bs].reindex(index=list(LEARNING_RATES), columns=list(HIDDEN_SIZES))
        im = ax.imshow(p.to_numpy(), cmap=vs.SEQ_CMAP, vmin=vmin, vmax=vmax,
                       aspect="auto")
        ax.set_xticks(range(len(HIDDEN_SIZES)),
                      [str(h) for h in HIDDEN_SIZES])
        ax.set_yticks(range(len(LEARNING_RATES)),
                      [str(lr) for lr in LEARNING_RATES])
        ax.set_xlabel("Hidden nodes")
        if bs == BATCH_SIZES[0]:
            ax.set_ylabel("Learning rate")
        ax.grid(False)
        norm = (p.to_numpy() - vmin) / (vmax - vmin + 1e-12)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.to_numpy()[i, j]:.3f}", ha="center",
                        va="center", fontsize=7.5,
                        color="#ffffff" if norm[i, j] > 0.55 else vs.INK)
        # ring the selected configuration
        if int(sel.chosen["batch_size"]) == bs:
            i = list(LEARNING_RATES).index(sel.chosen["lr"])
            j = list(HIDDEN_SIZES).index(int(sel.chosen["hidden_size"]))
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=vs.HIGHLIGHT, linewidth=2.4))
        vs.titled(ax, f"Batch size {bs}")

    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Validation RMSE (mph), mean of 3 seeds", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)
    fig.suptitle("Figure 5  Validation RMSE across the full grid; red ring = "
                 "selected configuration", y=1.06,
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    vs.save(fig, FIGURES / "fig05_heatmaps.png")


# ---------------------------------------------------------------- figure 6
def fig_stability(agg: pd.DataFrame, sel, persistence: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))

    # (a) accuracy vs stability, coloured by learning rate
    ax = axes[0]
    for i, lr in enumerate(LEARNING_RATES):
        sub = agg[agg.lr == lr]
        st = vs.series_style(i)
        ax.plot(sub["val_mse_mean"], sub["val_mse_std"], linestyle="none",
                marker=st["marker"], markersize=5.5, color=st["color"],
                markeredgecolor=vs.SURFACE, markeredgewidth=0.6,
                label=f"lr={lr}")
    ax.axvline(sel.se_threshold, color=vs.HIGHLIGHT, linewidth=1.3, dashes=(4, 2))
    ax.annotate("one-SE cut-off", xy=(sel.se_threshold, 0.06),
                xycoords=("data", "axes fraction"),
                xytext=(6, 0), textcoords="offset points", fontsize=7.5,
                color=vs.HIGHLIGHT, va="center", ha="left")
    ax.plot(sel.chosen["val_mse_mean"], sel.chosen["val_mse_std"], marker="o",
            markersize=13, markerfacecolor="none", markeredgecolor=vs.HIGHLIGHT,
            markeredgewidth=2.0, linestyle="none")
    ax.set_yscale("log")
    ax.set_xlabel("Mean validation MSE (standardised)")
    ax.set_ylabel("Across-seed SD of validation MSE")
    ax.legend(loc="upper right", ncol=2)
    vs.titled(ax, "A  Accuracy vs stability",
              "each point is one configuration; red ring = selected")

    # (b) accuracy vs training time
    ax = axes[1]
    for i, bs in enumerate(BATCH_SIZES):
        sub = agg[agg.batch_size == bs]
        st = vs.series_style(i)
        ax.plot(sub["time_mean"], sub["val_rmse_mean"], linestyle="none",
                marker=st["marker"], markersize=5.5, color=st["color"],
                markeredgecolor=vs.SURFACE, markeredgewidth=0.6,
                label=f"batch={bs}")
    ax.axhline(persistence["val_rmse_mph"], color=vs.REFERENCE, linewidth=1.4,
               dashes=(6, 2))
    ax.annotate(f"persistence baseline = {persistence['val_rmse_mph']:.2f} mph",
                xy=(0.5, persistence["val_rmse_mph"]),
                xycoords=("axes fraction", "data"), ha="center", va="bottom",
                xytext=(0, 3), textcoords="offset points",
                fontsize=7.5, color=vs.REFERENCE)
    ax.plot(sel.chosen["time_mean"], sel.chosen["val_rmse_mean"], marker="o",
            markersize=13, markerfacecolor="none", markeredgecolor=vs.HIGHLIGHT,
            markeredgewidth=2.0, linestyle="none")
    ax.set_xlabel(f"Training time for {EPOCHS} epochs (s)")
    ax.set_ylabel("Validation RMSE (mph)")
    ax.set_ylim(top=persistence["val_rmse_mph"] * 1.035)
    ax.legend(loc="lower right")
    vs.titled(ax, "B  Accuracy vs training cost",
              "batch size buys speed at almost no accuracy cost")

    fig.suptitle("Figure 6  Selection trade-offs across the 48 configurations",
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vs.save(fig, FIGURES / "fig06_selection.png")


# ---------------------------------------------------------------- figure 7
def fig_overfit(agg: pd.DataFrame, curves: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))

    ax = axes[0]
    for i, h in enumerate(HIDDEN_SIZES):
        sub = agg[agg.hidden_size == h].sort_values("lr")
        st = vs.series_style(i)
        ax.plot(sub["lr"], sub["generalisation_gap"], linestyle="none",
                marker=st["marker"], markersize=5.5, color=st["color"],
                markeredgecolor=vs.SURFACE, markeredgewidth=0.6,
                label=f"hidden={h}")
    ax.axhline(0, color=vs.AXIS, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xticks(list(LEARNING_RATES), [str(v) for v in LEARNING_RATES])
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Val MSE - Train MSE (standardised)")
    ax.legend(loc="upper left", ncol=2)
    vs.titled(ax, "A  Generalisation gap",
              "positive = validation worse than training")

    ax = axes[1]
    hi = agg.sort_values("val_mse_mean").iloc[0]
    lo = agg.sort_values("val_mse_mean").iloc[-1]
    epochs = np.arange(1, EPOCHS + 1)
    for i, (row, tag) in enumerate([(hi, "best config"), (lo, "worst config")]):
        st = vs.series_style(i)
        val = mean_curve(curves, NODE, row["lr"], int(row["batch_size"]),
                         int(row["hidden_size"]), "val", SEEDS)
        tr = mean_curve(curves, NODE, row["lr"], int(row["batch_size"]),
                        int(row["hidden_size"]), "train", SEEDS)
        lbl = (f"{tag}: lr={row['lr']}, bs={int(row['batch_size'])}, "
               f"h={int(row['hidden_size'])}")
        ax.plot(epochs, val, color=st["color"], dashes=st["dashes"],
                linewidth=2.0, label=lbl)
        ax.plot(epochs, tr, color=st["color"], dashes=st["dashes"],
                linewidth=0.9, alpha=0.4)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (standardised)")
    ax.legend(loc="upper right")
    vs.titled(ax, "B  Best vs worst configuration",
              "bold = validation, faint = training")

    fig.suptitle("Figure 7  Overfitting and convergence behaviour",
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vs.save(fig, FIGURES / "fig07_overfit.png")


# ---------------------------------------------------------------------- main
def main() -> None:
    vs.apply_style()
    FIGURES.mkdir(exist_ok=True)

    runs = pd.read_csv(RESULTS / "q1_runs.csv")
    runs["node"] = runs["node"].astype(str)
    curves = load_curves(RESULTS / "q1_curves.npz")

    agg = aggregate(runs)
    agg.to_csv(RESULTS / "q1_configs.csv", index=False)
    agg.sort_values("val_mse_mean").head(10).to_csv(RESULTS / "q1_top10.csv",
                                                    index=False)

    sel = select_best(agg)
    persistence = persistence_metrics(prepare_node(NODE))

    for key, tbl in marginal_effects(agg).items():
        tbl.to_csv(RESULTS / f"q1_marginals_{key}.csv", index=False)

    (RESULTS / "q1_selection.json").write_text(json.dumps({
        "node": NODE,
        "epochs": EPOCHS,
        "chosen": {k: (float(sel.chosen[k]) if k == "lr" else
                       int(sel.chosen[k]) if k in ("batch_size", "hidden_size")
                       else float(sel.chosen[k]))
                   for k in ["lr", "batch_size", "hidden_size", "val_mse_mean",
                             "val_mse_std", "val_rmse_mean", "val_rmse_std",
                             "val_mae_mean", "time_mean", "converge_epoch_mean"]},
        "rank1": {k: float(sel.rank1[k]) for k in ["lr", "batch_size",
                                                   "hidden_size", "val_mse_mean",
                                                   "val_mse_std", "val_rmse_mean",
                                                   "time_mean"]},
        "se_threshold": sel.se_threshold,
        "n_candidates": int(len(sel.candidates)),
        "n_stable": int(len(sel.stable)),
        "persistence": persistence,
    }, indent=2))
    sel.candidates.to_csv(RESULTS / "q1_candidates.csv", index=False)

    fig_loss_curves(curves)
    fig_main_effects(agg)
    fig_heatmaps(agg, sel)
    fig_stability(agg, sel, persistence)
    fig_overfit(agg, curves)

    print("\nTop 10 configurations (node 716339):")
    cols = ["lr", "batch_size", "hidden_size", "val_mse_mean", "val_mse_std",
            "val_rmse_mean", "time_mean", "converge_epoch_mean"]
    print(agg.sort_values("val_mse_mean").head(10)[cols].to_string(index=False))
    print(f"\none-SE threshold = {sel.se_threshold:.6f} -> "
          f"{len(sel.candidates)} candidates -> {len(sel.stable)} stable")
    print("SELECTED:", sel.describe())
    print("persistence baseline:", persistence)


if __name__ == "__main__":
    main()
