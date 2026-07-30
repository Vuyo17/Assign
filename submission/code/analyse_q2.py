"""
Step 8 -- analysis of Question 2: the same six configurations across all
three sensor nodes.

Produces Figures 9-10 and:

    results/q2_table.csv        6 configurations x 3 nodes, mean +/- SD
    results/q2_summary.json     per-node winner, persistence baseline, skill
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vizstyle as vs
from analysis import aggregate, load_curves, mean_curve, select_best
from data import persistence_metrics, prepare_node
from run_q1 import EPOCHS, SEEDS
from run_q2 import NEW_NODES, REFERENCE_NODE, load_configs
from stats_utils import spearman

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
NODES = [REFERENCE_NODE] + NEW_NODES


def config_label(lr, bs, h) -> str:
    return f"lr={lr}\nbs={bs}, h={h}"


def main() -> None:
    vs.apply_style()
    FIGURES.mkdir(exist_ok=True)
    configs = load_configs()

    q1_runs = pd.read_csv(RESULTS / "q1_runs.csv")
    q2_runs = pd.read_csv(RESULTS / "q2_runs.csv")
    for df in (q1_runs, q2_runs):
        df["node"] = df["node"].astype(str)

    # Reuse the node-716339 rows for exactly the six Q2 configurations.
    keys = {(lr, bs, h) for (lr, bs, h) in configs}
    mask = q1_runs.apply(
        lambda r: (r["lr"], int(r["batch_size"]), int(r["hidden_size"])) in keys,
        axis=1)
    runs = pd.concat([q1_runs[mask], q2_runs], ignore_index=True)

    agg = aggregate(runs)
    agg.to_csv(RESULTS / "q2_table.csv", index=False)

    persistence = {n: persistence_metrics(prepare_node(n)) for n in NODES}

    summary: dict = {"configs": [{"lr": lr, "batch_size": bs, "hidden_size": h}
                                 for (lr, bs, h) in configs],
                     "persistence": persistence, "nodes": {}}
    winners = {}
    for n in NODES:
        sel = select_best(agg[agg.node == n])
        winners[n] = sel
        c = sel.chosen
        mlp_rmse = float(c["val_rmse_mean"])
        pers_rmse = persistence[n]["val_rmse_mph"]
        summary["nodes"][n] = {
            "best": {"lr": float(c["lr"]), "batch_size": int(c["batch_size"]),
                     "hidden_size": int(c["hidden_size"])},
            "val_rmse_mean": mlp_rmse,
            "val_rmse_std": float(c["val_rmse_std"]),
            "val_mse_mean": float(c["val_mse_mean"]),
            "val_mse_std": float(c["val_mse_std"]),
            "val_mae_mean": float(c["val_mae_mean"]),
            "time_mean": float(c["time_mean"]),
            "rank1": {"lr": float(sel.rank1["lr"]),
                      "batch_size": int(sel.rank1["batch_size"]),
                      "hidden_size": int(sel.rank1["hidden_size"])},
            "n_candidates": int(len(sel.candidates)),
            "persistence_rmse_mph": pers_rmse,
            "skill_vs_persistence_pct": 100.0 * (pers_rmse - mlp_rmse) / pers_rmse,
        }

    # How much does a node lose by reusing another node's optimum instead of
    # its own?  This is the question transferability actually turns on, and it
    # is meaningful even when the rank ordering is noise.
    q1_opt = tuple(d for d in (json.loads((RESULTS / "q2_configs.json").read_text())
                               ["q1_optimum"]).values())
    for n in NODES:
        sub = agg[agg.node == n].set_index(["lr", "batch_size", "hidden_size"])
        own = float(sub["val_rmse_mean"].min())
        transferred = float(sub.loc[(q1_opt[0], q1_opt[1], q1_opt[2]),
                                    "val_rmse_mean"])
        summary["nodes"][n]["own_best_rmse"] = own
        summary["nodes"][n]["q1_optimum_rmse"] = transferred
        summary["nodes"][n]["transfer_penalty_pct"] = 100.0 * (transferred / own - 1)
        summary["nodes"][n]["config_spread_pct"] = 100.0 * (
            float(sub["val_rmse_mean"].max()) / own - 1)
        summary["nodes"][n]["seed_spread_pct"] = 100.0 * float(
            (sub["val_rmse_std"] / sub["val_rmse_mean"]).max())

    # Do the six configurations rank the same way on every node?
    ranks = {n: agg[agg.node == n].set_index(["lr", "batch_size", "hidden_size"])
                  ["val_mse_mean"].rank() for n in NODES}
    idx = [(lr, bs, h) for (lr, bs, h) in configs]
    summary["rank_correlation"] = {
        f"{a} vs {b}": spearman(ranks[a].reindex(idx).to_numpy(),
                                ranks[b].reindex(idx).to_numpy())
        for i, a in enumerate(NODES) for b in NODES[i + 1:]
    }
    (RESULTS / "q2_summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------ figure 9
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3),
                             gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax = axes[0]
    labels = [f"C{i+1}" for i in range(len(configs))]
    x = np.arange(len(configs))
    w = 0.26
    for i, n in enumerate(NODES):
        st = vs.series_style(i)
        sub = agg[agg.node == n].set_index(["lr", "batch_size", "hidden_size"])
        vals = sub.reindex(idx)["val_rmse_mean"].to_numpy()
        errs = sub.reindex(idx)["val_rmse_std"].to_numpy()
        ax.bar(x + (i - 1) * (w + 0.015), vals, width=w, color=st["color"],
               label=f"node {n}", edgecolor=vs.SURFACE, linewidth=1.0)
        ax.errorbar(x + (i - 1) * (w + 0.015), vals, yerr=errs, fmt="none",
                    ecolor=vs.INK_SECONDARY, elinewidth=1.0, capsize=2.5)
        ax.axhline(persistence[n]["val_rmse_mph"], color=st["color"],
                   linewidth=1.2, dashes=(5, 2), alpha=0.85)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Validation RMSE (mph)")
    ax.set_xlabel("Configuration (see Table 10)")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(persistence[n]["val_rmse_mph"] for n in NODES),
                       agg.val_rmse_mean.max()) * 1.42)
    ax.annotate("dashed lines = each node's persistence baseline",
                xy=(0.5, 0.90), xycoords="axes fraction", ha="center", va="top",
                fontsize=7.5, color=vs.INK_SECONDARY)
    for i, n in enumerate(NODES):
        c = winners[n].chosen
        j = idx.index((c["lr"], int(c["batch_size"]), int(c["hidden_size"])))
        sub = agg[agg.node == n].set_index(["lr", "batch_size", "hidden_size"])
        ax.annotate("*", xy=(j + (i - 1) * (w + 0.015),
                             sub.reindex(idx)["val_rmse_mean"].to_numpy()[j]),
                    xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=13, color=vs.HIGHLIGHT, fontweight="bold")
    vs.titled(ax, "A  The same six configurations on all three nodes",
              "error bars = SD over 3 seeds; * = selected per node")

    # (B) skill relative to each node's own persistence baseline
    ax = axes[1]
    for i, n in enumerate(NODES):
        st = vs.series_style(i)
        sub = agg[agg.node == n].set_index(["lr", "batch_size", "hidden_size"])
        vals = sub.reindex(idx)["val_rmse_mean"].to_numpy()
        skill = 100.0 * (persistence[n]["val_rmse_mph"] - vals) / persistence[n]["val_rmse_mph"]
        ax.plot(x, skill, color=st["color"], dashes=st["dashes"],
                marker=st["marker"], markersize=6, markeredgecolor=vs.SURFACE,
                markeredgewidth=0.6, label=f"node {n}")
    ax.axhline(0, color=vs.REFERENCE, linewidth=1.2)
    ax.annotate("no better than persistence", xy=(0.98, 0),
                xycoords=("axes fraction", "data"), ha="right", va="top",
                xytext=(0, -4), textcoords="offset points", fontsize=7.5,
                color=vs.REFERENCE)
    ax.set_xticks(x, [f"C{i+1}" for i in range(len(configs))])
    ax.set_xlabel("Configuration (see Table 10)")
    ax.set_ylabel("RMSE reduction vs persistence (%)")
    ax.margins(y=0.28)
    ax.legend(loc="upper center", ncol=3)
    vs.titled(ax, "B  Skill relative to each node's own baseline",
              "puts nodes of different difficulty on one scale")

    fig.suptitle("Figure 9  Question 2: configuration transfer across three "
                 "sensor nodes", x=0.005, ha="left", fontsize=10,
                 fontweight="bold", color=vs.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vs.save(fig, FIGURES / "fig09_q2_nodes.png")

    # ----------------------------------------------------------- figure 10
    q1_curves = load_curves(RESULTS / "q1_curves.npz")
    q2_curves = load_curves(RESULTS / "q2_curves.npz")
    curves = {**q1_curves, **q2_curves}

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6))
    epochs = np.arange(1, EPOCHS + 1)
    for ax, n in zip(axes, NODES):
        for i, (lr, bs, h) in enumerate(configs):
            st = vs.series_style(i)
            val = mean_curve(curves, n, lr, bs, h, "val", SEEDS)
            tr = mean_curve(curves, n, lr, bs, h, "train", SEEDS)
            ax.plot(epochs, val, color=st["color"], dashes=st["dashes"],
                    linewidth=1.8, label=f"C{i+1}: lr={lr}, bs={bs}, h={h}")
            ax.plot(epochs, tr, color=st["color"], dashes=st["dashes"],
                    linewidth=0.8, alpha=0.35)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        vs.titled(ax, f"Node {n}")
    axes[0].set_ylabel("MSE (standardised)")
    axes[0].legend(loc="upper right", fontsize=6.5)
    fig.suptitle("Figure 10  Validation (bold) and training (faint) loss for the "
                 "six Question 2 configurations",
                 x=0.005, ha="left", fontsize=10, fontweight="bold", color=vs.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    vs.save(fig, FIGURES / "fig10_q2_curves.png")

    # ------------------------------------------------------------- console
    show = ["node", "lr", "batch_size", "hidden_size", "val_rmse_mean",
            "val_rmse_std", "val_mse_mean", "time_mean"]
    print(agg.sort_values(["node", "val_mse_mean"])[show].to_string(index=False))
    print()
    for n in NODES:
        print(winners[n].describe(),
              f"| persistence {persistence[n]['val_rmse_mph']:.3f} mph"
              f" | skill {summary['nodes'][n]['skill_vs_persistence_pct']:.1f}%")
    print("\nSpearman rank correlation of the six configurations:")
    for k, v in summary["rank_correlation"].items():
        print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
