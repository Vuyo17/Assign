"""
Figure 1 -- dataset overview for the three sensor nodes used in the study.

Panel A: the full speed series for the primary node (716339) with the
chronological 80:20 train/validation cut marked.
Panel B: one representative week for all three nodes, showing the daily
commute cycle the model has to learn.
Panel C: the speed distribution of each node, which is what makes the three
nodes behave differently (Question 2).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vizstyle as vs
from data import DEFAULT_CSV, TRAIN_FRACTION

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
RESULTS = HERE / "results"
NODES = ["716339", "737529", "773906"]


def main() -> None:
    vs.apply_style()
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    df = pd.read_csv(DEFAULT_CSV, index_col=0, parse_dates=True)[NODES]
    t_split = int(np.floor(TRAIN_FRACTION * len(df)))
    split_time = df.index[t_split]

    fig = plt.figure(figsize=(9.6, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.32)

    # --- A: full series, primary node -------------------------------------
    axA = fig.add_subplot(gs[0, :])
    axA.plot(df.index, df["716339"], color=vs.SERIES[0], linewidth=0.35, alpha=0.85)
    axA.axvline(split_time, color=vs.HIGHLIGHT, linewidth=1.4, dashes=(4, 2))
    axA.annotate("80:20 train | validation cut",
                 xy=(split_time, 74), xytext=(-8, 0), textcoords="offset points",
                 ha="right", va="top", color=vs.HIGHLIGHT, fontsize=8,
                 bbox=dict(facecolor=vs.SURFACE, edgecolor="none", pad=1.5))
    axA.set_ylabel("Speed (mph)")
    axA.set_ylim(-2, 75)
    vs.titled(axA, "A  Node 716339: full record, 2012-03-01 to 2012-06-27",
              "34 272 readings at 5-minute resolution; readings of 0 mph are "
              "METR-LA's missing-data code and are retained as observations")

    # --- B: one representative week, all three nodes ----------------------
    axB = fig.add_subplot(gs[1, :2])
    wk = df.loc["2012-03-05":"2012-03-12"]
    for i, n in enumerate(NODES):
        st = vs.series_style(i)
        axB.plot(wk.index, wk[n], color=st["color"], dashes=st["dashes"],
                 linewidth=1.2, label=f"node {n}")
    axB.set_ylabel("Speed (mph)")
    axB.set_ylim(-2, 88)
    axB.set_yticks([0, 20, 40, 60])
    axB.legend(loc="upper left", ncol=3)
    axB.tick_params(axis="x", rotation=0)
    for lbl in axB.get_xticklabels():
        lbl.set_fontsize(7)
    vs.titled(axB, "B  One week (Mon 5 - Mon 12 March)",
              "716339 drops sharply in peak hours; the other two stay near free-flow")

    # --- C: speed distributions -------------------------------------------
    axC = fig.add_subplot(gs[1, 2])
    bins = np.linspace(0, 71, 40)
    for i, n in enumerate(NODES):
        st = vs.series_style(i)
        axC.hist(df[n], bins=bins, histtype="step", linewidth=1.6,
                 color=st["color"], label=f"{n}", density=True)
    axC.set_xlabel("Speed (mph)")
    axC.set_ylabel("Density")
    axC.legend(loc="upper left")
    vs.titled(axC, "C  Speed distribution")

    vs.save(fig, FIGURES / "fig01_data_overview.png")

    # --- companion table (the "relief" for sub-3:1 hues) ------------------
    rows = []
    for n in NODES:
        s = df[n]
        nz = s[s > 0]
        v = s.to_numpy()
        tr, va = v[:t_split], v[t_split:]
        rows.append({
            "node": n,
            "mean_mph": s.mean(), "std_mph": s.std(),
            "min_mph": s.min(), "max_mph": s.max(),
            "zero_readings": int((s == 0).sum()),
            "zero_pct": 100 * (s == 0).mean(),
            "nonzero_mean_mph": nz.mean(), "nonzero_std_mph": nz.std(),
            "p05_mph": nz.quantile(0.05), "p95_mph": nz.quantile(0.95),
            # One-step-ahead difficulty is governed by the size of the
            # step-to-step change, not by the level or spread of the series.
            "train_step_sd": float(np.diff(tr).std()),
            "val_step_sd": float(np.diff(va).std()),
            "train_zero_pct": 100 * float((tr == 0).mean()),
            "val_zero_pct": 100 * float((va == 0).mean()),
            "train_congested_pct": 100 * float(((tr < 40) & (tr > 0)).mean()),
            "val_congested_pct": 100 * float(((va < 40) & (va > 0)).mean()),
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(RESULTS / "node_descriptives.csv", index=False)
    print(tbl.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
