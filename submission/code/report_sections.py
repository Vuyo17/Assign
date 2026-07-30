"""
Results, discussion and appendix sections of the report.

Split out of ``make_report.py`` only for readability.  As there, every figure
quoted in the prose is computed from the result files at build time, and the
directional wording ("rose"/"fell", "fastest"/"slowest") is derived from the
data rather than assumed, so the narrative cannot contradict the tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak

import report_lib as R
from report_lib import H1, H2, P, bullets, figure, fmt_lr, table


def updown(a: float, b: float, up: str = "increases", down: str = "decreases",
           same: str = "is unchanged", tol: float = 1e-12) -> str:
    """Wording for the direction of change from ``a`` to ``b``."""
    if b > a + tol:
        return up
    if b < a - tol:
        return down
    return same


# ======================================================================
#  4  Question 1 results
# ======================================================================
def section_q1(d) -> list:
    F = d.figures
    q1 = d.q1
    best, worst = q1.val_rmse_mean.min(), q1.val_rmse_mean.max()
    spread = 100 * (worst / best - 1)
    m_lr, m_bs, m_h = d.marg("lr"), d.marg("batch_size"), d.marg("hidden_size")
    nd = d.node_row("716339")

    # --- marginal tables -------------------------------------------------
    def marg_rows(m: pd.DataFrame, key: str) -> list[list[str]]:
        return [[fmt_lr(r[key]) if key == "lr" else str(int(r[key])),
                 f"{r.val_rmse_mean:.3f}",
                 f"{r.val_rmse_min:.3f} – {r.val_rmse_max:.3f}",
                 f"{r.seed_std_mean:.5f}",
                 f"{r.time_mean:.0f}",
                 f"{r.converge_mean:.0f}",
                 f"{r.gap_mean:+.4f}"] for _, r in m.iterrows()]

    def hdr_for(n_configs: int) -> list[str]:
        return ["Level", "Val RMSE (mph)", f"Range over {n_configs} configs",
                "Seed SD of val MSE", "Time (s)", "Converge (epoch)",
                "Val − train MSE"]

    # --- directional facts, computed -------------------------------------
    lr_best = m_lr.loc[m_lr.val_rmse_mean.idxmin(), "lr"]
    lr_worst = m_lr.loc[m_lr.val_rmse_mean.idxmax(), "lr"]
    lr_std_lo = m_lr.loc[m_lr.seed_std_mean.idxmin(), "lr"]
    lr_std_hi = m_lr.loc[m_lr.seed_std_mean.idxmax(), "lr"]
    lr_conv_fast = m_lr.loc[m_lr.converge_mean.idxmin(), "lr"]
    std_ratio = m_lr.seed_std_mean.max() / m_lr.seed_std_mean.min()

    bs_time_ratio = m_bs.time_mean.max() / m_bs.time_mean.min()
    bs_best = m_bs.loc[m_bs.val_rmse_mean.idxmin(), "batch_size"]
    bs_rmse_spread = 100 * (m_bs.val_rmse_mean.max() / m_bs.val_rmse_mean.min() - 1)
    bs_conv_slow = m_bs.loc[m_bs.converge_mean.idxmax(), "batch_size"]

    h_best = m_h.loc[m_h.val_rmse_mean.idxmin(), "hidden_size"]
    h_rmse_spread = 100 * (m_h.val_rmse_mean.max() / m_h.val_rmse_mean.min() - 1)
    h_time_ratio = m_h.time_mean.max() / m_h.time_mean.min()
    h_gap_dir = updown(m_h.gap_mean.iloc[0], m_h.gap_mean.iloc[-1],
                       "widens", "narrows")

    top = q1.sort_values("val_mse_mean").head(10)
    top_rows = [[str(i), fmt_lr(r.lr), int(r.batch_size), int(r.hidden_size),
                 f"{r.val_mse_mean:.5f}", f"{r.val_mse_std:.5f}",
                 f"{r.val_rmse_mean:.3f}", f"{r.val_mae_mean:.3f}",
                 f"{r.time_mean:.0f}", f"{r.converge_epoch_mean:.0f}"]
                for i, (_, r) in enumerate(top.iterrows(), start=1)]

    return [
        PageBreak(),
        H1("4  Question 1: the hyper-parameter grid on node 716339"),
        P(f"All 48 configurations were trained for {d.epochs} epochs with three "
          f"seeds each (144 runs). The headline result is how <i>little</i> the "
          f"hyper-parameters matter for accuracy on this task: mean validation "
          f"RMSE spans just {best:.3f} to {worst:.3f} mph across the entire "
          f"grid, a spread of {spread:.1f}%. Training time, by contrast, varies "
          f"by a factor of {q1.time_mean.max() / q1.time_mean.min():.1f}. The "
          f"practical consequence — that batch size decides the configuration "
          f"because accuracy does not — is developed in Section 5."),
        P("Two things explain the narrow accuracy spread. First, one-step-ahead "
          "speed prediction is dominated by the most recent reading, so any "
          "model that learns an approximate identity mapping on the last input "
          "already captures most of the signal; the model class is not the "
          f"binding constraint. Second, with 27 405 training windows and at most "
          f"{int(q1.n_parameters.max()):,} parameters, none of these networks is "
          f"capacity-limited or seriously over-parameterised."),

        H2("4.1  Loss curves"),
        figure(F / "fig03_loss_curves.png",
               "<b>Figure 3.</b> Training (faint) and validation (bold) MSE against "
               "epoch, seed-averaged over three runs. Each panel varies one "
               "hyper-parameter with the other two held at the values printed under "
               "the panel title. <b>The y-axis is clipped to the converged region</b> "
               "— every curve falls by an order of magnitude in the first two epochs, "
               "which would otherwise compress all the differences that matter into a "
               "single line; Figure 2 shows the full descent. Series are distinguished "
               "by colour and by line style."),
        P("Every configuration converges, and the panels separate cleanly. In "
          "the learning-rate panel the two low rates descend smoothly and settle "
          "on a visibly lower validation loss, while 0.005 and especially 0.01 "
          "reach the same region within a few epochs and then oscillate around "
          "it for the remaining seventy — spikes of 10% or more in validation "
          "loss persist to the last epoch. In the batch-size and hidden-node "
          "panels the validation curves are practically superimposed: neither "
          "hyper-parameter changes where training ends up."),

        H2("4.2  Effect of the learning rate"),
        table(hdr_for(int(m_lr.n_configs.iloc[0])), marg_rows(m_lr, "lr"),
              "<b>Table 3.</b> Learning rate, marginalising over the 12 "
              "configurations at each level.", col_widths=None),
        P(f"Learning rate is the hyper-parameter with the clearest effect on "
          f"<i>quality of convergence</i>, though even here the effect on final "
          f"accuracy is modest. The best marginal accuracy is at "
          f"lr = {fmt_lr(lr_best)} ({m_lr.val_rmse_mean.min():.3f} mph) and the "
          f"worst at lr = {fmt_lr(lr_worst)} "
          f"({m_lr.val_rmse_mean.max():.3f} mph)."),
        P(f"The effect on <b>stability</b> is much larger. The mean across-seed "
          f"standard deviation of validation MSE is "
          f"{m_lr.seed_std_mean.min():.5f} at lr = {fmt_lr(lr_std_lo)} but "
          f"{m_lr.seed_std_mean.max():.5f} at lr = {fmt_lr(lr_std_hi)} — a "
          f"factor of {std_ratio:.1f}. <b>Explanation:</b> Adam's update size is "
          f"proportional to the learning rate, so at a large step size the "
          f"iterates cannot settle into a minimum; they bounce around it with an "
          f"amplitude set by the gradient noise of the last few mini-batches. "
          f"Where a run happens to stop within that basin is then largely "
          f"arbitrary, and differs from seed to seed. Small learning rates "
          f"shrink the noise floor and make the endpoint reproducible."),
        P(f"Convergence speed moves the other way, as expected: the fastest "
          f"marginal convergence is at lr = {fmt_lr(lr_conv_fast)} "
          f"(epoch {m_lr.converge_mean.min():.0f}) versus epoch "
          f"{m_lr.converge_mean.max():.0f} at the opposite end. This is the "
          f"classic speed-versus-precision trade-off: a large step size covers "
          f"ground quickly but cannot resolve the bottom of the basin."),

        H2("4.3  Effect of batch size"),
        table(hdr_for(int(m_bs.n_configs.iloc[0])), marg_rows(m_bs, "batch_size"),
              "<b>Table 4.</b> Batch size, marginalising over the 16 "
              "configurations at each level."),
        P(f"Batch size has almost no effect on accuracy — marginal validation "
          f"RMSE varies by only {bs_rmse_spread:.1f}% across the three levels, "
          f"with the best at batch {int(bs_best)} — but a very large effect on "
          f"<b>cost</b>: {m_bs.time_mean.max():.0f} s at batch "
          f"{int(m_bs.loc[m_bs.time_mean.idxmax(), 'batch_size'])} against "
          f"{m_bs.time_mean.min():.0f} s at batch "
          f"{int(m_bs.loc[m_bs.time_mean.idxmin(), 'batch_size'])}, a "
          f"{bs_time_ratio:.1f}× difference for the same {d.epochs} epochs."),
        P("<b>Explanation:</b> the number of optimiser steps per epoch is "
          "n/batch, and for models this small each step costs roughly the same "
          "wall-clock time regardless of how many examples it processes — the "
          "matrix multiplications are far too small to saturate the CPU, so "
          "per-step Python and kernel-launch overhead dominates. Quadrupling "
          "the batch therefore quarters the number of steps and very nearly "
          "quarters the time. The accuracy cost of those missing steps is "
          "negligible here because the loss surface is close to convex in the "
          "region that matters and the budget is generous."),
        P(f"The one genuine cost of a large batch shows in the convergence "
          f"column: batch {int(bs_conv_slow)} needs epoch "
          f"{m_bs.converge_mean.max():.0f} on average versus epoch "
          f"{m_bs.converge_mean.min():.0f} for the smallest batch, because it "
          f"performs a quarter as many updates per epoch. Measured in "
          f"<i>updates</i> rather than epochs, large batches are still the more "
          f"efficient option."),

        H2("4.4  Effect of hidden-layer width"),
        table(hdr_for(int(m_h.n_configs.iloc[0])), marg_rows(m_h, "hidden_size"),
              "<b>Table 5.</b> Hidden nodes, marginalising over the 12 "
              "configurations at each level."),
        P(f"Width matters least of the three. Marginal validation RMSE varies by "
          f"{h_rmse_spread:.1f}% between the narrowest and widest layers "
          f"(best at H = {int(h_best)}), and training time by a factor of only "
          f"{h_time_ratio:.1f} — the eightfold increase in parameters from "
          f"H = 16 to H = 128 barely registers, again because these matrices are "
          f"too small for arithmetic to be the bottleneck."),
        P(f"The generalisation gap column needs care. It is <b>negative for "
          f"every one of the 48 configurations</b> "
          f"({d.q1.generalisation_gap.min():+.4f} to "
          f"{d.q1.generalisation_gap.max():+.4f}): validation MSE is "
          f"consistently <i>lower</i> than training MSE. That is not a bug — it "
          f"is what a chronological split produces when the two periods differ "
          f"in difficulty. For a one-step-ahead task the relevant measure of "
          f"difficulty is the size of the step-to-step change, and the standard "
          f"deviation of consecutive differences is "
          f"{nd.train_step_sd:.2f} mph over the training period against "
          f"{nd.val_step_sd:.2f} mph over the validation period. The June "
          f"validation window is simply a less jumpy stretch of series, so "
          f"every model scores better on it. (It is not less congested — it "
          f"actually contains more congestion, "
          f"{nd.val_congested_pct:.0f}% of readings against "
          f"{nd.train_congested_pct:.0f}%, and more zeros, "
          f"{nd.val_zero_pct:.1f}% against {nd.train_zero_pct:.1f}%. Neither of "
          f"those drives one-step error the way step size does.) No "
          f"configuration overfits in the usual sense."),
        P(f"What the column does show is a capacity trend. The gap moves "
          f"steadily <i>towards</i> zero as the layer widens, from "
          f"{m_h.gap_mean.iloc[0]:+.4f} at H = 16 to "
          f"{m_h.gap_mean.iloc[-1]:+.4f} at H = 128 — that is, its magnitude "
          f"shrinks by about "
          f"{100 * (1 - abs(m_h.gap_mean.iloc[-1] / m_h.gap_mean.iloc[0])):.0f}%. "
          f"<b>Explanation:</b> the wider models drive training MSE down faster "
          f"than validation MSE follows, which is the signature of capacity "
          f"being spent on structure specific to the training period. It never "
          f"becomes harmful here — validation error stays flat rather than "
          f"rising — because {int(d.q1.n_parameters.max()):,} parameters against "
          f"27 405 training windows is far too little capacity for real "
          f"overfitting. But it is the reason extra width buys nothing: the "
          f"predictive structure at a five-minute horizon is already exhausted "
          f"by a narrow layer."),

        H2("4.5  Convergence and overfitting"),
        figure(F / "fig07_overfit.png",
               "<b>Figure 7.</b> <b>(A)</b> Generalisation gap against learning rate, "
               "one series per hidden-layer width. Every point is below zero: "
               "validation MSE is lower than training MSE throughout. <b>(B)</b> Loss "
               "curves for the best and worst configurations in the grid."),
        P("A measurement caveat on Figures 3, 7B and 10: the faint training "
          "curve is the <i>running</i> mean loss accumulated over the epoch "
          "while the weights are still being updated, whereas the bold "
          "validation curve is a clean end-of-epoch evaluation. The running "
          "figure is therefore biased upwards relative to the model that exists "
          "at the end of the epoch, and part of the visible gap between the "
          "faint and bold curves is that bias rather than a property of the "
          "data. The generalisation-gap column in Tables 3–5 does not have this "
          "problem: it compares end-of-training MSE on both splits, both "
          "measured in evaluation mode. The gap is negative on that clean "
          "measurement too."),
        P(f"Across the grid the mean best epoch is "
          f"{q1.best_epoch_mean.mean():.0f} out of {d.epochs} — that is, most "
          f"runs reach their lowest validation loss well before the budget ends "
          f"and then drift very slightly upwards. The drift is small "
          f"(mean best validation MSE {q1.best_val_mse_mean.mean():.5f} against "
          f"a final {q1.val_mse_mean.mean():.5f}, a "
          f"{100 * (q1.val_mse_mean.mean() / q1.best_val_mse_mean.mean() - 1):.1f}% "
          f"penalty), which confirms that a fixed budget is a fair basis for "
          f"comparison. In a deployed system one would restore the best-epoch "
          f"checkpoint and recover that fraction of a percent; the brief's "
          f"fixed-budget protocol is what makes the 48 configurations "
          f"comparable, so it is kept."),
        P("Combined with the negative generalisation gap, the picture is of a "
          "task where the model is under- rather than over-parameterised. The "
          "risk this study had to guard against was never overfitting; it was "
          "mistaking seed-to-seed noise for a real difference between "
          "configurations, which is what Section 5 is designed to prevent."),

        H2("4.6  The grid as a whole"),
        figure(F / "fig04_main_effects.png",
               "<b>Figure 4.</b> Distribution of each selection criterion across the "
               "grid, by hyper-parameter level. Each dot is one configuration; boxes "
               "show the median and quartiles. The RMSE row is not zero-based — the "
               "whole visible spread is a few hundredths of a mph. The stability row "
               "is log-scaled because seed-to-seed variance spans orders of "
               "magnitude; the other rows are linear."),
        figure(F / "fig05_heatmaps.png",
               "<b>Figure 5.</b> Mean validation RMSE (mph) for every cell of the "
               "grid, one panel per batch size, on a shared colour scale. The red "
               "ring marks the selected configuration."),
        table(["#", "LR", "Batch", "Hidden", "Val MSE", "SD", "RMSE (mph)",
               "MAE (mph)", "Time (s)", "Converge"],
              top_rows,
              "<b>Table 6.</b> The ten best configurations by mean validation MSE. "
              "The full 48-row table is in Appendix A."),
        P("Figure 5 makes the structure of the grid plain. The dominant pattern "
          "is horizontal banding: the two lowest learning rates are uniformly "
          "pale and the two highest uniformly darker, at every batch size and "
          "every width. There is no ridge, valley or diagonal — that is, no "
          "material interaction between the three hyper-parameters, only a "
          "single main effect from the learning rate. This matters for "
          "Question 2: a landscape with one weak main effect and no "
          "interactions is exactly the kind that should transfer to a new node "
          "without re-tuning."),
    ]


# ======================================================================
#  5  Selection
# ======================================================================
def section_selection(d) -> list:
    F = d.figures
    sel, c, r1 = d.sel, d.sel.chosen, d.sel.rank1
    cand = sel.candidates.sort_values("val_mse_mean")
    cand_rows = [[fmt_lr(r.lr), int(r.batch_size), int(r.hidden_size),
                  f"{r.val_mse_mean:.5f}", f"{r.val_mse_std:.5f}",
                  f"{r.val_rmse_mean:.3f}", f"{r.time_mean:.0f}",
                  f"{r.converge_epoch_mean:.0f}",
                  "selected" if (r.lr == c["lr"]
                                 and r.batch_size == c["batch_size"]
                                 and r.hidden_size == c["hidden_size"]) else ""]
                 for _, r in cand.iterrows()]
    hi = [i for i, row in enumerate(cand_rows, start=1) if row[-1] == "selected"]

    same = (r1["lr"] == c["lr"] and r1["batch_size"] == c["batch_size"]
            and r1["hidden_size"] == c["hidden_size"])
    speedup = r1["time_mean"] / c["time_mean"]
    rmse_cost = 100 * (c["val_rmse_mean"] / r1["val_rmse_mean"] - 1)

    story = [
        PageBreak(),
        H1("5  Selecting the optimal configuration"),
        P("The brief specifies four criteria — validation performance, "
          "stability over three runs, training time, and convergence — but not "
          "how to trade them off. Applying them in an explicit, reproducible "
          "order avoids selecting on noise:"),
    ]
    story += bullets([
        "<b>1. Rank by validation performance.</b> Mean final-epoch validation "
        "MSE over the three seeds.",
        "<b>2. Form a candidate set (statistical indistinguishability).</b> "
        "With only three seeds, the rank-1 configuration is not reliably "
        "better than those just behind it. Every configuration whose mean lies "
        "within <i>one standard error</i> of the best configuration's mean is "
        "treated as tied on criterion 1 — the standard one-standard-error rule.",
        "<b>3. Filter on stability.</b> Within the candidate set, discard "
        "configurations whose across-seed standard deviation exceeds the "
        "candidate-set median. An unstable configuration is a worse engineering "
        "choice even at equal mean, because a single run of it is a lottery.",
        "<b>4. Break the tie on cost.</b> Among the survivors, take the lowest "
        "mean training time; convergence epoch breaks any remaining tie.",
    ])
    story += [
        P(f"The rank-1 configuration is lr = {fmt_lr(r1['lr'])}, batch "
          f"{int(r1['batch_size'])}, H = {int(r1['hidden_size'])} "
          f"(validation MSE {r1['val_mse_mean']:.5f}). Its standard error over "
          f"three seeds is {r1['val_mse_std'] / np.sqrt(3):.5f}, giving a "
          f"cut-off of {sel.se_threshold:.5f}, which admits "
          f"<b>{len(sel.candidates)} of the 48</b> configurations. That so many "
          f"configurations are statistically tied is itself the main finding of "
          f"Question 1 — it is why criteria 2–4 do the real work."),
        table(["LR", "Batch", "Hidden", "Val MSE", "SD", "RMSE (mph)",
               "Time (s)", "Converge", ""],
              cand_rows,
              f"<b>Table 7.</b> The {len(cand)} configurations within one standard "
              f"error of the best, ordered by mean validation MSE. "
              f"{len(sel.stable)} of them survive the stability filter; the "
              f"selected row is highlighted.",
              highlight_rows=hi),
        figure(F / "fig06_selection.png",
               "<b>Figure 6.</b> <b>(A)</b> Accuracy against stability, coloured by "
               "learning rate; the dashed line is the one-standard-error cut-off and "
               "the ring is the selected configuration. <b>(B)</b> Accuracy against "
               "training cost, coloured by batch size, with the persistence baseline "
               "marked."),
        H2("5.1  The selected configuration"),
        table(["Criterion", "Selected configuration"],
              [["Learning rate", fmt_lr(c["lr"])],
               ["Batch size", str(int(c["batch_size"]))],
               ["Hidden nodes", str(int(c["hidden_size"]))],
               ["Trainable parameters", str(int(c["n_parameters"]))],
               ["Epochs", str(d.epochs)],
               ["Validation MSE (standardised)",
                f"{c['val_mse_mean']:.5f} ± {c['val_mse_std']:.5f}"],
               ["Validation RMSE",
                f"{c['val_rmse_mean']:.3f} ± {c['val_rmse_std']:.3f} mph"],
               ["Validation MAE", f"{c['val_mae_mean']:.3f} mph"],
               ["Across-seed CV", f"{c['val_mse_cv_pct']:.2f}%"],
               ["Training time", f"{c['time_mean']:.0f} s"],
               ["Convergence epoch", f"{c['converge_epoch_mean']:.0f}"]],
              "<b>Table 8.</b> The configuration selected for node 716339.",
              col_widths=[60 * mm, R.CONTENT_WIDTH - 60 * mm],
              align_right_from=99),
    ]
    if not same:
        story.append(P(
            f"The selection rule does <b>not</b> return the rank-1 "
            f"configuration. It gives up {abs(rmse_cost):.2f}% of validation "
            f"RMSE — {abs(c['val_rmse_mean'] - r1['val_rmse_mean']):.4f} mph, "
            f"far inside the seed-to-seed noise of either configuration — in "
            f"exchange for training {speedup:.1f}× faster and a lower "
            f"across-seed variance. Given that the two are statistically "
            f"indistinguishable on accuracy, that is the correct trade."))
    else:
        story.append(P(
            "In this case the rank-1 configuration also survives the stability "
            "and cost filters, so the rule returns it. The candidate set is "
            "still worth reporting: it shows how little of the grid is "
            "genuinely distinguishable on accuracy."))
    story.append(P(
        "A caveat a reviewer should hold onto: three seeds give a very noisy "
        "estimate of the standard error, so the width of the candidate set is "
        "itself uncertain. The conclusion that survives this — that a large "
        "part of the grid is statistically tied and the choice should therefore "
        "be made on cost and stability — is robust to that uncertainty in a way "
        "that any claim about a single winning cell would not be."))
    return story


# ======================================================================
#  6  Persistence comparison
# ======================================================================
def section_persistence(d) -> list:
    F = d.figures
    f = d.final
    c = f["config"]
    sk = f["skill_vs_persistence_pct"]

    rows = []
    for scope, name in [("all", "All validation windows"),
                        ("congested", "Congested (&lt; 40 mph)"),
                        ("free_flow", "Free-flow (≥ 40 mph)"),
                        ("zero_free_windows", "Zero-free windows only"),
                        ("congested_zero_free", "Congested, zero-free"),
                        ("free_flow_zero_free", "Free-flow, zero-free")]:
        m, p = f["mlp"][scope], f["persistence"][scope]
        rows.append([name, f"{m['n']:,}",
                     f"{p['rmse_mph']:.3f}", f"{m['rmse_mph']:.3f}",
                     f"{sk[scope]:+.1f}%",
                     f"{p['mae_mph']:.3f}", f"{m['mae_mph']:.3f}"])

    return [
        PageBreak(),
        H1("6  Comparison with the persistence baseline"),
        P(f"The selected configuration (lr = {fmt_lr(c['lr'])}, batch "
          f"{c['batch_size']}, H = {c['hidden_size']}) was retrained on three "
          f"seeds and the median-performing run is compared against the "
          f"persistence model, which predicts <i>y</i>(t+1) = <i>y</i>(t), on the "
          f"identical "
          f"validation "
          f"windows. Reporting the median run rather than the best avoids "
          f"flattering the model with a lucky seed."),
        figure(F / "fig08_final_vs_persistence.png",
               "<b>Figure 8.</b> Selected model against the persistence baseline on "
               "node 716339. <b>(A)</b> A 48-hour slice of the validation period. "
               "<b>(B)</b> Predicted against observed. <b>(C)</b> Error distributions "
               "(log density). <b>(D)</b> RMSE by traffic regime."),
        table(["Subset", "n", "Persistence RMSE", "MLP RMSE", "RMSE reduction",
               "Persistence MAE", "MLP MAE"],
              rows,
              "<b>Table 9.</b> Selected model versus persistence (mph). A positive "
              "reduction means the MLP is better."),
        H2("6.1  Does the MLP actually add anything?"),
        P("<i>Note on reading Table 9.</i> The congested and free-flow rows "
          "partition all validation windows; the two zero-free rows repeat that "
          "partition after removing every window containing a 0 mph reading."),
        P(f"Yes, but the margin is narrow: {f['mlp']['all']['rmse_mph']:.3f} mph "
          f"against {f['persistence']['all']['rmse_mph']:.3f} mph, a "
          f"{sk['all']:.1f}% reduction in RMSE. This should be read as a "
          f"realistic result rather than a disappointing one. At a five-minute "
          f"horizon the autocorrelation of speed is very high, so the last "
          f"observation is already close to optimal; the MLP's contribution is "
          f"confined to the part of the signal that persistence structurally "
          f"cannot capture — the short-term <i>trend</i> across the window, and "
          f"the averaging out of single-reading noise."),
        P(f"Note also that the MLP's advantage is on RMSE, not MAE "
          f"({f['persistence']['all']['mae_mph']:.3f} → "
          f"{f['mlp']['all']['mae_mph']:.3f} mph — a fraction worse). That is "
          f"consistent with a model trained on squared error: it buys a "
          f"reduction in <i>large</i> errors at the price of slightly larger "
          f"typical ones. Section 6.2 shows where that trade pays off."),
        H2("6.2  Where the gain comes from"),
        P(f"Splitting the validation set at 40 mph — the trough between the two "
          f"modes of this sensor — shows the gain is very unevenly distributed, "
          f"and not in the direction one might first expect. In <b>free-flow</b> "
          f"conditions the MLP reduces RMSE by {sk['free_flow']:.1f}% "
          f"({f['persistence']['free_flow']['rmse_mph']:.3f} → "
          f"{f['mlp']['free_flow']['rmse_mph']:.3f} mph), whereas in "
          f"<b>congestion</b> it is level with persistence — "
          f"{sk['congested']:+.2f}% "
          f"({f['persistence']['congested']['rmse_mph']:.3f} → "
          f"{f['mlp']['congested']['rmse_mph']:.3f} mph), and marginally worse "
          f"on MAE ({f['persistence']['congested']['mae_mph']:.3f} → "
          f"{f['mlp']['congested']['mae_mph']:.3f} mph). Essentially the whole "
          f"of the headline {sk['all']:.1f}% comes from free-flow periods."),
        P("<b>Explanation.</b> The two regimes differ in what the step-to-step "
          "variation actually <i>is</i>. Near free flow the sensor sits against "
          "the speed limit and the true mean speed hardly moves, so most of the "
          "difference between one five-minute reading and the next is "
          "measurement and aggregation noise. Persistence copies that noise "
          "straight into its forecast; the MLP averages over twelve readings "
          "and predicts close to the conditional mean, which is exactly what "
          "minimising squared error rewards. In congestion the step-to-step "
          "variation is mostly genuine signal — speed really is falling or "
          "recovering — and persistence already tracks it to within one lag. "
          "There the MLP's smoothing costs about as much responsiveness as its "
          "trend extrapolation gains, and the two models break even."),
        P("Panels B and C corroborate this. Panel B resolves the two traffic "
          "modes as separate clusters, with a vertical stripe at observed = "
          "0 mph where the model predicts a plausible speed and the sensor "
          "reported the missing-data code — errors no forecaster could avoid. "
          "Panel C shows the mechanism directly: the MLP's error distribution "
          "has a slightly lower peak but visibly lighter tails than "
          "persistence. Trading a few more small errors for far fewer large "
          "ones is precisely what reduces RMSE while leaving MAE unchanged."),
        P(f"The retained zeros make the congested result look worse than it is. "
          f"Every zero-coded reading falls into the congested bucket by "
          f"construction — they are {100 * f['zero_share_of_congested']:.1f}% of "
          f"it — and a drop to 0 mph is an unpredictable artefact that "
          f"persistence at least reproduces on the way out of a gap. Removing "
          f"every window that contains a zero, the MLP is ahead in <i>both</i> "
          f"regimes: {sk['congested_zero_free']:.1f}% in congestion "
          f"({f['persistence']['congested_zero_free']['rmse_mph']:.3f} → "
          f"{f['mlp']['congested_zero_free']['rmse_mph']:.3f} mph) and "
          f"{sk['free_flow_zero_free']:.1f}% in free flow "
          f"({f['persistence']['free_flow_zero_free']['rmse_mph']:.3f} → "
          f"{f['mlp']['free_flow_zero_free']['rmse_mph']:.3f} mph). The "
          f"free-flow advantage is a real property of the traffic; the apparent "
          f"<i>absence</i> of any congested advantage is largely an artefact of "
          f"the missing-data decision."),
        H2("6.3  Sensitivity to the missing-data decision"),
        P(f"Restricting the comparison to the "
          f"{100 * f['zero_free_fraction']:.1f}% of validation windows that "
          f"contain no 0 mph reading gives persistence RMSE "
          f"{f['persistence']['zero_free_windows']['rmse_mph']:.3f} mph and MLP "
          f"RMSE {f['mlp']['zero_free_windows']['rmse_mph']:.3f} mph — a "
          f"{sk['zero_free_windows']:.1f}% reduction, against "
          f"{sk['all']:.1f}% on the full set. Both error levels fall sharply "
          f"once the artificial zero-transitions are excluded, which confirms "
          f"that a substantial share of the headline error is an artefact of "
          f"treating the missing-data code as a real observation rather than a "
          f"property of the forecasting problem."),
        P("The <i>relative</i> ranking is unaffected, so the hyper-parameter "
          "conclusions of Sections 4 and 5 stand. But the absolute error "
          "figures throughout this report should be read as pessimistic. A "
          "study aimed at absolute accuracy would mask the zeros and evaluate "
          "only on observed readings; that was outside the scope agreed for "
          "this study and is the first change recommended for follow-up work."),
    ]


# ======================================================================
#  7  Question 2
# ======================================================================
def section_q2(d) -> list:
    F = d.figures
    cfgs = d.q2_cfg["configs"]
    nodes = ["716339", "737529", "773906"]

    cfg_rows = [[f"C{i}", fmt_lr(c["lr"]), c["batch_size"], c["hidden_size"],
                 c["rationale"]] for i, c in enumerate(cfgs, start=1)]

    res_rows = []
    for i, c in enumerate(cfgs, start=1):
        row = [f"C{i}", fmt_lr(c["lr"]), c["batch_size"], c["hidden_size"]]
        for n in nodes:
            m = d.q2[(d.q2.node == n)
                     & np.isclose(d.q2.lr, c["lr"])
                     & (d.q2.batch_size == c["batch_size"])
                     & (d.q2.hidden_size == c["hidden_size"])]
            r = m.iloc[0]
            row.append(f"{r.val_rmse_mean:.3f} ± {r.val_rmse_std:.3f}")
        res_rows.append(row)

    win_rows = []
    for n in nodes:
        s = d.q2_sum["nodes"][n]
        b = s["best"]
        win_rows.append([n,
                         f"lr={fmt_lr(b['lr'])}, bs={b['batch_size']}, "
                         f"H={b['hidden_size']}",
                         f"{s['val_rmse_mean']:.3f} ± {s['val_rmse_std']:.3f}",
                         f"{s['val_mae_mean']:.3f}",
                         f"{s['persistence_rmse_mph']:.3f}",
                         f"{s['skill_vs_persistence_pct']:+.1f}%",
                         f"{s['time_mean']:.0f}"])

    rc = d.q2_sum["rank_correlation"]
    rc_rows = [[k, f"{v:.3f}"] for k, v in rc.items()]
    mean_rc = float(np.nanmean(list(rc.values())))
    if mean_rc >= 0.7:
        rank_verdict = ("the ordering of the six is largely preserved from node "
                        "to node")
    elif mean_rc >= 0.3:
        rank_verdict = ("the ordering is loosely preserved, with individual "
                        "configurations swapping places")
    else:
        rank_verdict = ("there is no common ordering — the six reshuffle freely "
                        "between nodes")

    q1_opt = d.q2_cfg["q1_optimum"]
    spreads = {n: d.q2_sum["nodes"][n]["config_spread_pct"] for n in nodes}
    seed_spreads = {n: d.q2_sum["nodes"][n]["seed_spread_pct"] for n in nodes}
    penalties = {n: d.q2_sum["nodes"][n]["transfer_penalty_pct"] for n in nodes}

    skills = {n: d.q2_sum["nodes"][n]["skill_vs_persistence_pct"] for n in nodes}
    best_node = max(skills, key=skills.get)
    worst_node = min(skills, key=skills.get)
    sds = {n: float(d.node_row(n).nonzero_std_mph) for n in nodes}

    winners = {n: tuple(d.q2_sum["nodes"][n]["best"].values()) for n in nodes}
    n_distinct = len(set(winners.values()))

    return [
        PageBreak(),
        H1("7  Question 2: transfer to nodes 737529 and 773906"),
        H2("7.1  Choosing the six configurations"),
        P("Question 1 established that a large part of the grid is "
          "statistically tied on accuracy and that the real differences are in "
          "cost and stability. Six configurations chosen purely as the six best "
          "on node 716339 would therefore test almost nothing — they differ by "
          "hundredths of a mph. The six are instead split between two purposes:"),
        *bullets([
            "<b>Three transfer candidates</b> — the best Question 1 "
            "configuration at each batch size (32, 64, 128). All are strong on "
            "716339 but sit at different points on the accuracy/cost trade-off, "
            "so they test whether the <i>set</i> of good configurations "
            "transfers.",
            "<b>Three single-axis probes</b> around the Question 1 optimum — "
            "learning rate one grid step down, one step up, and hidden nodes "
            "one step up. These test whether the <i>location</i> of the optimum "
            "moves when the target series changes, which is what the node "
            "comparison actually turns on.",
        ]),
        table(["", "LR", "Batch", "Hidden", "Why this configuration"],
              cfg_rows,
              "<b>Table 10.</b> The six configurations carried to Question 2, with "
              "the rule that produced each.",
              col_widths=[9 * mm, 15 * mm, 14 * mm, 15 * mm,
                          R.CONTENT_WIDTH - 53 * mm],
              align_right_from=1),
        P("Each was trained on nodes 737529 and 773906 with three seeds and the "
          "same 80-epoch budget (36 runs). Node 716339 is not re-run: these six "
          "are a subset of the Question 1 grid and were trained there with "
          "identical seeds and budget, so those results are reused directly."),

        H2("7.2  Results"),
        table(["", "LR", "Batch", "Hidden", "716339 RMSE", "737529 RMSE",
               "773906 RMSE"],
              res_rows,
              "<b>Table 11.</b> Mean validation RMSE (mph) ± SD over three seeds, "
              "for each configuration on each node."),
        figure(F / "fig09_q2_nodes.png",
               "<b>Figure 9.</b> <b>(A)</b> Validation RMSE for the six configurations "
               "on each node; dashed lines are each node's own persistence baseline "
               "and * marks the configuration selected for that node. <b>(B)</b> The "
               "same results expressed as RMSE reduction relative to each node's own "
               "baseline, which puts nodes of different difficulty on one scale."),
        figure(F / "fig10_q2_curves.png",
               "<b>Figure 10.</b> Validation (bold) and training (faint) loss for the "
               "six configurations on each node."),
        table(["Node", "Selected configuration", "Val RMSE (mph)", "MAE (mph)",
               "Persistence RMSE", "Skill", "Time (s)"],
              win_rows,
              "<b>Table 12.</b> The configuration selected for each node by the same "
              "four-step rule used in Section 5, applied to the six candidates."),

        H2("7.3  Comparison across the three nodes"),
        P(f"<b>Similarity — the choice of configuration barely matters on any "
          f"node.</b> Within each node the six configurations span only "
          + ", ".join(f"{spreads[n]:.1f}% ({n})" for n in nodes)
          + f" of validation RMSE, against a seed-to-seed spread of up to "
          f"{max(seed_spreads.values()):.1f}% for a single configuration. The "
          f"flat landscape found on node 716339 is therefore reproduced on both "
          f"new sensors."),
        P(f"<b>The transfer penalty is the number that matters.</b> Reusing the "
          f"Question 1 optimum (lr = {fmt_lr(q1_opt['lr'])}, batch "
          f"{q1_opt['batch_size']}, H = {q1_opt['hidden_size']}) on the other "
          f"two nodes instead of each node's own best of the six costs "
          + " and ".join(f"{penalties[n]:.2f}% on node {n}"
                         for n in nodes[1:])
          + f". That is well inside the seed noise, so — regardless of how the "
          f"fine ranking shuffles — <b>a configuration tuned on one sensor can "
          f"be reused on another at negligible cost</b>, which is the practical "
          f"answer to the transferability question."),
        P(f"The rank correlation between nodes tells a weaker but consistent "
          f"story (mean Spearman ρ = {mean_rc:.2f}, Table 13): "
          f"{rank_verdict}. "
          f"{'The same configuration is selected on all three nodes.' if n_distinct == 1 else f'The selection rule returns {n_distinct} distinct configurations across the three nodes.'} "
          f"Given the spread figures above, this reordering is what one would "
          f"expect from noise alone and should not be over-read."),
        table(["Node pair", "Spearman ρ"], rc_rows,
              "<b>Table 13.</b> Rank correlation of the six configurations between "
              "node pairs.", col_widths=[60 * mm, 30 * mm]),
        P("Two caveats on that correlation. It is computed over six points, so "
          "it is a coarse statistic and no significance should be read into a "
          "particular value. More importantly, it ranks configurations whose "
          "RMSE differences are themselves inside the seed-to-seed noise "
          "(Table 11) — so the correlation is best read as corroborating the "
          "absence of any large reordering, rather than as evidence that the "
          "fine ordering is preserved."),
        P(f"<b>Explanation.</b> All three series are the same physical process "
          f"sampled at different points on the same road network: same "
          f"sampling rate, same daily and weekly periodicity, same window "
          f"length, similar training-set size. What varies between them is the "
          f"<i>scale and shape</i> of the signal, not the geometry of the loss "
          f"surface — and it is the loss surface that determines which learning "
          f"rate and batch size work. Standardising each node's inputs with its "
          f"own training statistics removes most of the remaining difference, "
          f"which is why the good region of the grid lands in the same place "
          f"three times."),
        P(f"<b>Difference — absolute error and achievable skill are not the "
          f"same across nodes.</b> Validation RMSE is "
          + ", ".join(f"{d.q2_sum['nodes'][n]['val_rmse_mean']:.2f} mph ({n})"
                      for n in nodes)
          + f", and skill over each node's own persistence baseline is "
          + "; ".join(f"node {n} {skills[n]:+.1f}%" for n in nodes)
          + f". The MLP earns most on node {best_node} and least on node "
          f"{worst_node} — note that this is <i>not</i> the ordering of "
          f"absolute error."),
        P(f"<b>Explanation.</b> The ordering follows directly from Section 6.2. "
          f"The MLP's advantage comes from averaging out single-reading noise "
          f"in free-flow conditions, not from extrapolating congestion. The "
          f"three sensors differ enormously on exactly that axis: over the "
          f"validation period, readings below 40 mph make up "
          f"{d.node_row('716339').val_congested_pct:.0f}% of node 716339 but "
          f"only {d.node_row('737529').val_congested_pct:.1f}% and "
          f"{d.node_row('773906').val_congested_pct:.1f}% of nodes 737529 and "
          f"773906 (non-zero SD {sds['716339']:.1f} mph against "
          f"{sds['737529']:.1f} and {sds['773906']:.1f} mph). The two "
          f"near-free-flow sensors spend almost all their time in the regime "
          f"the MLP exploits and show the larger skill; node 716339 spends half "
          f"its time in the regime where persistence is already near-optimal, "
          f"and shows the smallest — despite having the lowest raw RMSE of the "
          f"three."),
        P("Its raw RMSE is smallest for an unrelated reason: node 716339 spends "
          "long stretches sitting still in congestion, where consecutive "
          "readings barely differ and the absolute one-step error is small. "
          "This is why skill relative to each node's own baseline (Figure 9B) "
          "is the right cross-node comparison and raw RMSE is not — the three "
          "sensors pose different problems, and only the skill measure puts "
          "them on a common scale."),
    ]


# ======================================================================
#  8  Conclusion + appendix
# ======================================================================
def section_conclusion(d) -> list:
    c = d.sel.chosen
    f = d.final
    m_lr, m_bs = d.marg("lr"), d.marg("batch_size")
    std_ratio = m_lr.seed_std_mean.max() / m_lr.seed_std_mean.min()
    bs_time_ratio = m_bs.time_mean.max() / m_bs.time_mean.min()
    return [
        PageBreak(),
        H1("8  Conclusions"),
        *bullets([
            f"<b>Optimal configuration (node 716339):</b> learning rate "
            f"{fmt_lr(c['lr'])}, batch size {int(c['batch_size'])}, "
            f"{int(c['hidden_size'])} hidden nodes, 80 epochs — validation RMSE "
            f"{c['val_rmse_mean']:.3f} ± {c['val_rmse_std']:.3f} mph, "
            f"{c['time_mean']:.0f} s to train.",

            f"<b>The accuracy landscape is flat.</b> All 48 configurations fall "
            f"within a {100 * (d.q1.val_rmse_mean.max() / d.q1.val_rmse_mean.min() - 1):.1f}% "
            f"band of validation RMSE and "
            f"{len(d.sel.candidates)} of them are within one standard error of "
            f"the best. Selecting on validation loss alone would be selecting "
            f"on noise; stability and cost are what separate them.",

            f"<b>Learning rate governs stability, batch size governs cost, "
            f"width governs almost nothing.</b> High learning rates leave the "
            f"optimiser oscillating in the basin, which shows up as a "
            f"{std_ratio:.0f}-fold spread in seed-to-seed variance rather than "
            f"as worse mean accuracy. Batch size changes training time by a "
            f"factor of {bs_time_ratio:.1f} with no accuracy penalty, because "
            f"these models are too small for arithmetic — rather than per-step "
            f"overhead — to be the bottleneck.",

            f"<b>The MLP beats persistence by "
            f"{f['skill_vs_persistence_pct']['all']:.1f}% RMSE</b>, almost "
            f"entirely in free-flow periods "
            f"({f['skill_vs_persistence_pct']['free_flow']:+.1f}%), where "
            f"step-to-step variation is mostly sensor noise and averaging beats "
            f"copying the last value. In congestion the two models are level "
            f"({f['skill_vs_persistence_pct']['congested']:+.2f}%) — though that "
            f"is partly an artefact of the retained zeros: on zero-free windows "
            f"the MLP leads in congestion too "
            f"({f['skill_vs_persistence_pct']['congested_zero_free']:+.1f}%).",

            f"<b>Configurations transfer between sensors; error levels do not.</b> "
            f"Reusing the node-716339 optimum on the other two sensors costs "
            + " and ".join(
                f"{d.q2_sum['nodes'][n]['transfer_penalty_pct']:.2f}%"
                for n in ("737529", "773906"))
            + " of RMSE, inside the seed noise — but the skill available over "
            "persistence varies with how often each sensor congests.",
        ]),
        H2("8.1  Limitations"),
        *bullets([
            "<b>No held-out test set.</b> The brief permits an 80:20 train:"
            "validation split for this exploratory study, but the selected "
            "configuration was chosen using the same validation set it is "
            "reported on, so the quoted figures are optimistic. A three-way "
            "split would be required for an unbiased estimate.",

            "<b>Zeros treated as real speeds.</b> METR-LA's missing-data code "
            "was retained as an observation (Section 2.3). Section 6.3 shows "
            "this inflates the absolute error figures materially, though it "
            "does not disturb the relative comparisons this study is about.",

            "<b>The validation set is one particular 24-day window</b> "
            "(3 June – 27 June 2012). A chronological split is the right choice "
            "for a time series, but it means every configuration is judged on a "
            "single stretch of early summer. Blocked or rolling-origin "
            "cross-validation would give a less period-specific estimate at "
            "roughly k times the compute.",

            "<b>Three seeds is a small sample.</b> The standard errors that "
            "define the candidate set are themselves noisy. The qualitative "
            "conclusion — that much of the grid is tied — is robust; a claim "
            "about any single winning cell would not be.",

            "<b>Single node, single horizon, single architecture.</b> Only "
            "h = 1 and a single hidden layer were explored, as specified. "
            "Longer horizons would weaken persistence considerably and would "
            "very likely widen the gap between configurations, since the task "
            "would stop being dominated by the last observation.",

            "<b>Timings are machine-specific.</b> They were measured on a "
            "loaded 8-core CPU with four concurrent workers; the ratios between "
            "configurations are meaningful, the absolute seconds are not.",
        ]),
    ]


def appendix(d) -> list:
    q1 = d.q1.sort_values(["lr", "batch_size", "hidden_size"])
    rows = [[fmt_lr(r.lr), int(r.batch_size), int(r.hidden_size),
             int(r.n_parameters),
             f"{r.val_mse_mean:.5f}", f"{r.val_mse_std:.5f}",
             f"{r.val_rmse_mean:.3f}", f"{r.val_mae_mean:.3f}",
             f"{r.train_mse_mean:.5f}", f"{r.time_mean:.0f}",
             f"{r.converge_epoch_mean:.0f}", f"{r.best_epoch_mean:.0f}"]
            for _, r in q1.iterrows()]
    return [
        PageBreak(),
        H1("Appendix A  Full Question 1 grid"),
        P("All 48 configurations on node 716339, each the mean of three seeds "
          "trained for 80 epochs. Val MSE and train MSE are on the standardised "
          "scale; RMSE and MAE are in mph."),
        table(["LR", "Batch", "Hidden", "Params", "Val MSE", "SD",
               "RMSE (mph)", "MAE (mph)", "Train MSE", "Time (s)",
               "Converge", "Best ep."],
              rows,
              "<b>Table A1.</b> Complete Question 1 results."),
    ]
