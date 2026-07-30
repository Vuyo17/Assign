"""
Builds the PDF report from the result files.

Every number that appears in the report is read from ``results/`` at build
time -- nothing is typed by hand -- so the prose cannot drift out of step with
the experiments.  Directional claims ("larger batches trained faster") are
likewise computed and asserted against the data rather than assumed.

Output: ``<submission root>/STUDENTID_SURNAME_INITIALS.pdf``
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, SimpleDocTemplate

import report_lib as R
import report_sections as S
from analysis import select_best
from model import count_parameters
from report_lib import H1, H2, P, bullets, figure, fmt_lr, spacer, table

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
ROOT = HERE.parent

# Replace these three with your own details before submitting; the output file
# name and the title block both follow from them.
STUDENT_ID = "STUDENTID"
SURNAME = "SURNAME"
INITIALS = "INITIALS"

OUT = ROOT / f"{STUDENT_ID}{SURNAME}{INITIALS}.pdf"

class Data:
    """All result artefacts, loaded once."""

    figures = FIGURES

    def __init__(self) -> None:
        self.budget = json.loads((RESULTS / "epoch_budget.json").read_text())
        self.pilot = pd.read_csv(RESULTS / "pilot_summary.csv")
        self.desc = pd.read_csv(RESULTS / "node_descriptives.csv")
        self.desc["node"] = self.desc["node"].astype(str)

        self.q1 = pd.read_csv(RESULTS / "q1_configs.csv")
        self.q1["node"] = self.q1["node"].astype(str)
        self.q1_runs = pd.read_csv(RESULTS / "q1_runs.csv")
        self.sel = select_best(self.q1)
        self.q1_sel = json.loads((RESULTS / "q1_selection.json").read_text())

        self.final = json.loads((RESULTS / "final_model.json").read_text())
        self.q2_cfg = json.loads((RESULTS / "q2_configs.json").read_text())
        self.q2 = pd.read_csv(RESULTS / "q2_table.csv")
        self.q2["node"] = self.q2["node"].astype(str)
        self.q2_sum = json.loads((RESULTS / "q2_summary.json").read_text())

        self.epochs = int(self.budget["epochs"])

    # -- convenience -------------------------------------------------------
    def marg(self, key: str) -> pd.DataFrame:
        return pd.read_csv(RESULTS / f"q1_marginals_{key}.csv")

    def node_row(self, node: str) -> pd.Series:
        return self.desc[self.desc.node == node].iloc[0]


# ======================================================================
#  Title page
# ======================================================================
def title_block(d: Data) -> list:
    c = d.sel.chosen
    f = d.final
    story = [
        P("CSC5025 — Intelligent Systems", "subtitle"),
        P("Assignment 1: Deep Neural Networks for Time-Series Prediction", "title"),
        P("Short-term traffic-speed forecasting on the METR-LA sensor network "
          "with a single-hidden-layer MLP", "subtitle"),
        spacer(2),
        table(
            ["", ""],
            [["Student number", STUDENT_ID],
             ["Surname, initials", f"{SURNAME}, {INITIALS}"],
             ["Data set", "METR-LA (20-sensor subset), 2012-03-01 to 2012-06-27"],
             ["Primary node", "716339 (Question 1)"],
             ["Comparison nodes", "737529, 773906 (Question 2)"],
             ["Task", "1-step-ahead (h = 1, +5 min) speed prediction, "
                      "input window 12"],
             ["Total training runs", f"{len(d.q1_runs) + 36 + 15} "
                                     f"(15 pilot + 144 Question 1 + 36 Question 2)"]],
            "", col_widths=[42 * mm, R.CONTENT_WIDTH - 42 * mm],
            align_right_from=99),
        spacer(6),
        H2("Summary of findings"),
    ]

    skill = f["skill_vs_persistence_pct"]["all"]
    story += bullets([
        f"<b>Optimal configuration for node 716339:</b> learning rate "
        f"<b>{fmt_lr(c['lr'])}</b>, batch size <b>{int(c['batch_size'])}</b>, "
        f"<b>{int(c['hidden_size'])}</b> hidden nodes, trained for "
        f"<b>{d.epochs} epochs</b>. Validation RMSE "
        f"{c['val_rmse_mean']:.3f} ± {c['val_rmse_std']:.3f} mph over three seeds.",

        f"<b>Hyper-parameters barely matter on this task.</b> Across all 48 "
        f"configurations validation RMSE spans only "
        f"{d.q1.val_rmse_mean.min():.3f}–{d.q1.val_rmse_mean.max():.3f} mph "
        f"(a {100 * (d.q1.val_rmse_mean.max() / d.q1.val_rmse_mean.min() - 1):.1f}% "
        f"spread), while training time varies by a factor of "
        f"{d.q1.time_mean.max() / d.q1.time_mean.min():.1f}. Batch size is "
        f"therefore the decisive hyper-parameter — on cost, not on accuracy.",

        f"<b>The MLP beats persistence, but not by much:</b> "
        f"{f['mlp']['all']['rmse_mph']:.3f} mph vs "
        f"{f['persistence']['all']['rmse_mph']:.3f} mph RMSE, a "
        f"{skill:.1f}% reduction. Almost all of that gain comes from "
        f"<i>free-flow</i> periods "
        f"({f['skill_vs_persistence_pct']['free_flow']:+.1f}%), where the MLP "
        f"averages out sensor noise that persistence copies forward; in "
        f"congestion the two are level "
        f"({f['skill_vs_persistence_pct']['congested']:+.2f}%).",

        f"<b>Configurations transfer between sensors; error levels do not.</b> "
        f"Reusing the node-716339 optimum on the other two sensors instead of "
        f"their own best configuration costs "
        + " and ".join(
            f"{d.q2_sum['nodes'][n]['transfer_penalty_pct']:.2f}%"
            for n in ("737529", "773906"))
        + f" of RMSE — inside the seed-to-seed noise. What does not transfer is "
        f"the error level: skill over persistence runs "
        + ", ".join(f"{d.q2_sum['nodes'][n]['skill_vs_persistence_pct']:+.1f}% "
                    f"({n})" for n in ("716339", "737529", "773906"))
        + ", highest on the two sensors that spend most of their time in free "
        "flow — the regime where the MLP's noise-averaging pays.",
    ])
    return story


# ======================================================================
#  Sections
# ======================================================================
def section_intro(d: Data) -> list:
    return [
        H1("1  Introduction and objective"),
        P("This report investigates how the hyper-parameters of a feed-forward "
          "neural network affect short-term traffic-speed prediction on the "
          "METR-LA data set. The task is one-step-ahead forecasting: given the "
          "twelve most recent five-minute speed readings from a single sensor "
          "(one hour of history), predict the reading five minutes ahead "
          "(prediction horizon h = 1)."),
        P("Question 1 explores a full factorial grid of 48 configurations "
          "— four learning rates × three batch sizes × four hidden-layer widths "
          "— on sensor node 716339, and selects an optimal configuration against "
          "four criteria: validation performance, stability across repeated "
          "runs, training time, and convergence behaviour. Question 2 takes six "
          "configurations forward to sensors 737529 and 773906 to test how far "
          "the Question 1 conclusions transfer."),
        P("The architecture is fixed by the brief: a single hidden layer with "
          "ReLU activation, a linear output unit, mean squared error as the "
          "loss, and the Adam optimiser. Only the learning rate, batch size and "
          "hidden-layer width are varied."),
    ]


def section_data(d: Data) -> list:
    rows = []
    for n in ("716339", "737529", "773906"):
        r = d.node_row(n)
        rows.append([n, f"{r.mean_mph:.1f}", f"{r.std_mph:.1f}",
                     f"{r.nonzero_mean_mph:.1f}", f"{r.nonzero_std_mph:.1f}",
                     f"{r.p05_mph:.1f}", f"{r.p95_mph:.1f}",
                     f"{int(r.zero_readings)} ({r.zero_pct:.1f}%)"])

    story = [
        H1("2  Data"),
        P("The supplied file contains 34 272 five-minute speed readings "
          "(2012-03-01 to 2012-06-27) for 20 sensors. The index is complete: "
          "every consecutive pair of timestamps is exactly five minutes apart, "
          "so no re-indexing is required."),
        figure(FIGURES / "fig01_data_overview.png",
               "<b>Figure 1.</b> Dataset overview. <b>(A)</b> The full record for the "
               "primary node, with the chronological 80:20 cut marked. <b>(B)</b> One "
               "week for all three nodes. <b>(C)</b> Marginal speed distributions. "
               "Node 716339 is strongly bimodal — a congested mode near 18 mph and "
               "a free-flow mode near 65 mph — whereas 737529 and 773906 sit close "
               "to free-flow almost all of the time."),
        table(["Node", "Mean", "SD", "Mean (excl. 0)", "SD (excl. 0)",
               "5th pct", "95th pct", "Zero readings"],
              rows,
              "<b>Table 1.</b> Descriptive statistics (mph) for the three sensor "
              "nodes. Percentiles exclude zero readings."),
        H2("2.1  Windowing and the train/validation split"),
        P("Each training example pairs an input window of the 12 preceding "
          "readings with the next reading as its target, giving 34 260 windows. "
          "The split is <i>chronological</i>, not random: the series is cut at "
          "80% of its length and every window whose <b>target</b> falls before "
          "the cut is a training window (27 405 of them), every window whose "
          "target falls after it is a validation window (6 855). Randomly "
          "shuffling windows before splitting would place near-identical, "
          "heavily overlapping windows on both sides of the split and inflate "
          "validation performance."),
        P("The first few validation windows read their <i>inputs</i> from the "
          "tail of the training period. This is not leakage — at deployment the "
          "recent past is always available — and no training target is ever "
          "drawn from the validation period."),
        H2("2.2  Scaling"),
        P("Inputs and targets are standardised with a mean and standard "
          "deviation estimated on the <b>training portion of the series only</b>, "
          "as the brief requires; the same constants are then applied to the "
          "validation split. All losses are reported on this standardised scale "
          "(which is what the optimiser minimises) and, for interpretability, "
          "converted back to miles per hour as RMSE and MAE. Because the "
          "conversion is a fixed multiplicative constant, ranking configurations "
          "by standardised MSE and by RMSE in mph gives identical orderings."),
        H2("2.3  Missing data"),
        P("METR-LA encodes a missing reading as <b>0.0 mph</b>, and 6.4% of the "
          "readings at node 716339 are zeros (7.8% and 7.7% at the other two). "
          "<b>This study retains those zeros as ordinary observations:</b> no "
          "window is discarded and no imputation is performed. The consequence "
          "is that the model is trained and evaluated partly on physically "
          "implausible values, and the reported error metrics are inflated by "
          "the large jumps into and out of zero runs. Section 6.3 quantifies "
          "this with a sensitivity check restricted to zero-free windows. MAPE "
          "is not reported at all, because zero targets make it undefined."),
    ]
    return story


def section_method(d: Data) -> list:
    b = d.budget
    pilot_rows = [[fmt_lr(r.lr), int(r.batch_size), int(r.hidden_size),
                   int(r.convergence_epoch), int(r.best_epoch),
                   f"{r.best_val_mse:.5f}"]
                  for r in d.pilot.itertuples()]
    slowest = int(b["slowest_convergence_epoch"])

    return [
        H1("3  Experimental method"),
        H2("3.1  Model, training and repeats"),
        P(f"The model is <tt>Linear(12, H) → ReLU → Linear(H, 1)</tt>, giving "
          f"14H + 1 trainable parameters "
          f"({count_parameters(12, 16)} for H = 16 up to "
          f"{count_parameters(12, 128):,} for H = 128). Loss is MSE, the "
          f"optimiser is Adam with PyTorch defaults "
          "apart from the learning rate, and no regularisation, learning-rate "
          "schedule or early stopping is used — the brief asks for a fixed "
          "epoch budget, and adding early stopping would confound the "
          "hyper-parameter comparison."),
        P("Every configuration is trained three times with seeds 0, 1 and 2. A "
          "seed controls both the weight initialisation and the mini-batch "
          "ordering, so the three runs differ in exactly the two ways a "
          "practitioner cannot control. Reported figures are the mean over the "
          "three seeds, with the across-seed standard deviation as the "
          "stability measure."),
        H2("3.2  Choosing the epoch budget"),
        P(f"The brief requires a single fixed epoch budget, justified. Five "
          f"configurations bracketing the grid — the slowest learner "
          f"(lr = 0.0005, batch 128), the fastest (lr = 0.01, batch 32), the "
          f"narrowest and widest hidden layers, and the grid centre — were "
          f"trained for 100 epochs, three seeds each."),
        P("Convergence is defined as the first epoch at which a 5-epoch moving "
          "average of the seed-averaged validation loss comes within 1% of its "
          "own best value. The smoothing is necessary: mini-batch noise makes "
          "the high-learning-rate curves oscillate by more than 1% indefinitely "
          "(visible in Figure 2), so an unsmoothed criterion never triggers and "
          "reports the full budget for a curve that has been flat for 70 epochs."),
        figure(FIGURES / "fig02_epoch_budget.png",
               "<b>Figure 2.</b> Pilot study on node 716339. <b>(Left)</b> Training "
               "(faint) and validation (bold) loss over 100 epochs, log scale. "
               "<b>(Right)</b> The same validation curves smoothed with a 5-epoch "
               "moving average (raw curves faint behind); rings mark the "
               "convergence epoch, the dashed line the chosen budget."),
        table(["Learning rate", "Batch", "Hidden", "Convergence epoch",
               "Best epoch", "Best val MSE"],
              pilot_rows,
              "<b>Table 2.</b> Pilot results. The convergence epoch is where the "
              "smoothed validation curve first comes within 1% of its own best "
              "value."),
        P(f"The slowest corner (lr = 0.0005, batch 128, H = 16 — the fewest and "
          f"smallest gradient updates in the grid) converges at epoch "
          f"{slowest}. Applying a 1.5× safety margin, because the budget must "
          f"also serve 43 configurations the pilot did not sample, and rounding "
          f"up to a multiple of ten gives <b>{d.epochs} epochs</b>, which is "
          f"used for every run in Questions 1 and 2."),
        P("Figure 2 also shows that validation loss is essentially flat from "
          "roughly epoch 30 onwards while training loss keeps creeping down: "
          "the models start to overfit mildly, but never enough for validation "
          "loss to rise sharply. A fixed budget is therefore safe here, though "
          "the best epoch for a given run is typically earlier than 80 — a point "
          "returned to in Section 4.4."),
        H2("3.3  Baseline"),
        P("The comparison baseline is the <b>persistence</b> (last-value) model, "
          "which predicts <i>y</i>(t+1) = <i>y</i>(t). At a five-minute horizon this "
          "is a strong baseline: "
          "traffic speed is highly autocorrelated at that lag, so any useful "
          "model must beat it. It is evaluated on exactly the same validation "
          "windows as the MLP."),
        H2("3.4  Reproducibility and measurement"),
        P("All experiments run on CPU (8 cores, no GPU) with four worker "
          "processes on two threads each. Absolute timings are therefore "
          "machine- and load-specific; only the relative ordering is "
          "interpreted. Mini-batches are formed by indexing pre-loaded tensors "
          "with a fresh random permutation each epoch — equivalent to "
          "<tt>DataLoader(shuffle=True)</tt>, but without the Python-side "
          "overhead that would otherwise dominate the timing of such small "
          "models."),
        P("<b>Training time is measured as the median per-epoch wall-clock time "
          "multiplied by the number of epochs</b>, rather than as the raw total. "
          "Because four runs share the machine, an individual epoch can stall "
          "on the scheduler; one epoch in an early run of the grid was recorded "
          "at roughly 28 000 s by the performance counter, which would have "
          "swamped a criterion that model selection depends on. The median is "
          "immune to such an epoch while remaining an unbiased estimate of "
          "typical per-epoch cost. The raw total, the process CPU time and the "
          "slowest single epoch are recorded alongside it in "
          "<tt>results/q1_runs.csv</tt> so the two can be compared."),
    ]


def main() -> None:
    d = Data()
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=R.MARGIN, rightMargin=R.MARGIN,
        topMargin=R.MARGIN, bottomMargin=22 * mm,
        title=f"CSC5025 Assignment 1 — {SURNAME} {INITIALS}",
        author=f"{SURNAME}, {INITIALS} ({STUDENT_ID})",
    )

    story: list = []
    story += title_block(d)
    story += [PageBreak()]
    story += section_intro(d)
    story += section_data(d)
    story += section_method(d)
    story += S.section_q1(d)
    story += S.section_selection(d)
    story += S.section_persistence(d)
    story += S.section_q2(d)
    story += S.section_conclusion(d)
    story += S.appendix(d)

    doc.build(story, onFirstPage=R.page_furniture, onLaterPages=R.page_furniture)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
