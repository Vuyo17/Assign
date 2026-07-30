# CSC5025 Assignment 1 — DNN traffic-speed prediction on METR-LA

PyTorch code for the experiments reported in the accompanying PDF.

> **Before submitting:** set `STUDENT_ID`, `SURNAME` and `INITIALS` at the top
> of `make_report.py`, re-run `python make_report.py`, then rename the zip to
> match. The report title block and the output PDF file name both follow from
> those three constants; they currently read `STUDENTID`/`SURNAME`/`INITIALS`.

## Task

One-step-ahead (h = 1, +5 min) traffic-speed prediction for a single METR-LA
sensor, using a single-hidden-layer MLP with ReLU activation, MSE loss and the
Adam optimiser. Input window = 12 readings (60 min). Chronological 80:20
train:validation split; standardisation fitted on the training portion only.

## Requirements

```
python >= 3.10
torch  >= 2.0      (CPU build is sufficient)
numpy, pandas, matplotlib
reportlab, pillow  (only for make_report.py)
```

Install with:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas matplotlib reportlab pillow
```

`metr-la.csv` is expected one directory above the submission root
(`../../metr-la.csv` relative to `code/`); edit `data.DEFAULT_CSV` if it lives
elsewhere.

## Reproducing the results

Run in order — each step consumes the previous step's output:

```bash
python fig_data.py            # Figure 1: dataset overview + descriptives
python run_pilot.py           # 15 runs x 100 epochs -> pilot_runs.csv
python analyse_pilot.py       # Figure 2 + results/epoch_budget.json (80 epochs)
python run_q1.py              # 48 configs x 3 seeds = 144 runs   (~70 min, 8-core CPU)
python analyse_q1.py          # Figures 3-7, q1_configs.csv, q1_selection.json
python final_model.py         # Figure 8: selected model vs persistence baseline
python select_q2_configs.py   # the six configurations carried to Question 2
python run_q2.py              # 6 configs x 2 nodes x 3 seeds = 36 runs (~15 min)
python analyse_q2.py          # Figures 9-10, q2_table.csv, q2_summary.json
python make_report.py         # builds the PDF report from the result files
```

`run_all.py` executes the whole sequence.

## Layout

| File | Purpose |
|---|---|
| `data.py` | loading, windowing, chronological split, train-only standardisation, persistence baseline |
| `model.py` | the prescribed `input -> hidden (ReLU) -> 1` MLP |
| `train.py` | one training run; returns loss curves + summary metrics |
| `runner.py` | parallel experiment driver; writes `*_runs.csv` and `*_curves.npz` |
| `analysis.py` | aggregation across seeds and the model-selection rule |
| `stats_utils.py` | Spearman correlation, moving average, convergence-epoch definition |
| `vizstyle.py` | shared matplotlib palette and rcParams |
| `run_pilot.py` / `analyse_pilot.py` | epoch-budget study |
| `run_q1.py` / `analyse_q1.py` | Question 1 grid and analysis |
| `final_model.py` | retrains the selected model, benchmarks against persistence |
| `select_q2_configs.py` / `run_q2.py` / `analyse_q2.py` | Question 2 |
| `report_lib.py` / `make_report.py` | build the PDF report |

Outputs are written to `results/` (CSV / JSON / NPZ) and `figures/` (PNG).

## Notes on method

* **Determinism.** Every run seeds `random`, `numpy` and `torch`. Seeds 0, 1, 2
  are used for the three repeats of each configuration; a seed controls both
  weight initialisation and mini-batch ordering.
* **Missing data.** METR-LA encodes missing readings as `0.0`. This study
  retains them as ordinary observations rather than dropping or imputing them;
  `final_model.py` reports a sensitivity check restricted to zero-free windows
  so the cost of that choice is visible.
* **Mini-batching.** Batches are formed by indexing pre-loaded tensors with a
  fresh `torch.randperm` each epoch rather than via `DataLoader`. This is
  equivalent to `DataLoader(shuffle=True)` but removes Python-side batching
  overhead, so the reported training times reflect optimisation cost rather
  than data-loader cost.
* **Training time** is wall-clock for the full 80-epoch run, measured with four
  worker processes on two threads each (8-core CPU, no GPU). Absolute values
  are machine-specific; only the relative ordering is interpreted.
