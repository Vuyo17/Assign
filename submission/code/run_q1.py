"""
Question 1 -- full hyper-parameter grid for sensor node 716339.

    learning rate  in {0.0005, 0.001, 0.005, 0.01}   (4)
    batch size     in {32, 64, 128}                  (3)
    hidden nodes   in {16, 32, 64, 128}              (4)
                                                    ----
                                    48 configurations
                                     x 3 seeds = 144 runs

Every run uses the same fixed epoch budget (see ``run_pilot.py`` and
``EPOCHS`` below), so that validation performance, training time and
convergence behaviour are directly comparable across configurations.
"""

from __future__ import annotations

import json
from pathlib import Path

from runner import RESULTS_DIR, run_grid

NODE = "716339"
LEARNING_RATES = (0.0005, 0.001, 0.005, 0.01)
BATCH_SIZES = (32, 64, 128)
HIDDEN_SIZES = (16, 32, 64, 128)
SEEDS = (0, 1, 2)

# Fixed epoch budget, justified by the pilot study (run_pilot.py -> Figure 2).
EPOCHS = int(json.loads((RESULTS_DIR / "epoch_budget.json").read_text())["epochs"]) \
    if (RESULTS_DIR / "epoch_budget.json").exists() else 60


def main() -> None:
    tasks = [
        (NODE, lr, bs, h, seed, EPOCHS)
        for lr in LEARNING_RATES
        for bs in BATCH_SIZES
        for h in HIDDEN_SIZES
        for seed in SEEDS
    ]
    print(f"Q1: {len(tasks)} runs ({len(tasks)//len(SEEDS)} configs x {len(SEEDS)} seeds) "
          f"x {EPOCHS} epochs on node {NODE}")
    run_grid(tasks, name="q1")


if __name__ == "__main__":
    main()
