"""
Question 2 -- transferability of the Question 1 findings to two further nodes.

The six configurations chosen by ``select_q2_configs.py`` are trained on nodes
737529 and 773906 (6 configs x 2 nodes x 3 seeds = 36 runs).  Node 716339 is
not re-run: those six configurations are a subset of the Question 1 grid and
were trained there with identical seeds and epoch budget, so ``analyse_q2.py``
reuses those rows directly.
"""

from __future__ import annotations

import json
from pathlib import Path

from run_q1 import EPOCHS, SEEDS
from runner import RESULTS_DIR, run_grid

NEW_NODES = ["737529", "773906"]
REFERENCE_NODE = "716339"


def load_configs() -> list[tuple[float, int, int]]:
    payload = json.loads((RESULTS_DIR / "q2_configs.json").read_text())
    return [(c["lr"], int(c["batch_size"]), int(c["hidden_size"]))
            for c in payload["configs"]]


def main() -> None:
    configs = load_configs()
    tasks = [
        (node, lr, bs, h, seed, EPOCHS)
        for node in NEW_NODES
        for (lr, bs, h) in configs
        for seed in SEEDS
    ]
    print(f"Q2: {len(tasks)} runs ({len(configs)} configs x {len(NEW_NODES)} nodes "
          f"x {len(SEEDS)} seeds) x {EPOCHS} epochs")
    run_grid(tasks, name="q2")


if __name__ == "__main__":
    main()
