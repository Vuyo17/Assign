"""Run the whole study end to end, in dependency order."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

STEPS = [
    ("fig_data.py", "Figure 1: dataset overview"),
    ("run_pilot.py", "pilot runs (15 x 100 epochs)"),
    ("analyse_pilot.py", "Figure 2 + epoch budget"),
    ("run_q1.py", "Question 1 grid (144 runs)"),
    ("analyse_q1.py", "Figures 3-7 + selection"),
    ("final_model.py", "Figure 8: selected model vs persistence"),
    ("select_q2_configs.py", "choose the six Question 2 configurations"),
    ("run_q2.py", "Question 2 runs (36 runs)"),
    ("analyse_q2.py", "Figures 9-10 + node comparison"),
    ("make_report.py", "build the PDF report"),
]


def main() -> None:
    for script, what in STEPS:
        print(f"\n{'=' * 72}\n>> {script}  --  {what}\n{'=' * 72}", flush=True)
        r = subprocess.run([sys.executable, "-u", str(HERE / script)], cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"{script} failed with exit code {r.returncode}")
    print("\nAll steps completed.")


if __name__ == "__main__":
    main()
