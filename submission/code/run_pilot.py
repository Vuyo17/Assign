"""
Step 1 -- determine and justify the fixed training-epoch budget.

The brief requires every grid configuration to be trained for the *same*
fixed number of epochs, and asks that the number be justified.  We therefore
train five configurations chosen to bracket the search space (the slowest and
fastest learners, the smallest and largest capacity) for a long run of 100
epochs on node 716339, and inspect where the validation loss stops improving.

The chosen budget must be long enough that even the slowest-learning corner of
the grid (lowest learning rate x largest batch size, i.e. fewest and smallest
gradient updates) has plateaued.
"""

from __future__ import annotations

from runner import run_grid

NODE = "716339"
PILOT_EPOCHS = 100

# (lr, batch_size, hidden_size) -- the corners of the grid plus its centre.
PILOT_CONFIGS = [
    (0.0005, 128, 16),    # slowest learner, lowest capacity
    (0.0005, 32, 128),    # slow learning rate, most updates, highest capacity
    (0.001, 64, 64),      # centre of the grid
    (0.01, 128, 16),      # fastest learning rate, fewest updates
    (0.01, 32, 128),      # fastest learner, most updates, highest capacity
]
SEEDS = (0, 1, 2)


def main() -> None:
    tasks = [
        (NODE, lr, bs, h, seed, PILOT_EPOCHS)
        for (lr, bs, h) in PILOT_CONFIGS
        for seed in SEEDS
    ]
    print(f"pilot: {len(tasks)} runs x {PILOT_EPOCHS} epochs on node {NODE}")
    run_grid(tasks, name="pilot")


if __name__ == "__main__":
    main()
