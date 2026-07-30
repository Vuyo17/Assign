"""Single-hidden-layer MLP, exactly as prescribed by the assignment brief."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """``input_size -> hidden_size (ReLU) -> 1``.

    One hidden layer, ReLU activation, linear output (the target is a
    real-valued, standardised speed, so no output non-linearity).
    """

    def __init__(self, input_size: int = 12, hidden_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def count_parameters(input_size: int, hidden_size: int) -> int:
    """Trainable parameters of the prescribed architecture."""
    return (input_size + 1) * hidden_size + (hidden_size + 1)
