from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class NextSymbolHead(nn.Module):
    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.scores = nn.Linear(width, classes)

    def forward(self, states: Tensor) -> Tensor:
        return self.scores(states)


def cross_entropy(scores: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(scores.flatten(0, -2), targets.flatten())
