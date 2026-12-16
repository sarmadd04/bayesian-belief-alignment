from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ContrastiveHead(nn.Module):
    def __init__(self, width: int, embedding_width: int, dimensions: int = 32) -> None:
        super().__init__()
        self.predict = nn.Linear(width, dimensions)
        self.target = nn.Linear(embedding_width, dimensions)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.1)))

    def forward(self, states: Tensor, embeddings: Tensor) -> Tensor:
        predicted = F.normalize(self.predict(states[:, :-1]).flatten(0, 1), dim=-1)
        actual = F.normalize(self.target(embeddings[:, 1:]).flatten(0, 1), dim=-1)
        scores = predicted @ actual.T / self.log_temperature.exp()
        return F.cross_entropy(scores, torch.arange(len(scores), device=scores.device))
