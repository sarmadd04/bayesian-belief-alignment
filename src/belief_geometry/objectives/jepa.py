from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DIRECTIONS = 256
KNOTS = 17
MAX_FREQUENCY = 3.0


def sigreg(embeddings: Tensor, generator: torch.Generator | None = None) -> Tensor:
    directions = torch.randn(
        embeddings.shape[-1],
        DIRECTIONS,
        generator=generator,
        device=embeddings.device,
        dtype=embeddings.dtype,
    )
    projected = embeddings @ F.normalize(directions, dim=0)
    frequencies = torch.linspace(
        0.0, MAX_FREQUENCY, KNOTS, device=embeddings.device, dtype=embeddings.dtype
    )
    gaussian = torch.exp(-(frequencies**2) / 2)
    angles = projected.unsqueeze(-1) * frequencies
    real_gap = angles.cos().mean(dim=0) - gaussian
    imaginary = angles.sin().mean(dim=0)
    integrand = (real_gap**2 + imaginary**2) * gaussian
    one_sided = torch.trapezoid(integrand, frequencies, dim=-1)
    return 2.0 * len(embeddings) * one_sided.mean()


class JepaHead(nn.Module):
    def __init__(
        self, width: int, embedding_width: int, dimensions: int = 32, regularization: float = 0.05
    ) -> None:
        super().__init__()
        self.predict = nn.Linear(width, dimensions)
        self.embed = nn.Linear(embedding_width, dimensions)
        self.regularization = regularization

    def forward(
        self, states: Tensor, embeddings: Tensor, generator: torch.Generator | None = None
    ) -> Tensor:
        embedded = self.embed(embeddings)
        error = F.mse_loss(self.predict(states[:, :-1]), embedded[:, 1:])
        penalty = sigreg(embedded.flatten(0, 1), generator)
        return (1.0 - self.regularization) * error + self.regularization * penalty
