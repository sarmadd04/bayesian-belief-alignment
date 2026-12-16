from __future__ import annotations

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from belief_geometry.world import IntArray

FRAME_SIZE = 20
FIRST_CENTER = 6
CENTER_COUNT = 8
STRIPE_PERIOD = 4
STRIPE_CONTRAST = 0.25
PALETTE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.75, 0.75, 0.75))


class ImageNoise(BaseModel):
    model_config = ConfigDict(frozen=True)

    background: tuple[float, float] = (0.0, 0.35)
    brightness: tuple[float, float] = (0.7, 1.0)
    pixel: float = 0.08


def _shape_masks() -> Tensor:
    axis = torch.arange(FRAME_SIZE)
    centers = torch.arange(FIRST_CENTER, FIRST_CENTER + CENTER_COUNT)
    rows = axis.view(1, 1, -1, 1) - centers.view(-1, 1, 1, 1)
    columns = axis.view(1, 1, 1, -1) - centers.view(1, -1, 1, 1)
    square = (rows.abs() <= 4) & (columns.abs() <= 4)
    disc = rows**2 + columns**2 <= 17
    triangle = (rows.abs() <= 4) & (columns.abs() * 2 <= rows + 4)
    plus = ((rows.abs() <= 1) & (columns.abs() <= 4)) | ((columns.abs() <= 1) & (rows.abs() <= 4))
    return torch.stack([square, disc, triangle, plus]).reshape(-1, FRAME_SIZE, FRAME_SIZE)


def _stripe_patterns() -> Tensor:
    axis = torch.arange(FRAME_SIZE)
    rows, columns = axis.view(-1, 1).expand(20, 20), axis.view(1, -1).expand(20, 20)
    phases = torch.arange(STRIPE_PERIOD).view(-1, 1, 1)
    half = STRIPE_PERIOD // 2
    waves = [((c + phases) // half) % 2 for c in (rows, columns, rows + columns)]
    plain = torch.zeros_like(waves[0])
    return torch.stack([*waves, plain]).reshape(-1, FRAME_SIZE, FRAME_SIZE).float()


class FrameRenderer:
    def __init__(self, noise: ImageNoise | None = None, device: torch.device | None = None) -> None:
        self.noise = noise or ImageNoise()
        self.device = device or torch.device("cpu")
        self._masks = _shape_masks().to(self.device)
        self._stripes = (_stripe_patterns() * STRIPE_CONTRAST).to(self.device)
        self._palette = torch.tensor(PALETTE, device=self.device)

    def render(self, symbols: IntArray, generator: torch.Generator) -> Tensor:
        flat = torch.from_numpy(symbols.reshape(-1, symbols.shape[-1])).to(self.device)
        count = len(flat)
        shape, color, pattern = flat.unbind(dim=1)

        def uniform(bounds: tuple[float, float]) -> Tensor:
            draws = torch.rand(count, 1, 1, 1, generator=generator, device=self.device)
            return bounds[0] + (bounds[1] - bounds[0]) * draws

        def index(limit: int) -> Tensor:
            return torch.randint(limit, (count,), generator=generator, device=self.device)

        positions = index(CENTER_COUNT**2)
        masks = self._masks[shape * CENTER_COUNT**2 + positions].unsqueeze(1)
        stripes = self._stripes[pattern * STRIPE_PERIOD + index(STRIPE_PERIOD)].unsqueeze(1)
        backdrop = stripes + uniform(self.noise.background)
        paint = self._palette[color].view(count, 3, 1, 1) * uniform(self.noise.brightness)
        frames = torch.randn(
            count, 3, FRAME_SIZE, FRAME_SIZE, generator=generator, device=self.device
        )
        frames.mul_(self.noise.pixel).add_(torch.where(masks, paint, backdrop))
        return frames.view(*symbols.shape[:-1], 3, FRAME_SIZE, FRAME_SIZE)
