from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from belief_geometry.models.layers import LayerEdit, Trace
from belief_geometry.models.temporal import Architecture, build_temporal
from belief_geometry.render.vision import FRAME_SIZE

PATCH_SIZE = 4
PATCH_COUNT = (FRAME_SIZE // PATCH_SIZE) ** 2
HIDDEN_WIDTH = 64


class FrameEncoder(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.embed = nn.Linear(3 * PATCH_SIZE**2, HIDDEN_WIDTH)
        self.positions = nn.Parameter(torch.randn(PATCH_COUNT, HIDDEN_WIDTH) * 0.02)
        self.mix = nn.Linear(HIDDEN_WIDTH, HIDDEN_WIDTH)
        self.project = nn.Linear(2 * HIDDEN_WIDTH, width)

    def forward(self, frames: Tensor) -> Tensor:
        flat = frames.flatten(0, -4)
        grid = FRAME_SIZE // PATCH_SIZE
        patches = flat.view(-1, 3, grid, PATCH_SIZE, grid, PATCH_SIZE)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(len(flat), PATCH_COUNT, -1)
        hidden = F.gelu(self.mix(F.gelu(self.embed(patches) + self.positions)))
        pooled = torch.cat([hidden.mean(dim=1), hidden.amax(dim=1)], dim=-1)
        return self.project(pooled).view(*frames.shape[:-3], -1)


class VisionStream(nn.Module):
    def __init__(self, architecture: Architecture, steps: int) -> None:
        super().__init__()
        self.encoder = FrameEncoder(architecture.width)
        self.temporal = build_temporal(architecture, architecture.vision_layers, steps)

    @property
    def width(self) -> int:
        return self.temporal.width

    def forward(self, frames: Tensor, edit: LayerEdit | None = None) -> Trace:
        return self.temporal(self.encoder(frames), edit)
