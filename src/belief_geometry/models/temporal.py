from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from belief_geometry.models.layers import Recurrent, Transformer

RECURRENT_WIDTH = 96


class Architecture(BaseModel):
    model_config = ConfigDict(frozen=True)

    width: int = 64
    vision_layers: int = 2
    text_layers: int = 3
    recurrent: bool = False


def build_temporal(
    architecture: Architecture, layers: int, max_length: int
) -> Transformer | Recurrent:
    if architecture.recurrent:
        return Recurrent(architecture.width, RECURRENT_WIDTH)
    return Transformer(architecture.width, layers, max_length)
