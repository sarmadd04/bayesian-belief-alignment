from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F

from belief_geometry.models.layers import LayerEdit, Trace
from belief_geometry.models.temporal import Architecture, build_temporal
from belief_geometry.render.text import START, VOCABULARY


def with_start(sentences: Tensor) -> Tensor:
    return F.pad(sentences.flatten(1), (1, 0), value=START)


def stop_positions(steps: int, sentence_length: int) -> slice:
    return slice(sentence_length, steps * sentence_length + 1, sentence_length)


class TextStream(nn.Module):
    def __init__(self, architecture: Architecture, steps: int, sentence_length: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCABULARY), architecture.width)
        self.temporal = build_temporal(
            architecture, architecture.text_layers, steps * sentence_length + 1
        )
        self.sentence_length = sentence_length

    @property
    def width(self) -> int:
        return self.temporal.width

    def forward(self, tokens: Tensor, edit: LayerEdit | None = None) -> Trace:
        return self.temporal(self.embed(tokens), edit)

    def at_stops(self, hidden: Tensor) -> Tensor:
        steps = (hidden.shape[1] - 1) // self.sentence_length
        return hidden[:, stop_positions(steps, self.sentence_length)]


class SentenceEncoder(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCABULARY), width)
        self.mix = nn.Linear(width, width)
        self.project = nn.Linear(width, width)

    def forward(self, sentences: Tensor) -> Tensor:
        pooled = self.embed(sentences[..., :-1]).sum(dim=-2)
        return self.project(F.gelu(self.mix(pooled)))
