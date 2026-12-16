from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from belief_geometry.models.layers import (
    Block,
    LayerEdit,
    Transformer,
    attention_bias,
    causal_bias,
    heads_for,
)
from belief_geometry.models.text import with_start
from belief_geometry.models.vision import FrameEncoder
from belief_geometry.render.text import VOCABULARY

FusionKind = Literal["early", "late", "cross"]


@dataclass(frozen=True)
class FusionOutput:
    word_scores: Tensor
    image_scores: Tensor


@dataclass(frozen=True)
class Ablation:
    drop_vision: bool = False
    drop_text: bool = False


INTACT = Ablation()


class FusionModel(nn.Module):
    frame_center: Tensor
    frame_spread: Tensor

    def __init__(self, width: int, steps: int, sentence_length: int, classes: int) -> None:
        super().__init__()
        self.steps = steps
        self.sentence_length = sentence_length
        self.frames = FrameEncoder(width)
        self.words = nn.Embedding(len(VOCABULARY), width)
        self.word_head = nn.Linear(width, len(VOCABULARY))
        self.image_head = nn.Linear(width, classes)
        self.register_buffer("frame_center", torch.zeros(width))
        self.register_buffer("frame_spread", torch.ones(width))

    @torch.no_grad()
    def standardize(self, frames: Tensor) -> None:
        features = self.frames(frames).flatten(0, 1)
        self.frame_center = features.mean(dim=0)
        self.frame_spread = features.std(dim=0).clamp_min(1e-6)

    def embed(self, frames: Tensor, sentences: Tensor, ablation: Ablation) -> tuple[Tensor, Tensor]:
        frame_features = (self.frames(frames) - self.frame_center) / self.frame_spread
        word_features = self.words(with_start(sentences))
        if ablation.drop_vision:
            frame_features = torch.zeros_like(frame_features)
        if ablation.drop_text:
            word_features = torch.zeros_like(word_features)
        return frame_features, word_features


class EarlyFusion(FusionModel):
    def __init__(
        self, width: int, layers: int, steps: int, sentence_length: int, classes: int
    ) -> None:
        super().__init__(width, steps, sentence_length, classes)
        self.trunk = Transformer(width, layers, steps * (sentence_length + 1) + 1)

    @property
    def stride(self) -> int:
        return self.sentence_length + 1

    def stop_index(self, step: int) -> int:
        return step * self.stride + self.sentence_length

    def forward(
        self,
        frames: Tensor,
        sentences: Tensor,
        ablation: Ablation = INTACT,
        edit: LayerEdit | None = None,
    ) -> FusionOutput:
        output = self.trunk(self.interleave(frames, sentences, ablation), edit).output
        batch, width = len(output), output.shape[-1]
        predictors = output[:, :-1].view(batch, self.steps, self.stride, width)
        return FusionOutput(
            self.word_head(predictors[:, :, : self.sentence_length]),
            self.image_head(predictors[:, :, self.sentence_length]),
        )

    def interleave(self, frames: Tensor, sentences: Tensor, ablation: Ablation = INTACT) -> Tensor:
        frame_features, word_features = self.embed(frames, sentences, ablation)
        start, words = word_features[:, :1], word_features[:, 1:]
        words = words.unflatten(1, (self.steps, self.sentence_length))
        merged = torch.cat([words, frame_features.unsqueeze(2)], dim=2).flatten(1, 2)
        return torch.cat([start, merged], dim=1)


def _delay(per_step: Tensor) -> Tensor:
    return torch.cat([torch.zeros_like(per_step[:, :1]), per_step[:, :-1]], dim=1)


class LateFusion(FusionModel):
    def __init__(
        self, width: int, layers: int, steps: int, sentence_length: int, classes: int
    ) -> None:
        super().__init__(width, steps, sentence_length, classes)
        self.vision_trunk = Transformer(width, layers, steps)
        self.text_trunk = Transformer(width, layers, steps * sentence_length + 1)
        self.word_scores_from_image = nn.Linear(width, sentence_length * len(VOCABULARY))
        self.image_scores_from_image = nn.Linear(width, classes)

    def forward(
        self, frames: Tensor, sentences: Tensor, ablation: Ablation = INTACT
    ) -> FusionOutput:
        frame_features, word_features = self.embed(frames, sentences, ablation)
        seen = _delay(self.vision_trunk(frame_features).output)
        read = self.text_trunk(word_features).output
        return self._combine(seen, read)

    def _combine(self, seen: Tensor, read: Tensor) -> FusionOutput:
        before_words = read[:, :-1].unflatten(1, (self.steps, self.sentence_length))
        at_stops = read[:, self.sentence_length :: self.sentence_length]
        image_words = self.word_scores_from_image(seen).unflatten(-1, (self.sentence_length, -1))
        return FusionOutput(
            self.word_head(before_words) + image_words,
            self.image_head(at_stops) + self.image_scores_from_image(seen),
        )


class CrossFusion(LateFusion):
    def __init__(
        self, width: int, layers: int, steps: int, sentence_length: int, classes: int
    ) -> None:
        super().__init__(width, layers, steps, sentence_length, classes)
        self.vision_trunk.blocks[-1] = Block(width, heads_for(width), crossed=True)
        self.text_trunk.blocks[-1] = Block(width, heads_for(width), crossed=True)

    def forward(
        self, frames: Tensor, sentences: Tensor, ablation: Ablation = INTACT
    ) -> FusionOutput:
        frame_features, word_features = self.embed(frames, sentences, ablation)
        device = frame_features.device
        token_count = word_features.shape[1]
        image_hidden = frame_features + self.vision_trunk.positions[: self.steps]
        word_hidden = word_features + self.text_trunk.positions[:token_count]
        image_bias = causal_bias(self.steps, device)
        word_bias = causal_bias(token_count, device)
        for block in self.vision_trunk.blocks[:-1]:
            image_hidden = block(image_hidden, image_bias)
        for block in self.text_trunk.blocks[:-1]:
            word_hidden = block(word_hidden, word_bias)

        steps = torch.arange(self.steps, device=device)
        last_stop = (steps + 1) * self.sentence_length
        tokens = torch.arange(token_count, device=device)
        image_reads = tokens[None, :] <= last_stop[:, None]
        frames_seen = (tokens - 1).clamp(min=0) // self.sentence_length
        word_reads = steps[None, :] < frames_seen[:, None]
        padded = torch.cat([torch.zeros_like(image_hidden[:, :1]), image_hidden], dim=1)
        word_reads = torch.cat(
            [torch.ones(token_count, 1, dtype=torch.bool, device=device), word_reads], dim=1
        )
        image_final = self.vision_trunk.blocks[-1](
            image_hidden, image_bias, word_hidden, attention_bias(image_reads)
        )
        word_final = self.text_trunk.blocks[-1](
            word_hidden, word_bias, padded, attention_bias(word_reads)
        )
        return self._combine(
            _delay(self.vision_trunk.norm(image_final)), self.text_trunk.norm(word_final)
        )


FUSION_MODELS: dict[FusionKind, type[EarlyFusion] | type[LateFusion]] = {
    "early": EarlyFusion,
    "late": LateFusion,
    "cross": CrossFusion,
}
