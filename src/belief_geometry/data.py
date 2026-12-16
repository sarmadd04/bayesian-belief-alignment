from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from belief_geometry.channels import ChannelSpec, FusionSpec, Modality
from belief_geometry.render.text import Grammar, WordingNoise
from belief_geometry.render.vision import FrameRenderer, ImageNoise
from belief_geometry.world import IntArray, WorldSpec

NuisanceLevel = Literal["standard", "doubled"]

IMAGE_NOISE: dict[NuisanceLevel, ImageNoise] = {
    "standard": ImageNoise(),
    "doubled": ImageNoise(background=(0.0, 0.7), brightness=(0.4, 1.0), pixel=0.16),
}
WORDING_NOISE: dict[NuisanceLevel, WordingNoise] = {
    "standard": WordingNoise(),
    "doubled": WordingNoise(synonym=0.5, reorder=0.4),
}


class Split(IntEnum):
    TRAIN = 1
    MONITOR = 2
    EVALUATE = 3
    SHIFTED = 4


@dataclass(frozen=True)
class StreamBatch:
    states: IntArray
    symbols: IntArray
    classes: IntArray
    inputs: Tensor
    sentence_ids: IntArray | None = None


@dataclass(frozen=True)
class FusionBatch:
    states: IntArray
    image: IntArray
    sentence: IntArray
    image_classes: IntArray
    sentence_classes: IntArray
    sentence_ids: IntArray
    frames: Tensor
    tokens: Tensor


def _generators(
    split: Split, *path: int, device: torch.device
) -> tuple[np.random.Generator, torch.Generator]:
    sequence = np.random.SeedSequence([int(split), *path])
    numbers, pixels = sequence.spawn(2)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(pixels.generate_state(1, np.uint64)[0] >> 1))
    return np.random.default_rng(numbers), generator


class StreamSource:
    def __init__(
        self,
        world: WorldSpec,
        channel: ChannelSpec,
        modality: Modality,
        nuisance: NuisanceLevel,
        steps: int,
        device: torch.device,
    ) -> None:
        self.world = world
        self.channel = channel
        self.modality = modality
        self.steps = steps
        self.device = device
        self.grammar = Grammar(channel, WORDING_NOISE[nuisance])
        self._renderer = FrameRenderer(IMAGE_NOISE[nuisance], device)

    def batch(self, split: Split, seed: int, index: int, count: int) -> StreamBatch:
        state_rng, _ = _generators(split, seed, index, device=self.device)
        stream = 1 if self.modality == "vision" else 2
        rng, generator = _generators(split, seed, index, stream, device=self.device)
        states = self.world.sample(state_rng, count, self.steps)
        symbols = self.channel.observe(rng, states)
        classes = self.channel.class_index(symbols)
        if self.modality == "vision":
            frames = self._renderer.render(symbols, generator)
            return StreamBatch(states, symbols, classes, frames)
        sentence_ids = self.grammar.sample(rng, classes)
        tokens = torch.from_numpy(self.grammar.tokens(sentence_ids)).to(self.device)
        return StreamBatch(states, symbols, classes, tokens, sentence_ids)

    def batches(
        self, split: Split, seed: int, total: int, chunk: int = 250
    ) -> Iterator[StreamBatch]:
        for index, start in enumerate(range(0, total, chunk)):
            yield self.batch(split, seed, index, min(chunk, total - start))


class FusionSource:
    def __init__(
        self, world: WorldSpec, spec: FusionSpec, steps: int, device: torch.device
    ) -> None:
        self.world = world
        self.spec = spec
        self.steps = steps
        self.device = device
        self.grammar = Grammar(spec.text)
        self._renderer = FrameRenderer(device=device)

    def batch(self, split: Split, seed: int, index: int, count: int) -> FusionBatch:
        rng, generator = _generators(split, seed, index, device=self.device)
        states = self.world.sample(rng, count, self.steps)
        image, sentence = self.spec.observe(rng, states)
        return self._assemble(states, image, sentence, rng, generator)

    def contradicting(self, split: Split, seed: int, index: int, count: int) -> FusionBatch:
        rng, generator = _generators(split, seed, index, device=self.device)
        image_states = self.world.sample(rng, count, self.steps)
        text_states = self.world.sample(rng, count, self.steps)
        image = self.spec.vision.observe(rng, image_states)
        _, sentence = self.spec.observe(rng, text_states)
        for factor in self.spec.scrambled:
            image[..., factor] = (image[..., factor] + sentence[..., factor]) % 3
        return self._assemble(image_states, image, sentence, rng, generator)

    def _assemble(
        self,
        states: IntArray,
        image: IntArray,
        sentence: IntArray,
        rng: np.random.Generator,
        generator: torch.Generator,
    ) -> FusionBatch:
        sentence_classes = self.spec.text.class_index(sentence)
        sentence_ids = self.grammar.sample(rng, sentence_classes)
        return FusionBatch(
            states=states,
            image=image,
            sentence=sentence,
            image_classes=self.spec.vision.class_index(image),
            sentence_classes=sentence_classes,
            sentence_ids=sentence_ids,
            frames=self._renderer.render(image, generator),
            tokens=torch.from_numpy(self.grammar.tokens(sentence_ids)).to(self.device),
        )
