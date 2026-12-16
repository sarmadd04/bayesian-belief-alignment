from __future__ import annotations

from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from belief_geometry.world import FACTOR_COUNT, VALUES, FloatArray, IntArray

HIDDEN = VALUES

Modality = Literal["vision", "text"]


def emission_matrix(reliability: float) -> FloatArray:
    return np.full((VALUES, VALUES), (1.0 - reliability) / VALUES) + reliability * np.eye(VALUES)


class ChannelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    reliabilities: tuple[float, float, float]

    @model_validator(mode="after")
    def check_reliabilities(self) -> Self:
        if not all(0.0 <= value <= 1.0 for value in self.reliabilities):
            raise ValueError("reliabilities must lie in [0, 1]")
        if not self.shown:
            raise ValueError("a channel must show at least one factor")
        return self

    @property
    def shown(self) -> tuple[int, ...]:
        return tuple(f for f in range(FACTOR_COUNT) if self.reliabilities[f] > 0.0)

    @property
    def classes(self) -> int:
        return int(VALUES ** len(self.shown))

    def class_values(self) -> IntArray:
        shape = (VALUES,) * len(self.shown)
        return np.stack(np.unravel_index(np.arange(self.classes), shape), axis=1).astype(np.int64)

    def class_index(self, symbols: IntArray) -> IntArray:
        shown = np.moveaxis(symbols[..., list(self.shown)], -1, 0)
        return np.asarray(np.ravel_multi_index(tuple(shown), (VALUES,) * len(self.shown)))

    def observe(self, rng: np.random.Generator, states: IntArray) -> IntArray:
        truthful = rng.random(states.shape) < np.asarray(self.reliabilities)
        guesses = rng.integers(0, VALUES, size=states.shape)
        symbols = np.where(truthful, states, guesses)
        hidden = [f for f in range(FACTOR_COUNT) if f not in self.shown]
        symbols[..., hidden] = HIDDEN
        return symbols


class FusionSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    vision: ChannelSpec
    text: ChannelSpec
    scrambled: tuple[int, ...] = ()

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        for factor in self.scrambled:
            if factor not in self.vision.shown or factor not in self.text.shown:
                raise ValueError("a scrambled factor needs an image slot and a key slot")
        return self

    def observe(self, rng: np.random.Generator, states: IntArray) -> tuple[IntArray, IntArray]:
        image = self.vision.observe(rng, states)
        sentence = self.text.observe(rng, states)
        for factor in self.scrambled:
            key = rng.integers(0, VALUES, size=states.shape[:-1])
            sentence[..., factor] = key
            image[..., factor] = (image[..., factor] + key) % VALUES
        return image, sentence


STANDARD_SETTINGS: dict[str, ChannelSpec] = {
    name: ChannelSpec(reliabilities=reliabilities)
    for name, reliabilities in {
        "S1": (0.80, 0.80, 0.80),
        "S2": (0.60, 0.60, 0.95),
        "S3": (0.85, 0.85, 0.0),
        "S4": (0.0, 0.85, 0.85),
        "S5": (0.90, 0.0, 0.0),
        "S6": (0.0, 0.0, 0.90),
        "S7": (0.95, 0.50, 0.0),
        "S8": (0.0, 0.50, 0.95),
    }.items()
}

FAINT_SETTINGS: dict[str, ChannelSpec] = {
    name: ChannelSpec(reliabilities=reliabilities)
    for name, reliabilities in {
        "F1": (0.50, 0.50, 0.50),
        "F2": (0.50, 0.50, 0.0),
        "F3": (0.0, 0.50, 0.50),
        "F4": (0.50, 0.0, 0.0),
    }.items()
}

SETTINGS = STANDARD_SETTINGS | FAINT_SETTINGS

FUSION_WORLDS: dict[str, FusionSpec] = {
    "redundant": FusionSpec(
        vision=ChannelSpec(reliabilities=(0.9, 0.0, 0.0)),
        text=ChannelSpec(reliabilities=(0.9, 0.0, 0.0)),
    ),
    "unique": FusionSpec(
        vision=ChannelSpec(reliabilities=(0.9, 0.0, 0.0)),
        text=ChannelSpec(reliabilities=(0.0, 0.0, 0.9)),
    ),
    "synergistic": FusionSpec(
        vision=ChannelSpec(reliabilities=(0.9, 0.0, 0.0)),
        text=ChannelSpec(reliabilities=(1.0, 0.0, 0.0)),
        scrambled=(0,),
    ),
    "mixed": FusionSpec(
        vision=ChannelSpec(reliabilities=(0.9, 0.9, 0.0)),
        text=ChannelSpec(reliabilities=(0.9, 1.0, 0.9)),
        scrambled=(1,),
    ),
}

FACTOR_ROLES: dict[str, dict[int, str]] = {
    "redundant": {0: "redundant"},
    "unique": {0: "unique to image", 2: "unique to text"},
    "synergistic": {0: "synergistic"},
    "mixed": {0: "redundant", 1: "synergistic", 2: "unique to text"},
}
