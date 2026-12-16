from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import permutations, product

import numpy as np
from pydantic import BaseModel, ConfigDict

from belief_geometry.channels import HIDDEN, ChannelSpec
from belief_geometry.world import FACTOR_COUNT, FloatArray, IntArray

WORDS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("square", "box"), ("circle", "disc"), ("triangle", "wedge")),
    (("red", "crimson"), ("green", "emerald"), ("blue", "azure")),
    (("level", "flat"), ("upright", "vertical"), ("slanted", "diagonal")),
)
STANDARD_ORDER = (2, 1, 0)

VOCABULARY: tuple[str, ...] = (
    "<start>",
    ".",
    *(word for factor in WORDS for pair in factor for word in pair),
)
START = VOCABULARY.index("<start>")
STOP = VOCABULARY.index(".")
TOKEN_IDS = {word: index for index, word in enumerate(VOCABULARY)}
WORD_MEANINGS = {
    word: (factor, value)
    for factor, values in enumerate(WORDS)
    for value, pair in enumerate(values)
    for word in pair
}


class WordingNoise(BaseModel):
    model_config = ConfigDict(frozen=True)

    synonym: float = 0.3
    reorder: float = 0.2


@dataclass(frozen=True)
class Sentence:
    tokens: tuple[int, ...]
    class_index: int
    probability: float


class Grammar:
    def __init__(self, channel: ChannelSpec, noise: WordingNoise | None = None) -> None:
        self.channel = channel
        self.noise = noise or WordingNoise()
        standard = tuple(f for f in STANDARD_ORDER if f in channel.shown)
        others = [order for order in permutations(standard) if order != standard]
        self._orders = [standard, *others]
        reorder = self.noise.reorder if others else 0.0
        self._order_probabilities = np.array(
            [1.0 - reorder, *(reorder / len(others) for _ in others)]
        )
        self._synonyms = list(product((0, 1), repeat=len(channel.shown)))

    @property
    def sentence_length(self) -> int:
        return len(self.channel.shown) + 1

    @cached_property
    def sentences(self) -> list[Sentence]:
        shown = self.channel.shown
        result = []
        for class_index, values in enumerate(self.channel.class_values()):
            for order, order_probability in zip(
                self._orders, self._order_probabilities, strict=True
            ):
                for choice in self._synonyms:
                    words = {
                        factor: WORDS[factor][values[column]][choice[column]]
                        for column, factor in enumerate(shown)
                    }
                    swaps = sum(choice)
                    probability = (
                        order_probability
                        * self.noise.synonym**swaps
                        * (1.0 - self.noise.synonym) ** (len(shown) - swaps)
                    )
                    tokens = (*(TOKEN_IDS[words[factor]] for factor in order), STOP)
                    result.append(Sentence(tokens, class_index, float(probability)))
        return result

    @cached_property
    def token_table(self) -> IntArray:
        return np.array([sentence.tokens for sentence in self.sentences], dtype=np.int64)

    @cached_property
    def sentence_probabilities(self) -> FloatArray:
        return np.array([sentence.probability for sentence in self.sentences])

    @cached_property
    def sentence_classes(self) -> IntArray:
        return np.array([sentence.class_index for sentence in self.sentences], dtype=np.int64)

    @property
    def sentences_per_class(self) -> int:
        return len(self._orders) * len(self._synonyms)

    def sample(self, rng: np.random.Generator, classes: IntArray) -> IntArray:
        orders = rng.choice(len(self._orders), size=classes.shape, p=self._order_probabilities)
        swaps = rng.random((*classes.shape, len(self.channel.shown))) < self.noise.synonym
        synonym_index = np.zeros(classes.shape, dtype=np.int64)
        for column in range(len(self.channel.shown)):
            synonym_index = synonym_index * 2 + swaps[..., column]
        return (classes * len(self._orders) + orders) * len(self._synonyms) + synonym_index

    def tokens(self, sentence_ids: IntArray) -> IntArray:
        return np.asarray(self.token_table[sentence_ids])


def decode(tokens: IntArray) -> str:
    return " ".join(VOCABULARY[token] for token in tokens)


def parse(sentence: str) -> tuple[int, ...]:
    symbols = [HIDDEN] * FACTOR_COUNT
    words = sentence.split()
    if not words or words[-1] != ".":
        raise ValueError("a sentence must end with a full stop")
    for word in words[:-1]:
        if word not in WORD_MEANINGS:
            raise ValueError(f"unknown word {word!r}")
        factor, value = WORD_MEANINGS[word]
        if symbols[factor] != HIDDEN:
            raise ValueError("a factor is described twice")
        symbols[factor] = value
    return tuple(symbols)
