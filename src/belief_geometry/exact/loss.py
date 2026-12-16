from __future__ import annotations

from functools import cached_property

import numpy as np

from belief_geometry.render.text import Grammar
from belief_geometry.world import FloatArray, IntArray


def realized_loss(distribution: FloatArray, outcomes: IntArray) -> FloatArray:
    chosen = np.take_along_axis(distribution, outcomes[..., None], axis=-1)[..., 0]
    return np.asarray(-np.log(chosen))


def kl_divergence(reference: FloatArray, other: FloatArray) -> FloatArray:
    ratio = np.where(reference > 0.0, reference, 1.0) / other
    return np.asarray(np.sum(np.where(reference > 0.0, reference * np.log(ratio), 0.0), axis=-1))


class TokenOracle:
    def __init__(self, grammar: Grammar) -> None:
        self.grammar = grammar

    @cached_property
    def prefix_weights(self) -> list[tuple[dict[tuple[int, ...], int], FloatArray]]:
        levels = []
        for length in range(self.grammar.sentence_length + 1):
            index: dict[tuple[int, ...], int] = {}
            rows: list[FloatArray] = []
            for sentence in self.grammar.sentences:
                prefix = sentence.tokens[:length]
                if prefix not in index:
                    index[prefix] = len(rows)
                    rows.append(np.zeros(self.grammar.channel.classes))
                rows[index[prefix]][sentence.class_index] += sentence.probability
            levels.append((index, np.stack(rows)))
        return levels

    @cached_property
    def _sentence_prefix_rows(self) -> IntArray:
        return np.array(
            [
                [
                    index[sentence.tokens[:length]]
                    for length, (index, _) in enumerate(self.prefix_weights)
                ]
                for sentence in self.grammar.sentences
            ],
            dtype=np.int64,
        )

    def token_losses(self, class_distribution: FloatArray, sentence_ids: IntArray) -> FloatArray:
        rows = self._sentence_prefix_rows[sentence_ids]
        log_prefix = np.stack(
            [
                np.log(np.sum(weights[rows[..., length]] * class_distribution, axis=-1))
                for length, (_, weights) in enumerate(self.prefix_weights)
            ],
            axis=-1,
        )
        return np.asarray(log_prefix[..., :-1] - log_prefix[..., 1:])

    def first_token_distribution(
        self, class_distribution: FloatArray, vocabulary: int
    ) -> FloatArray:
        index, weights = self.prefix_weights[1]
        result = np.zeros((*class_distribution.shape[:-1], vocabulary))
        for prefix, row in index.items():
            result[..., prefix[0]] = class_distribution @ weights[row]
        return result
