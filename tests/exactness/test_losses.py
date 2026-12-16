from itertools import product

import numpy as np
import pytest

from belief_geometry.channels import SETTINGS
from belief_geometry.exact.filter import StreamObserver
from belief_geometry.exact.loss import TokenOracle, realized_loss
from belief_geometry.render.text import VOCABULARY, Grammar
from belief_geometry.world import STANDARD_WORLD


@pytest.mark.parametrize("setting", ["S1", "S3", "S5"])
def test_token_optimum_matches_brute_force(setting: str) -> None:
    grammar = Grammar(SETTINGS[setting])
    oracle = TokenOracle(grammar)
    rng = np.random.default_rng(0)
    belief = rng.dirichlet(np.ones(grammar.channel.classes))
    probability = {s.tokens: belief[s.class_index] * s.probability for s in grammar.sentences}
    for index in rng.integers(0, len(grammar.sentences), 25):
        tokens = grammar.sentences[index].tokens
        losses = oracle.token_losses(belief, np.array(index))
        for position, token in enumerate(tokens):
            prefix = tokens[:position]
            matching = {t: p for t, p in probability.items() if t[:position] == prefix}
            chosen = sum(p for t, p in matching.items() if t[position] == token)
            assert abs(losses[position] + np.log(chosen / sum(matching.values()))) < 1e-12


def test_first_token_distribution_sums_to_one() -> None:
    grammar = Grammar(SETTINGS["S1"])
    belief = np.random.default_rng(1).dirichlet(np.ones(27), size=4)
    first = TokenOracle(grammar).first_token_distribution(belief, len(VOCABULARY))
    np.testing.assert_allclose(first.sum(axis=1), 1.0)


def test_optimal_loss_equals_entropy_rate_of_enumerated_sequences() -> None:
    channel = SETTINGS["S5"]
    observer = StreamObserver(STANDARD_WORLD, channel)
    sequences = np.array(list(product(range(3), repeat=5)))
    symbols = np.full((len(sequences), 5, 3), 3)
    symbols[..., 0] = sequences
    beliefs = observer.beliefs(symbols)
    weights = np.exp(beliefs.log_evidence.sum(axis=1))
    assert abs(weights.sum() - 1.0) < 1e-12
    predicted = observer.next_class_distribution(beliefs.joint[:, :-1])
    losses = realized_loss(predicted, channel.class_index(symbols)[:, 1:]).sum(axis=1)
    np.testing.assert_allclose(losses, -beliefs.log_evidence[:, 1:].sum(axis=1), atol=1e-12)


@pytest.mark.slow
def test_optimal_loss_matches_ten_million_sampled_steps() -> None:
    channel = SETTINGS["S3"]
    observer = StreamObserver(STANDARD_WORLD, channel)
    realized, expected, steps = 0.0, 0.0, 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        symbols = channel.observe(rng, STANDARD_WORLD.sample(rng, 40_000, 26))
        beliefs = observer.beliefs(symbols)
        predicted = observer.next_class_distribution(beliefs.joint[:, :-1])
        realized += realized_loss(predicted, channel.class_index(symbols)[:, 1:]).sum()
        expected -= np.sum(predicted * np.log(predicted))
        steps += 40_000 * 25
    assert steps == 10_000_000
    assert abs(realized - expected) / steps < 1e-3
