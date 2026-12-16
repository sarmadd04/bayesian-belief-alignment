import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from belief_geometry.channels import ChannelSpec
from belief_geometry.exact.filter import StreamObserver
from belief_geometry.exact.information import account_for_gap, captured_fraction
from belief_geometry.exact.loss import kl_divergence, realized_loss
from belief_geometry.render.text import Grammar, decode, parse
from belief_geometry.world import COUPLED_WORLD, STANDARD_WORLD

reliabilities = st.tuples(*[st.sampled_from([0.0, 0.3, 0.6, 0.85, 0.99])] * 3).filter(any)
seeds = st.integers(0, 2**31)


@settings(max_examples=40, deadline=None)
@given(reliabilities, seeds, st.booleans())
def test_posteriors_are_distributions(levels: tuple[float, ...], seed: int, coupled: bool) -> None:
    world = COUPLED_WORLD if coupled else STANDARD_WORLD
    channel = ChannelSpec(reliabilities=levels)
    rng = np.random.default_rng(seed)
    symbols = channel.observe(rng, world.sample(rng, 8, 10))
    beliefs = StreamObserver(world, channel).beliefs(symbols)
    for distribution in (beliefs.marginals, beliefs.joint, beliefs.prior_joint):
        assert distribution.min() >= 0.0
        np.testing.assert_allclose(distribution.sum(axis=-1), 1.0, atol=1e-12)


@settings(max_examples=30, deadline=None)
@given(reliabilities, seeds)
def test_accounting_identity_holds_for_any_model(levels: tuple[float, ...], seed: int) -> None:
    channel = ChannelSpec(reliabilities=levels)
    rng = np.random.default_rng(seed)
    symbols = channel.observe(rng, STANDARD_WORLD.sample(rng, 16, 8))
    observer = StreamObserver(STANDARD_WORLD, channel)
    exact = observer.next_class_distribution(observer.beliefs(symbols).joint[:, -1])
    model = rng.dirichlet(np.full(channel.classes, 0.7), size=16) * 0.999 + 0.001 / channel.classes
    account = account_for_gap(channel, exact, model)
    assert abs(sum(account.factors.values()) + account.interaction - account.total) < 1e-10


@settings(max_examples=20, deadline=None)
@given(reliabilities, seeds, st.floats(0.0, 1.0))
def test_no_predictor_beats_the_optimum(
    levels: tuple[float, ...], seed: int, mixture: float
) -> None:
    channel = ChannelSpec(reliabilities=levels)
    rng = np.random.default_rng(seed)
    symbols = channel.observe(rng, STANDARD_WORLD.sample(rng, 400, 12))
    observer = StreamObserver(STANDARD_WORLD, channel)
    best = observer.next_class_distribution(observer.beliefs(symbols).joint[:, :-1])
    other = mixture * best + (1 - mixture) * rng.dirichlet(np.ones(channel.classes))
    classes = channel.class_index(symbols)[:, 1:]
    difference = (realized_loss(other, classes) - realized_loss(best, classes)).mean(axis=1)
    assert difference.mean() > -5 * difference.std() / np.sqrt(len(difference)) - 1e-12
    assert kl_divergence(best, other).min() > -1e-12


@settings(max_examples=60, deadline=None)
@given(reliabilities, seeds)
def test_every_sentence_parses_back(levels: tuple[float, ...], seed: int) -> None:
    channel = ChannelSpec(reliabilities=levels)
    grammar = Grammar(channel)
    rng = np.random.default_rng(seed)
    symbols = channel.observe(rng, STANDARD_WORLD.sample(rng, 1, 20))[0]
    sentences = grammar.tokens(grammar.sample(rng, channel.class_index(symbols)))
    for tokens, truth in zip(sentences, symbols, strict=True):
        assert parse(decode(tokens)) == tuple(truth)


def test_captured_fraction_endpoints() -> None:
    assert captured_fraction(2.0, 1.0, 1.0) == 1.0
    assert captured_fraction(2.0, 2.0, 1.0) == 0.0
    assert np.isnan(captured_fraction(1.0, 1.0, 1.0))
