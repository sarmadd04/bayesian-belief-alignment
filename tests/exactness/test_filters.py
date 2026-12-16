from itertools import product

import numpy as np
import pytest

from belief_geometry.channels import FUSION_WORLDS, SETTINGS, ChannelSpec, emission_matrix
from belief_geometry.exact.filter import FusionObserver, StreamObserver, factor_marginals
from belief_geometry.world import COUPLED_WORLD, JOINT_STATES, STANDARD_WORLD, stay_matrix

LENGTH = 6


def enumerate_single_factor(reliability: float, stay: float, symbols: list[int]) -> np.ndarray:
    emission, transition = emission_matrix(reliability), stay_matrix(stay)
    posterior = np.zeros(3)
    for path in product(range(3), repeat=len(symbols)):
        weight = 1.0 / 3.0
        for step, state in enumerate(path):
            weight *= emission[state, symbols[step]]
            if step:
                weight *= transition[path[step - 1], state]
        posterior[path[-1]] += weight
    return posterior / posterior.sum()


def enumerate_coupled(channel: ChannelSpec, symbols: np.ndarray) -> np.ndarray:
    coupling = COUPLED_WORLD.coupling
    assert coupling is not None
    paths = np.array(list(product(range(9), repeat=len(symbols))))
    driver, target = paths // 3, paths % 3
    weights = np.ones(len(paths))
    drive_emission = emission_matrix(channel.reliabilities[0])
    target_emission = emission_matrix(channel.reliabilities[2])
    calm = stay_matrix(coupling.stay_when_triggered)
    restless = stay_matrix(coupling.stay_otherwise)
    for step in range(len(symbols)):
        weights *= drive_emission[driver[:, step], symbols[step, 0]]
        weights *= target_emission[target[:, step], symbols[step, 2]]
        if step:
            before, after = target[:, step - 1], target[:, step]
            weights *= stay_matrix(0.85)[driver[:, step - 1], driver[:, step]]
            weights *= np.where(
                driver[:, step - 1] == coupling.trigger,
                calm[before, after],
                restless[before, after],
            )
    joint = np.zeros((3, 3))
    np.add.at(joint, (driver[:, -1], target[:, -1]), weights)
    return joint / joint.sum()


@pytest.mark.parametrize("setting", list(SETTINGS))
def test_factored_filter_matches_path_enumeration(setting: str) -> None:
    channel = SETTINGS[setting]
    rng = np.random.default_rng(1)
    symbols = channel.observe(rng, STANDARD_WORLD.sample(rng, 3, LENGTH))
    beliefs = StreamObserver(STANDARD_WORLD, channel).beliefs(symbols)
    for row in range(3):
        for factor in channel.shown:
            exact = enumerate_single_factor(
                channel.reliabilities[factor], 0.85, symbols[row, :, factor].tolist()
            )
            np.testing.assert_allclose(beliefs.marginals[row, -1, factor], exact, atol=1e-12)


def test_joint_filter_matches_path_enumeration_in_the_coupled_world() -> None:
    channel = SETTINGS["S1"]
    rng = np.random.default_rng(2)
    symbols = channel.observe(rng, COUPLED_WORLD.sample(rng, 3, LENGTH))
    beliefs = StreamObserver(COUPLED_WORLD, channel).beliefs(symbols)
    for row in range(3):
        cube = beliefs.joint[row, -1].reshape(3, 3, 3).sum(axis=1)
        np.testing.assert_allclose(cube, enumerate_coupled(channel, symbols[row]), atol=1e-12)


def test_joint_and_factored_filters_agree_when_factors_are_independent() -> None:
    channel = SETTINGS["S2"]
    rng = np.random.default_rng(3)
    symbols = channel.observe(rng, STANDARD_WORLD.sample(rng, 20, 12))
    from belief_geometry.exact.filter import factor_likelihoods, filter_joint, join_factors

    joint = filter_joint(
        join_factors(factor_likelihoods(channel, symbols)), STANDARD_WORLD.joint_transition()
    )
    beliefs = StreamObserver(STANDARD_WORLD, channel).beliefs(symbols)
    np.testing.assert_allclose(joint.posterior, beliefs.joint, atol=1e-12)
    np.testing.assert_allclose(joint.log_evidence, beliefs.log_evidence, atol=1e-12)
    np.testing.assert_allclose(factor_marginals(joint.posterior), beliefs.marginals, atol=1e-12)


def test_fused_filter_unscrambles_with_the_key() -> None:
    spec = FUSION_WORLDS["synergistic"]
    rng = np.random.default_rng(4)
    states = STANDARD_WORLD.sample(rng, 4, LENGTH)
    image, sentence = spec.observe(rng, states)
    fused = FusionObserver(STANDARD_WORLD, spec).beliefs(image, sentence)
    for row in range(4):
        revealed = ((image[row, :, 0] - sentence[row, :, 0]) % 3).tolist()
        exact = enumerate_single_factor(0.9, 0.85, revealed)
        np.testing.assert_allclose(fused.after_both.marginals[row, -1, 0], exact, atol=1e-12)


def test_scrambled_modalities_say_nothing_alone() -> None:
    from belief_geometry.exact.information import decompose, factor_tables, mutual_information

    spec = FUSION_WORLDS["synergistic"]
    table = factor_tables(spec, 0)
    assert abs(table.sum() - 1.0) < 1e-12
    assert abs(mutual_information(table.sum(axis=2))) < 1e-12
    assert abs(mutual_information(table.sum(axis=1))) < 1e-12
    parts = decompose(spec, 0)
    assert parts.synergistic > 0.5
    assert abs(parts.redundant) + abs(parts.unique_image) + abs(parts.unique_text) < 1e-12


def test_image_distribution_marginalizes_over_hidden_states() -> None:
    spec = FUSION_WORLDS["mixed"]
    rng = np.random.default_rng(5)
    observer = FusionObserver(STANDARD_WORLD, spec)
    belief = rng.dirichlet(np.ones(JOINT_STATES), size=5)
    _, sentence = spec.observe(rng, STANDARD_WORLD.sample(rng, 5, 1))
    result = observer.image_distribution(belief, sentence[:, 0])
    np.testing.assert_allclose(result.sum(axis=1), 1.0)
    for row in range(5):
        key = sentence[row, 0, 1]
        for image_class, (shape, color) in enumerate(product(range(3), repeat=2)):
            expected = 0.0
            for state, (s, c, _) in enumerate(product(range(3), repeat=3)):
                emission = emission_matrix(0.9)
                expected += belief[row, state] * emission[s, shape] * emission[c, (color - key) % 3]
            assert abs(expected - result[row, image_class]) < 1e-12
