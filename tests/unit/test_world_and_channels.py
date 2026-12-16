import numpy as np
import pytest
from pydantic import ValidationError

from belief_geometry.channels import FUSION_WORLDS, HIDDEN, SETTINGS, ChannelSpec, emission_matrix
from belief_geometry.exact.filter import class_emission
from belief_geometry.world import COUPLED_WORLD, JOINT_STATES, STANDARD_WORLD, stay_matrix


@pytest.mark.parametrize("world", [STANDARD_WORLD, COUPLED_WORLD])
def test_transitions_are_stochastic_and_keep_the_uniform_state(world) -> None:
    joint = world.joint_transition()
    np.testing.assert_allclose(joint.sum(axis=1), 1.0)
    np.testing.assert_allclose(np.full(JOINT_STATES, 1 / JOINT_STATES) @ joint, 1 / JOINT_STATES)


@pytest.mark.parametrize("reliability", [0.0, 0.5, 1.0])
def test_emissions_are_stochastic(reliability: float) -> None:
    np.testing.assert_allclose(emission_matrix(reliability).sum(axis=1), 1.0)


@pytest.mark.parametrize("name", list(SETTINGS))
def test_class_emissions_are_stochastic(name: str) -> None:
    np.testing.assert_allclose(class_emission(SETTINGS[name]).sum(axis=1), 1.0)


def test_sampled_transitions_match_the_coupled_specification() -> None:
    states = COUPLED_WORLD.sample(np.random.default_rng(0), 20_000, 12)
    stayed = states[:, 1:, 2] == states[:, :-1, 2]
    triggered = states[:, :-1, 0] == 0
    assert abs(stayed[triggered].mean() - 0.95) < 0.005
    assert abs(stayed[~triggered].mean() - 0.70) < 0.005


def test_observations_match_the_emission_matrix() -> None:
    rng = np.random.default_rng(0)
    states = STANDARD_WORLD.sample(rng, 50_000, 2)
    symbols = SETTINGS["S3"].observe(rng, states)
    assert (symbols[..., 2] == HIDDEN).all()
    agreement = (symbols[..., 0] == states[..., 0]).mean()
    assert abs(agreement - emission_matrix(0.85)[0, 0]) < 0.005


def test_scrambled_images_are_uniform_given_the_state() -> None:
    rng = np.random.default_rng(0)
    states = STANDARD_WORLD.sample(rng, 60_000, 1)
    image, sentence = FUSION_WORLDS["synergistic"].observe(rng, states)
    for symbols in (image, sentence):
        table = np.zeros((3, 3))
        np.add.at(table, (states[:, 0, 0], symbols[:, 0, 0]), 1)
        np.testing.assert_allclose(table / table.sum(), 1 / 9, atol=0.005)


def test_invalid_specifications_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ChannelSpec(reliabilities=(0.0, 0.0, 0.0))
    with pytest.raises(ValidationError):
        ChannelSpec(reliabilities=(1.2, 0.0, 0.0))


def test_stay_matrix_diagonal() -> None:
    np.testing.assert_allclose(np.diag(stay_matrix(0.85)), 0.85)
