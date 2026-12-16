import numpy as np
import pytest

from belief_geometry.analysis.necessity import remove_beliefs, rival_summaries
from belief_geometry.channels import HIDDEN


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_removing_the_belief_ends_alignment_that_only_the_belief_caused(
    rng: np.random.Generator,
) -> None:
    belief = rng.normal(size=(4000, 4))
    states = [
        belief @ rng.normal(size=(4, 32)) + 0.3 * rng.normal(size=(4000, 32)) for _ in range(2)
    ]
    removal = remove_beliefs((belief, belief), (states[0], states[1]))
    assert removal.directions_removed == 4
    assert removal.intact > 0.5
    assert abs(removal.belief_removed) < 0.02
    assert removal.others_removed == pytest.approx(removal.intact, abs=0.02)


def test_removing_the_belief_keeps_alignment_that_has_another_cause(
    rng: np.random.Generator,
) -> None:
    belief, other = rng.normal(size=(4000, 4)), 2.0 * rng.normal(size=(4000, 2))
    states = [
        np.hstack([belief, other]) @ rng.normal(size=(6, 32)) + 0.1 * rng.normal(size=(4000, 32))
        for _ in range(2)
    ]
    removal = remove_beliefs((belief, belief), (states[0], states[1]))
    assert removal.belief_removed > 0.3


def test_rival_summaries_follow_their_definitions() -> None:
    symbols = np.array([[[0, HIDDEN], [1, HIDDEN], [1, HIDDEN], [2, HIDDEN]]])
    rivals = rival_summaries(symbols, 0.5)
    assert rivals["last_observation"][0, :4].tolist() == [0, 0, 1, 0]
    assert rivals["running_average"][0, :4].tolist() == [0.25, 0.5, 0.25, 0]
    assert rivals["fading_average"][0, :4] == pytest.approx(np.array([1, 6, 8, 0]) / 15)
    assert rivals["last_three_observations"].shape == (1, 24)
