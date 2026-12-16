import numpy as np
import pytest
import torch
from scipy.stats import ortho_group

from belief_geometry.analysis.alignment import debiased_cka, linear_cka, mutual_neighbors
from belief_geometry.analysis.bootstrap import (
    crossed_bootstrap,
    mean_interval,
    weighted_correlation,
)
from belief_geometry.exact.alignment import belief_overlap, calibrated_prediction
from belief_geometry.objectives.jepa import sigreg
from belief_geometry.report import render


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_cka_ignores_rotation_and_scale(rng: np.random.Generator) -> None:
    features = rng.normal(size=(500, 12)) * np.arange(1, 13)
    rotated = 3.0 * features @ ortho_group.rvs(12, random_state=1) + 5.0
    assert linear_cka(features, rotated) == pytest.approx(1.0)
    assert debiased_cka(features, rotated) == pytest.approx(1.0)
    assert mutual_neighbors(features, features) == pytest.approx(1.0)


def test_debiased_cka_is_near_zero_for_independent_features(rng: np.random.Generator) -> None:
    scores = [
        debiased_cka(rng.normal(size=(300, 60)), rng.normal(size=(300, 60))) for _ in range(20)
    ]
    plain = linear_cka(rng.normal(size=(300, 60)), rng.normal(size=(300, 60)))
    assert abs(np.mean(scores)) < 0.01
    assert plain > 0.1


def test_both_cka_implementations_agree(rng: np.random.Generator) -> None:
    first, second = rng.normal(size=(200, 5)), rng.normal(size=(200, 7))
    assert belief_overlap(first, second) == pytest.approx(linear_cka(first, second))


def test_calibrated_prediction_recovers_known_encodings(rng: np.random.Generator) -> None:
    for noise in (0.0, 0.05, 0.2):
        shared = rng.normal(size=(4000, 6))
        beliefs = [shared @ rng.normal(size=(6, 6)) + rng.normal(size=(4000, 6)) for _ in range(2)]
        states = [
            b @ rng.normal(size=(6, 32)) + noise * rng.normal(size=(4000, 32)) for b in beliefs
        ]
        predicted = calibrated_prediction(*beliefs, *states, 2000)
        assert abs(predicted - linear_cka(states[0][2000:], states[1][2000:])) < 0.01


def test_shuffled_trajectories_break_the_prediction(rng: np.random.Generator) -> None:
    beliefs = rng.dirichlet(np.ones(3), size=4000)
    states = beliefs @ rng.normal(size=(3, 16))
    shuffled = states[rng.permutation(4000)]
    predicted = calibrated_prediction(beliefs, beliefs, states, states, 2000)
    assert predicted == pytest.approx(1.0)
    assert linear_cka(states[2000:], shuffled[2000:]) < 0.01


def test_sigreg_accepts_normal_and_rejects_collapse() -> None:
    frequencies = torch.linspace(0, 3, 17, dtype=torch.float64)
    weight = torch.exp(-(frequencies**2) / 2)
    variance = 1.0 - torch.exp(-(frequencies**2))
    expected = 2.0 * torch.trapezoid(variance * weight, frequencies).item()
    generator = torch.Generator().manual_seed(0)
    draws = [torch.randn(2000, 32, generator=generator, dtype=torch.float64) for _ in range(60)]
    average = np.mean([sigreg(draw, generator).item() for draw in draws])
    assert average == pytest.approx(expected, rel=0.1)
    assert sigreg(torch.zeros(2000, 32), generator).item() > 500 * expected


def test_bootstrap_resamples_groups_rather_than_rows(rng: np.random.Generator) -> None:
    groups = np.repeat(np.arange(8), 50)
    values = rng.normal(size=8)[groups] + 0.01 * rng.normal(size=400)
    naive = mean_interval(values)
    clustered = crossed_bootstrap(lambda w: float(np.average(values, weights=w)), [[groups]])
    assert clustered.high - clustered.low > 3 * (naive.high - naive.low)
    assert clustered.units == 8


def test_weighted_correlation_matches_numpy(rng: np.random.Generator) -> None:
    first, second = rng.normal(size=(2, 100))
    expected = np.corrcoef(first, second)[0, 1]
    assert weighted_correlation(first, second, np.ones(100)) == pytest.approx(expected)


def test_readme_numbers_are_refreshed_in_place() -> None:
    template = "gap <!--a|b;.2f-->?<!----> nats"
    once = render(template, {"a": {"b": 1.234}})
    assert once == "gap <!--a|b;.2f-->1.23<!----> nats"
    assert render(once, {"a": {"b": 2.0}}) == "gap <!--a|b;.2f-->2.00<!----> nats"
