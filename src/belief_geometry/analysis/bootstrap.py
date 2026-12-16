from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from belief_geometry.world import FloatArray, IntArray

WeightedStatistic = Callable[[FloatArray], float]


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    units: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "estimate": self.estimate,
            "low": self.low,
            "high": self.high,
            "units": self.units,
        }


def _multiplicities(rng: np.random.Generator, groups: int) -> FloatArray:
    return np.bincount(rng.integers(0, groups, size=groups), minlength=groups).astype(np.float64)


def crossed_bootstrap(
    statistic: WeightedStatistic,
    memberships: list[list[IntArray]],
    replicates: int = 2000,
    seed: int = 0,
) -> Interval:
    rng = np.random.default_rng(seed)
    rows = len(memberships[0][0])
    sizes = [int(max(column.max() for column in unit)) + 1 for unit in memberships]
    draws: list[float] = []
    while len(draws) < replicates:
        weights = np.ones(rows)
        for unit, size in zip(memberships, sizes, strict=True):
            counts = _multiplicities(rng, size)
            for column in unit:
                weights *= counts[column]
        if np.count_nonzero(weights) >= min(3, rows):
            draws.append(statistic(weights))
    values = np.array(draws)
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return Interval(statistic(np.ones(rows)), float(low), float(high), int(np.prod(sizes)))


def mean_interval(values: FloatArray, replicates: int = 2000, seed: int = 0) -> Interval:
    unit = [np.arange(len(values))]
    return crossed_bootstrap(
        lambda w: float(np.average(values, weights=w)), [unit], replicates, seed
    )


def compare_interval(
    statistic: Callable[[FloatArray, FloatArray, FloatArray], float],
    predicted: FloatArray,
    measured: FloatArray,
    memberships: list[list[IntArray]],
) -> Interval:
    return crossed_bootstrap(lambda weights: statistic(predicted, measured, weights), memberships)


def weighted_mean(values: FloatArray, _: FloatArray, weights: FloatArray) -> float:
    return float(np.average(values, weights=weights))


def weighted_correlation(first: FloatArray, second: FloatArray, weights: FloatArray) -> float:
    centered_first = first - np.average(first, weights=weights)
    centered_second = second - np.average(second, weights=weights)
    scale = np.sqrt(np.sum(weights * centered_first**2) * np.sum(weights * centered_second**2))
    if scale <= 0.0:
        return float("nan")
    return float(np.sum(weights * centered_first * centered_second) / scale)


def weighted_error(first: FloatArray, second: FloatArray, weights: FloatArray) -> float:
    return float(np.average(np.abs(first - second), weights=weights))


def fitted_error(predictor: FloatArray, target: FloatArray, weights: FloatArray) -> float:
    design = np.stack([predictor, np.ones_like(predictor)], axis=1)
    root = np.sqrt(weights)[:, None]
    coefficients, *_ = np.linalg.lstsq(design * root, target * root[:, 0], rcond=None)
    return weighted_error(design @ coefficients, target, weights)
