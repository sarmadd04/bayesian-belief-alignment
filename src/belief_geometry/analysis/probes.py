from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from belief_geometry.channels import HIDDEN
from belief_geometry.world import FloatArray, IntArray


@dataclass(frozen=True)
class LinearMap:
    weights: FloatArray
    source_mean: FloatArray
    target_mean: FloatArray

    def __call__(self, source: FloatArray) -> FloatArray:
        return cast(FloatArray, (source - self.source_mean) @ self.weights + self.target_mean)


def fit_linear(source: FloatArray, target: FloatArray, cutoff: float = 1e-8) -> LinearMap:
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    weights, *_ = np.linalg.lstsq(source - source_mean, target - target_mean, rcond=cutoff)
    return LinearMap(weights, source_mean, target_mean)


def explained_variance(prediction: FloatArray, target: FloatArray) -> float:
    total = float(np.sum((target - target.mean(axis=0)) ** 2))
    if total < 1e-12:
        return float("nan")
    return 1.0 - float(np.sum((target - prediction) ** 2)) / total


def probe_score(source: FloatArray, target: FloatArray, fit_count: int) -> float:
    probe = fit_linear(source[:fit_count], target[:fit_count])
    return explained_variance(probe(source[fit_count:]), target[fit_count:])


def recent_observations(symbols: IntArray, window: int = 3) -> FloatArray:
    recent = symbols[:, -window:].reshape(len(symbols), -1)
    return np.eye(HIDDEN + 1)[recent].reshape(len(symbols), -1)
