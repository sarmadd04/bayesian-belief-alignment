from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from belief_geometry.world import FloatArray


def _center(features: FloatArray) -> FloatArray:
    return cast(FloatArray, features - features.mean(axis=0, keepdims=True))


def belief_overlap(first: FloatArray, second: FloatArray) -> float:
    first, second = _center(first), _center(second)
    cross = np.linalg.norm(first.T @ second) ** 2
    return float(cross / (np.linalg.norm(first.T @ first) * np.linalg.norm(second.T @ second)))


def log_belief_features(marginals: FloatArray) -> FloatArray:
    logs = np.log(np.maximum(marginals, 1e-300))
    centered = logs - logs.mean(axis=-1, keepdims=True)
    return cast(FloatArray, centered.reshape(len(marginals), -1))


@dataclass(frozen=True)
class Encoding:
    weights: FloatArray
    explained: float


def fit_encoding(beliefs: FloatArray, activations: FloatArray) -> Encoding:
    centered_beliefs, centered_activations = _center(beliefs), _center(activations)
    weights, *_ = np.linalg.lstsq(centered_beliefs, centered_activations, rcond=1e-10)
    residual = centered_activations - centered_beliefs @ weights
    explained = 1.0 - float(np.sum(residual**2) / np.sum(centered_activations**2))
    return Encoding(weights, explained)


def calibrated_prediction(
    first_beliefs: FloatArray,
    second_beliefs: FloatArray,
    first_activations: FloatArray,
    second_activations: FloatArray,
    fit_count: int,
) -> float:
    first = fit_encoding(first_beliefs[:fit_count], first_activations[:fit_count])
    second = fit_encoding(second_beliefs[:fit_count], second_activations[:fit_count])
    overlap = _center(first_beliefs[fit_count:]).T @ _center(second_beliefs[fit_count:])
    held_first = _center(first_activations[fit_count:])
    held_second = _center(second_activations[fit_count:])
    numerator = np.linalg.norm(first.weights.T @ overlap @ second.weights) ** 2
    denominator = np.linalg.norm(held_first.T @ held_first) * np.linalg.norm(
        held_second.T @ held_second
    )
    return float(numerator / denominator)
