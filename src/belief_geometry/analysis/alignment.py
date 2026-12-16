from __future__ import annotations

from typing import cast

import numpy as np
from scipy.spatial import cKDTree

from belief_geometry.world import FloatArray


def _center(features: FloatArray) -> FloatArray:
    return cast(FloatArray, features - features.mean(axis=0, keepdims=True))


def linear_cka(first: FloatArray, second: FloatArray) -> float:
    first, second = _center(first), _center(second)
    cross = float(np.sum((first.T @ second) ** 2))
    scale = float(np.sqrt(np.sum((first.T @ first) ** 2) * np.sum((second.T @ second) ** 2)))
    return cross / scale if scale > 0.0 else 0.0


def _unbiased_product(first: FloatArray, second: FloatArray) -> float:
    count = len(first)
    cross = float(np.sum((first.T @ second) ** 2))
    first_norms, second_norms = np.sum(first**2, axis=1), np.sum(second**2, axis=1)
    trace = cross - float(first_norms @ second_norms)
    first_sums = first @ first.sum(axis=0) - first_norms
    second_sums = second @ second.sum(axis=0) - second_norms
    total = float(first_sums.sum() * second_sums.sum()) / ((count - 1) * (count - 2))
    mixed = 2.0 * float(first_sums @ second_sums) / (count - 2)
    return (trace + total - mixed) / (count * (count - 3))


def debiased_cka(first: FloatArray, second: FloatArray) -> float:
    first, second = _center(first), _center(second)
    scale = _unbiased_product(first, first) * _unbiased_product(second, second)
    return _unbiased_product(first, second) / float(np.sqrt(scale)) if scale > 0.0 else 0.0


def _neighbors(features: FloatArray, count: int) -> FloatArray:
    unit = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    _, indices = cKDTree(unit).query(unit, k=count + 1, workers=1)
    rows = np.arange(len(features))[:, None]
    is_self = indices == rows
    missing = ~is_self.any(axis=1)
    is_self[missing, -1] = True
    return indices[~is_self].reshape(len(features), count)


def mutual_neighbors(first: FloatArray, second: FloatArray, count: int = 10) -> float:
    near_first = _neighbors(_center(first), count)
    near_second = _neighbors(_center(second), count)
    shared = (near_first[:, :, None] == near_second[:, None, :]).any(axis=2)
    return float(shared.mean())
