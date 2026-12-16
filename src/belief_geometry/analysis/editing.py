from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from belief_geometry.analysis.probes import LinearMap, fit_linear
from belief_geometry.exact.loss import kl_divergence
from belief_geometry.models.layers import LayerEdit
from belief_geometry.world import FloatArray

RunWithEdit = Callable[[LayerEdit | None], FloatArray]


@dataclass(frozen=True)
class EditOutcome:
    layer: int
    unedited: float
    belief: float
    random: float
    transplant: float
    unchanged_target: float


def replace_at(layer: int, position: int, shift: FloatArray) -> LayerEdit:
    delta = torch.from_numpy(shift.astype(np.float32))

    def edit(index: int, hidden: Tensor) -> Tensor:
        if index != layer:
            return hidden
        changed = hidden.clone()
        changed[:, position] += delta.to(hidden.device)
        return changed

    return edit


def capture_at(position: int, sink: list[FloatArray]) -> LayerEdit:
    def edit(index: int, hidden: Tensor) -> Tensor:
        sink.append(hidden[:, position].detach().cpu().numpy().astype(np.float64))
        return hidden

    return edit


def fit_belief_encoding(beliefs: FloatArray, activations: FloatArray) -> LinearMap:
    return fit_linear(beliefs, activations)


def assess_edits(
    run: RunWithEdit,
    position: int,
    encodings: list[LinearMap],
    beliefs: FloatArray,
    donors: np.ndarray,
    exact_before: FloatArray,
    exact_after: FloatArray,
    seed: int = 0,
) -> list[EditOutcome]:
    rng = np.random.default_rng(seed)
    activations: list[FloatArray] = []
    plain = run(capture_at(position, activations))
    unchanged = float(kl_divergence(exact_before, plain).mean())
    unedited = float(kl_divergence(exact_after, plain).mean())
    outcomes = []
    for layer, encoding in enumerate(encodings):
        shift = (beliefs[donors] - beliefs) @ encoding.weights
        direction = rng.normal(size=shift.shape)
        direction *= np.linalg.norm(shift, axis=1, keepdims=True) / np.linalg.norm(
            direction, axis=1, keepdims=True
        )
        transplant = activations[layer][donors] - activations[layer]
        belief, random, full = (
            float(kl_divergence(exact_after, run(replace_at(layer, position, change))).mean())
            for change in (shift, direction, transplant)
        )
        outcomes.append(EditOutcome(layer, unedited, belief, random, full, unchanged))
    return outcomes
