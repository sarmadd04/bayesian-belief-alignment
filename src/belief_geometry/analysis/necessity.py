from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from belief_geometry.analysis.alignment import debiased_cka
from belief_geometry.channels import HIDDEN
from belief_geometry.exact.alignment import fit_encoding
from belief_geometry.world import FloatArray, IntArray

TOLERANCE = 1e-3


@dataclass(frozen=True)
class Subspace:
    directions: FloatArray

    @property
    def size(self) -> int:
        return len(self.directions)

    def remove_from(self, states: FloatArray) -> FloatArray:
        return cast(FloatArray, states - states @ self.directions.T @ self.directions)


def belief_subspace(beliefs: FloatArray, states: FloatArray) -> Subspace:
    weights = fit_encoding(beliefs, states).weights
    written = (beliefs - beliefs.mean(axis=0)) @ weights
    _, strengths, directions = np.linalg.svd(written, full_matrices=False)
    strongest = strengths[0] if len(strengths) else 0.0
    return Subspace(directions[strengths > TOLERANCE * strongest])


def strongest_other_directions(states: FloatArray, belief: Subspace) -> Subspace:
    rest = belief.remove_from(states - states.mean(axis=0))
    _, _, directions = np.linalg.svd(rest, full_matrices=False)
    return Subspace(directions[: belief.size])


def variance_share(states: FloatArray, whole: FloatArray) -> float:
    return float(np.sum(np.var(states, axis=0)) / np.sum(np.var(whole, axis=0)))


@dataclass(frozen=True)
class Removal:
    intact: float
    belief_removed: float
    others_removed: float
    directions_removed: int
    variance_left: float
    control_variance_left: float


def remove_beliefs(
    beliefs: tuple[FloatArray, FloatArray], states: tuple[FloatArray, FloatArray]
) -> Removal:
    fit = len(states[0]) // 2
    without_belief, without_others, sizes, left, control_left = [], [], [], [], []
    for belief, state in zip(beliefs, states, strict=True):
        held = state[fit:]
        found = belief_subspace(belief[:fit], state[:fit])
        others = strongest_other_directions(state[:fit], found)
        without_belief.append(found.remove_from(held))
        without_others.append(others.remove_from(held))
        sizes.append(found.size)
        left.append(variance_share(without_belief[-1], held))
        control_left.append(variance_share(without_others[-1], held))
    return Removal(
        intact=debiased_cka(states[0][fit:], states[1][fit:]),
        belief_removed=debiased_cka(without_belief[0], without_belief[1]),
        others_removed=debiased_cka(without_others[0], without_others[1]),
        directions_removed=max(sizes),
        variance_left=float(np.mean(left)),
        control_variance_left=float(np.mean(control_left)),
    )


def rival_summaries(symbols: IntArray, persistence: float) -> dict[str, FloatArray]:
    count, steps = symbols.shape[:2]
    shown = np.eye(HIDDEN + 1)[symbols].reshape(count, steps, -1)
    fading = persistence ** np.arange(steps - 1, -1, -1)
    return {
        "last_observation": shown[:, -1],
        "last_three_observations": shown[:, -3:].reshape(count, -1),
        "running_average": shown.mean(axis=1),
        "fading_average": np.einsum("ntf,t->nf", shown, fading / fading.sum()),
    }
