from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

FACTORS = ("shape", "color", "pattern")
FACTOR_COUNT = len(FACTORS)
VALUES = 3
JOINT_STATES = VALUES**FACTOR_COUNT

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

JOINT_FACTOR_VALUES: IntArray = np.stack(
    np.unravel_index(np.arange(JOINT_STATES), (VALUES,) * FACTOR_COUNT), axis=1
).astype(np.int64)


def stay_matrix(stay: float) -> FloatArray:
    move = (1.0 - stay) / (VALUES - 1)
    return np.full((VALUES, VALUES), move) + np.eye(VALUES) * (stay - move)


class Coupling(BaseModel):
    model_config = ConfigDict(frozen=True)

    driver: int = 0
    target: int = 2
    trigger: int = 0
    stay_when_triggered: float = 0.95
    stay_otherwise: float = 0.70


class WorldSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    stay: tuple[float, float, float] = (0.85, 0.85, 0.85)
    coupling: Coupling | None = None

    @model_validator(mode="after")
    def check_probabilities(self) -> Self:
        stays = list(self.stay)
        if self.coupling is not None:
            stays += [self.coupling.stay_when_triggered, self.coupling.stay_otherwise]
            if self.coupling.driver == self.coupling.target:
                raise ValueError("a factor cannot drive itself")
        if not all(0.0 <= stay <= 1.0 for stay in stays):
            raise ValueError("stay probabilities must lie in [0, 1]")
        return self

    @property
    def coupled(self) -> bool:
        return self.coupling is not None

    def factor_transitions(self) -> FloatArray:
        if self.coupled:
            raise ValueError("a coupled world has no independent factor transitions")
        return np.stack([stay_matrix(stay) for stay in self.stay])

    def joint_transition(self) -> FloatArray:
        joint = np.ones((JOINT_STATES, JOINT_STATES))
        for source in range(JOINT_STATES):
            stays = self._stays(JOINT_FACTOR_VALUES[source][None])[0]
            for factor in range(FACTOR_COUNT):
                row = stay_matrix(stays[factor])[JOINT_FACTOR_VALUES[source, factor]]
                joint[source] *= row[JOINT_FACTOR_VALUES[:, factor]]
        return joint

    def sample(self, rng: np.random.Generator, count: int, steps: int) -> IntArray:
        states = np.empty((count, steps, FACTOR_COUNT), dtype=np.int64)
        states[:, 0] = rng.integers(0, VALUES, size=(count, FACTOR_COUNT))
        for step in range(1, steps):
            previous = states[:, step - 1]
            moves = rng.random((count, FACTOR_COUNT)) >= self._stays(previous)
            offsets = rng.integers(1, VALUES, size=(count, FACTOR_COUNT))
            states[:, step] = (previous + moves * offsets) % VALUES
        return states

    def _stays(self, states: IntArray) -> FloatArray:
        stays = np.broadcast_to(np.asarray(self.stay), states.shape).copy()
        if self.coupling is not None:
            triggered = states[:, self.coupling.driver] == self.coupling.trigger
            stays[:, self.coupling.target] = np.where(
                triggered, self.coupling.stay_when_triggered, self.coupling.stay_otherwise
            )
        return stays


STANDARD_WORLD = WorldSpec()
COUPLED_WORLD = WorldSpec(coupling=Coupling())
