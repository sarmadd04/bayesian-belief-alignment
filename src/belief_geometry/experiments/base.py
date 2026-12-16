from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import polars as pl
from pydantic import BaseModel, ConfigDict

from belief_geometry.channels import STANDARD_SETTINGS
from belief_geometry.fused import FusionConfig
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, TrainingConfig

TrainingJob = StreamConfig | FusionConfig
Summary = dict[str, Any]


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    training: TrainingConfig = TrainingConfig()
    seeds: int = 3


class StreamGridConfig(ExperimentConfig):
    settings: tuple[str, ...] = tuple(STANDARD_SETTINGS)

    def grid(self) -> list[StreamConfig]:
        return [
            StreamConfig(setting=setting, modality=modality, seed=seed, training=self.training)
            for seed in range(self.seeds)
            for setting in self.settings
            for modality in ("vision", "text")
        ]


class Experiment[C: ExperimentConfig](ABC):
    name: ClassVar[str]
    config_type: type[C]

    @abstractmethod
    def jobs(self, config: C) -> list[TrainingJob]: ...

    @abstractmethod
    def analyze(self, config: C, store: ResultStore) -> pl.DataFrame: ...

    @abstractmethod
    def summarize(self, metrics: pl.DataFrame) -> Summary: ...

    @abstractmethod
    def draw(self, metrics: pl.DataFrame, directory: Path) -> None: ...


def average(values: pl.Series) -> float:
    return float(values.to_numpy().mean())


def largest(values: pl.Series) -> float:
    return float(values.to_numpy().max())


def smallest(values: pl.Series) -> float:
    return float(values.to_numpy().min())


def rounded(values: dict[str, float | int], digits: int = 4) -> dict[str, float | int]:
    return {k: round(v, digits) if isinstance(v, float) else v for k, v in values.items()}
