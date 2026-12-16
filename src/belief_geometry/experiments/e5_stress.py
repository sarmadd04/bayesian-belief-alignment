from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from belief_geometry.analysis.bootstrap import compare_interval, weighted_error
from belief_geometry.analysis.pairs import EvaluationCache
from belief_geometry.analysis.probes import probe_score
from belief_geometry.experiments.base import (
    Experiment,
    ExperimentConfig,
    Summary,
    TrainingJob,
    average,
    rounded,
)
from belief_geometry.experiments.e3_alignment import pair_memberships, score_streams
from belief_geometry.models.temporal import Architecture
from belief_geometry.plotting import SERIES, panels, save
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, load_activations
from belief_geometry.world import COUPLED_WORLD, FACTORS

CONDITIONS: dict[str, dict[str, object]] = {
    "standard": {},
    "contrastive": {"objective": "contrastive"},
    "jepa": {"objective": "jepa"},
    "width 4": {"architecture": Architecture(width=4)},
    "width 16": {"architecture": Architecture(width=16)},
    "width 128": {"architecture": Architecture(width=128)},
    "doubled nuisance": {"nuisance": "doubled"},
    "coupled world": {"world": COUPLED_WORLD},
    "recurrent": {"architecture": Architecture(recurrent=True)},
}


class StressConfig(ExperimentConfig):
    seeds: int = 2
    settings: tuple[str, ...] = ("S1", "S3", "S7")
    conditions: tuple[str, ...] = tuple(CONDITIONS)

    def streams(self, condition: str) -> dict[tuple[str, str, int], StreamConfig]:
        return {
            (modality, setting, seed): StreamConfig.model_validate(
                {
                    "setting": setting,
                    "modality": modality,
                    "seed": seed,
                    "training": self.training,
                    **CONDITIONS[condition],
                }
            )
            for seed in range(self.seeds)
            for setting in self.settings
            for modality in ("vision", "text")
        }


class Stress(Experiment[StressConfig]):
    name = "E5"
    config_type = StressConfig

    def jobs(self, config: StressConfig) -> list[TrainingJob]:
        return [job for name in config.conditions for job in config.streams(name).values()]

    def analyze(self, config: StressConfig, store: ResultStore) -> pl.DataFrame:
        cache = EvaluationCache()
        rows: list[dict[str, Any]] = []
        for condition in config.conditions:
            streams = config.streams(condition)
            readable = {
                key: self._factor_readout(stream, store, cache)
                for key, stream in streams.items()
                if store.completed("streams", stream)
            }
            for seed in range(config.seeds):
                for first in config.settings:
                    for second in config.settings:
                        keys = ("vision", first, seed), ("text", second, seed)
                        identity: dict[str, Any] = {
                            "condition": condition,
                            "vision": first,
                            "text": second,
                            "seed": seed,
                        }
                        missing = [streams[key] for key in keys if key not in readable]
                        if missing:
                            reason = store.failure("streams", missing[0])
                            rows.append({**identity, "failure": reason})
                            continue
                        scores = score_streams(streams[keys[0]], streams[keys[1]], store, cache)
                        sides = zip(("vision", "text"), keys, strict=True)
                        factor_scores = {
                            f"{side}_{name}": value
                            for side, key in sides
                            for name, value in readable[key].items()
                        }
                        rows.append({**scores, **identity, **factor_scores, "failure": None})
        return pl.DataFrame(rows, infer_schema_length=None)

    @staticmethod
    def _factor_readout(
        stream: StreamConfig, store: ResultStore, cache: EvaluationCache
    ) -> dict[str, float]:
        states = load_activations(stream, store)[f"step_{stream.training.steps}"]
        beliefs = cache.get(stream).beliefs
        fit = len(states) // 2
        return {
            name: probe_score(states, beliefs.marginals[:, -1, factor], fit)
            for factor, name in enumerate(FACTORS)
        }

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {}
        for (condition,), group in metrics.group_by("condition", maintain_order=True):
            valid = group.filter(pl.col("failure").is_null())
            entry: Summary = {"pairs": len(valid), "failed": len(group) - len(valid)}
            if len(valid):
                measured = valid["measured"].to_numpy()
                memberships = pair_memberships(valid)
                entry["mean_measured"] = round(float(measured.mean()), 4)
                for name in ("parameter_free", "calibrated", "calibrated_joint"):
                    values = valid[name].to_numpy()
                    interval = compare_interval(weighted_error, values, measured, memberships)
                    entry[f"{name}_error"] = rounded(interval.as_dict())
                entry["explained"] = {
                    side: round(average(valid[f"{side}_explained"]), 4)
                    for side in ("vision", "text")
                }
                entry["factor_readout"] = {
                    side: {
                        name: round(average(shown), 3)
                        for name in FACTORS
                        if len(shown := valid[f"{side}_{name}"].fill_nan(None).drop_nulls())
                    }
                    for side in ("vision", "text")
                }
            summary[str(condition)] = entry
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        valid = metrics.filter(pl.col("failure").is_null())
        names = valid["condition"].unique(maintain_order=True).to_list()
        figure, (axes,) = panels(1, 1, 7.2, 0.46 * len(names) + 1.3)
        positions = np.arange(len(names))[::-1]
        for slot, (column, label) in enumerate(
            (("parameter_free", "predicted before training"), ("calibrated", "calibrated"))
        ):
            errors = [
                average((group["measured"] - group[column]).abs())
                for group in (valid.filter(pl.col("condition") == name) for name in names)
            ]
            axes.barh(
                positions + (0.5 - slot) * 0.36,
                errors,
                height=0.32,
                color=SERIES[slot],
                label=label,
            )
        axes.set_yticks(positions, names)
        axes.grid(visible=False, axis="y")
        axes.set_xlabel("mean absolute error of the predicted alignment")
        axes.set_title("What breaks the prediction")
        axes.legend()
        save(figure, metrics, directory, "e5_stress")
