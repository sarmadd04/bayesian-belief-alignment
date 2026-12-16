from __future__ import annotations

import numpy as np
import polars as pl

from belief_geometry.analysis.pairs import EvaluationCache
from belief_geometry.analysis.probes import probe_score
from belief_geometry.channels import FAINT_SETTINGS
from belief_geometry.experiments.base import StreamGridConfig, Summary, average, largest
from belief_geometry.experiments.e9_necessity import RIVALS, RemovalExperiment, summaries
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, ensure_stream
from belief_geometry.world import WorldSpec


class MemoryConfig(StreamGridConfig):
    settings: tuple[str, ...] = tuple(FAINT_SETTINGS)
    world: WorldSpec = WorldSpec(stay=(0.95, 0.95, 0.95))

    def grid(self) -> list[StreamConfig]:
        return [stream.model_copy(update={"world": self.world}) for stream in super().grid()]


class Memory(RemovalExperiment[MemoryConfig]):
    name = "E10"
    config_type = MemoryConfig
    figure_name = "e10_memory"

    def analyze(self, config: MemoryConfig, store: ResultStore) -> pl.DataFrame:
        cache = EvaluationCache()
        gaps: dict[tuple[str, str, int], float] = {}
        linear: dict[tuple[str, str, int], dict[str, float]] = {}
        for stream in config.grid():
            key = (stream.modality, stream.setting, stream.seed)
            gaps[key] = float(ensure_stream(stream, store)["gap"][-1])
            theories = summaries(stream, cache)
            target = theories["posterior"]
            linear[key] = {
                name: probe_score(theories[name], target, len(target) // 2)
                for name in RIVALS
                if name != "posterior"
            }
        metrics = super().analyze(config, store)
        keys = [
            (("vision", row["vision"], row["seed"]), ("text", row["text"], row["seed"]))
            for row in metrics.iter_rows(named=True)
        ]
        return metrics.with_columns(
            pl.Series("worst_gap", [max(gaps[a], gaps[b]) for a, b in keys]),
            *(
                pl.Series(
                    f"{name}_explains_posterior",
                    [float(np.mean([linear[a][name], linear[b][name]])) for a, b in keys],
                )
                for name in RIVALS
                if name != "posterior"
            ),
        )

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary = super().summarize(metrics)
        summary["worst_gap_nats"] = round(largest(metrics["worst_gap"]), 5)
        summary["explains_posterior"] = {
            name: round(average(metrics[f"{name}_explains_posterior"]), 4)
            for name in RIVALS
            if name != "posterior"
        }
        return summary
