from __future__ import annotations

from pathlib import Path

import polars as pl

from belief_geometry.analysis.pairs import EvaluationCache
from belief_geometry.analysis.probes import probe_score, recent_observations
from belief_geometry.experiments.base import (
    Experiment,
    StreamGridConfig,
    Summary,
    TrainingJob,
    average,
    smallest,
)
from belief_geometry.plotting import SERIES, panels, reference, save
from belief_geometry.store import ResultStore
from belief_geometry.train import load_activations


class Posterior(Experiment[StreamGridConfig]):
    name = "E2"
    config_type = StreamGridConfig

    def jobs(self, config: StreamGridConfig) -> list[TrainingJob]:
        return list(config.grid())

    def analyze(self, config: StreamGridConfig, store: ResultStore) -> pl.DataFrame:
        cache = EvaluationCache()
        rows = []
        for stream in config.grid():
            evaluation = cache.get(stream)
            target = evaluation.beliefs.marginal_features()
            fit = len(target) // 2
            archive = load_activations(stream, store)
            layers = {name: archive[name] for name in sorted(archive) if name.startswith("layer_")}
            sources = {
                **layers,
                "untrained": archive["step_0"],
                "last three observations": recent_observations(evaluation.symbols),
            }
            for source, features in sources.items():
                rows.append(
                    {
                        "setting": stream.setting,
                        "modality": stream.modality,
                        "seed": stream.seed,
                        "source": source,
                        "r_squared": probe_score(features, target, fit),
                    }
                )
        return pl.DataFrame(rows)

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {}
        for modality in ("vision", "text"):
            group = metrics.filter(pl.col("modality") == modality)
            final = group.filter(pl.col("source").str.starts_with("layer_"))["source"].max()
            last = group.filter(pl.col("source") == final)["r_squared"]
            summary[modality] = {
                "final_layer_mean": round(average(last), 4),
                "final_layer_worst": round(smallest(last), 4),
                "untrained_mean": self._mean(group, "untrained"),
                "recent_observations_mean": self._mean(group, "last three observations"),
            }
        return summary

    @staticmethod
    def _mean(group: pl.DataFrame, source: str) -> float:
        return round(average(group.filter(pl.col("source") == source)["r_squared"]), 4)

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        figure, axes = panels(1, 2, 8.4, 3.4)
        for slot, (panel, modality) in enumerate(zip(axes, ("vision", "text"), strict=True)):
            group = metrics.filter(pl.col("modality") == modality)
            layers = (
                group.filter(pl.col("source").str.starts_with("layer_"))
                .group_by("source")
                .agg(
                    pl.col("r_squared").mean().alias("mean"),
                    pl.col("r_squared").min().alias("low"),
                    pl.col("r_squared").max().alias("high"),
                )
                .sort("source")
            )
            positions = range(len(layers))
            panel.fill_between(
                positions, layers["low"], layers["high"], color=SERIES[slot], alpha=0.12, lw=0
            )
            panel.plot(positions, layers["mean"], color=SERIES[slot], marker="o", mec="white")
            for source in ("untrained", "last three observations"):
                reference(panel, self._mean(group, source), source)
            names = [*(f"block {i}" for i in range(1, len(layers))), "output"]
            panel.set_xticks(list(positions), names)
            panel.set_ylim(0.0, 1.02)
            panel.set_title(f"{modality.capitalize()} streams")
            panel.set_ylabel("R² of the exact posterior")
        save(figure, metrics, directory, "e2_posterior")
