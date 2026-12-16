from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from belief_geometry.analysis.alignment import linear_cka
from belief_geometry.analysis.pairs import EvaluationCache
from belief_geometry.exact.alignment import belief_overlap, calibrated_prediction
from belief_geometry.experiments.base import (
    Experiment,
    ExperimentConfig,
    Summary,
    TrainingJob,
    average,
    largest,
    smallest,
)
from belief_geometry.plotting import SERIES, logarithmic_steps_axis, panels, reference, save
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, ensure_stream, load_activations


class DevelopmentConfig(ExperimentConfig):
    pairs: tuple[tuple[str, str], ...] = (
        ("S1", "S1"),
        ("S1", "S3"),
        ("S2", "S4"),
        ("S3", "S4"),
        ("S3", "S5"),
        ("S7", "S3"),
    )

    def streams(self, pair: tuple[str, str], seed: int) -> tuple[StreamConfig, StreamConfig]:
        return (
            StreamConfig(setting=pair[0], modality="vision", seed=seed, training=self.training),
            StreamConfig(setting=pair[1], modality="text", seed=seed, training=self.training),
        )


class Development(Experiment[DevelopmentConfig]):
    name = "E4"
    config_type = DevelopmentConfig

    def jobs(self, config: DevelopmentConfig) -> list[TrainingJob]:
        return [
            stream
            for seed in range(config.seeds)
            for pair in config.pairs
            for stream in config.streams(pair, seed)
        ]

    def analyze(self, config: DevelopmentConfig, store: ResultStore) -> pl.DataFrame:
        cache = EvaluationCache()
        rows = []
        for seed in range(config.seeds):
            for pair in config.pairs:
                vision, text = config.streams(pair, seed)
                beliefs = [cache.get(c).beliefs.marginal_features() for c in (vision, text)]
                archives = [load_activations(c, store) for c in (vision, text)]
                histories = [ensure_stream(c, store) for c in (vision, text)]
                fit = len(beliefs[0]) // 2
                for index, step in enumerate(histories[0]["step"]):
                    states = [archive[f"step_{step}"] for archive in archives]
                    rows.append(
                        {
                            "pair": f"{pair[0]}-{pair[1]}",
                            "seed": seed,
                            "step": step,
                            "measured": linear_cka(states[0][fit:], states[1][fit:]),
                            "parameter_free": belief_overlap(beliefs[0][fit:], beliefs[1][fit:]),
                            "calibrated": calibrated_prediction(
                                beliefs[0], beliefs[1], states[0], states[1], fit
                            ),
                            "vision_gap": histories[0]["gap"][index],
                            "text_gap": histories[1]["gap"][index],
                        }
                    )
        return pl.DataFrame(rows)

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        final_step = metrics["step"].max()
        final = metrics.filter(pl.col("step") == final_step)
        peaks = metrics.group_by("pair", "seed").agg(
            pl.col("measured").max().alias("peak"),
            pl.col("measured").sort_by("step").last().alias("final"),
        )
        trained = metrics.filter(pl.col("step") > 0)
        return {
            "runs": len(final),
            "final_error_parameter_free": round(
                average((final["measured"] - final["parameter_free"]).abs()), 4
            ),
            "final_error_calibrated": round(
                average((final["measured"] - final["calibrated"]).abs()), 4
            ),
            "largest_fall_from_peak": round(largest(peaks["peak"] - peaks["final"]), 4),
            "mean_fall_from_peak": round(average(peaks["peak"] - peaks["final"]), 4),
            "final_alignment_range": [
                round(smallest(final["measured"]), 4),
                round(largest(final["measured"]), 4),
            ],
            "calibrated_error_during_training": round(
                average((trained["measured"] - trained["calibrated"]).abs()), 4
            ),
        }

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        pairs = metrics["pair"].unique(maintain_order=True).to_list()
        columns = min(3, len(pairs))
        rows = int(np.ceil(len(pairs) / columns))
        figure, axes = panels(rows, columns, 3.1 * columns, 2.7 * rows)
        for panel, pair in zip(axes, pairs, strict=False):
            group = metrics.filter(pl.col("pair") == pair)
            steps = group.group_by("step").agg(pl.col("measured", "calibrated").mean()).sort("step")
            x = np.maximum(steps["step"].to_numpy(), 3)
            panel.plot(
                x, steps["measured"], color=SERIES[0], marker="o", mec="white", label="measured"
            )
            panel.plot(x, steps["calibrated"], color=SERIES[1], label="calibrated prediction")
            reference(panel, float(group["parameter_free"][0]), "predicted before training")
            logarithmic_steps_axis(panel)
            panel.set_ylim(0.0, 1.0)
            panel.set_title(f"vision {pair.split('-')[0]}, text {pair.split('-')[1]}")
            panel.set_xlabel("training step")
        axes[0].set_ylabel("alignment (CKA)")
        axes[0].legend(fontsize=8)
        save(figure, metrics, directory, "e4_development")
