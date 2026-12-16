from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from belief_geometry.analysis.bootstrap import compare_interval, weighted_mean
from belief_geometry.experiments.base import (
    Experiment,
    StreamGridConfig,
    Summary,
    TrainingJob,
    rounded,
)
from belief_geometry.plotting import panels, save, scatter
from belief_geometry.store import ResultStore
from belief_geometry.train import ensure_stream


class Optimality(Experiment[StreamGridConfig]):
    name = "E1"
    config_type = StreamGridConfig

    def jobs(self, config: StreamGridConfig) -> list[TrainingJob]:
        return list(config.grid())

    def analyze(self, config: StreamGridConfig, store: ResultStore) -> pl.DataFrame:
        rows = []
        for stream in config.grid():
            final = ensure_stream(stream, store).row(-1, named=True)
            identity = {
                "setting": stream.setting,
                "modality": stream.modality,
                "seed": stream.seed,
            }
            rows.append({**identity, **final})
        return pl.DataFrame(rows, infer_schema_length=None)

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {"models": len(metrics)}
        for (modality,), group in metrics.group_by("modality", maintain_order=True):
            gaps = group["gap"].to_numpy()
            settings = np.unique(group["setting"].to_numpy(), return_inverse=True)[1]
            interval = compare_interval(
                weighted_mean, gaps, gaps, [[settings], [group["seed"].to_numpy()]]
            )
            summary[str(modality)] = {
                "mean_gap_nats": rounded(interval.as_dict(), 5),
                "worst_gap_nats": round(float(gaps.max()), 5),
                "captured_fraction": round(
                    1.0
                    - float(gaps.sum())
                    / float((group["blind_loss"] - group["optimal_loss"]).sum()),
                    4,
                ),
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        figure, (axes,) = panels(1, 1, 6.4, 3.6)
        for slot, modality in enumerate(("vision", "text")):
            group = metrics.filter(pl.col("modality") == modality)
            positions = group["setting"].str.slice(1).cast(pl.Int64) + (slot - 0.5) * 0.24
            scatter(axes, positions, group["gap"], slot, modality)
        settings = sorted(metrics["setting"].unique())
        axes.set_xticks([int(s[1:]) for s in settings], settings)
        axes.set_ylim(bottom=0.0)
        axes.set_xlabel("channel setting")
        axes.set_ylabel("nats above the exact optimum")
        axes.set_title("How close each stream gets to the ideal observer")
        axes.legend(ncols=2)
        save(figure, metrics, directory, "e1_optimality")
