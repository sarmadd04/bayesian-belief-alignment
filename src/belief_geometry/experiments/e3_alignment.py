from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from belief_geometry.analysis.bootstrap import (
    compare_interval,
    fitted_error,
    weighted_correlation,
    weighted_error,
)
from belief_geometry.analysis.pairs import (
    EvaluationCache,
    pair_information,
    score_pair,
    shared_factors,
)
from belief_geometry.experiments.base import (
    Experiment,
    StreamGridConfig,
    Summary,
    TrainingJob,
    average,
    largest,
    rounded,
)
from belief_geometry.plotting import identity_line, panels, save, scatter
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, ensure_stream, load_activations
from belief_geometry.world import IntArray

PREDICTORS = ("parameter_free", "parameter_free_log", "calibrated", "calibrated_log")
BASELINES = ("shared_factors", "stream_information", "mean_gap")


def score_streams(
    vision: StreamConfig, text: StreamConfig, store: ResultStore, cache: EvaluationCache
) -> dict[str, float | int | str]:
    final = f"step_{vision.training.steps}"
    scores = score_pair(
        cache.get(vision).beliefs,
        cache.get(text).beliefs,
        load_activations(vision, store)[final],
        load_activations(text, store)[final],
    )
    return {
        "vision": vision.setting,
        "text": text.setting,
        "seed": vision.seed,
        **scores.as_dict(),
    }


def pair_memberships(metrics: pl.DataFrame) -> list[list[IntArray]]:
    settings = sorted({*metrics["vision"], *metrics["text"]})
    lookup = {name: index for index, name in enumerate(settings)}
    return [
        [np.array([lookup[name] for name in metrics[side]]) for side in ("vision", "text")],
        [metrics["seed"].to_numpy()],
    ]


class Alignment(Experiment[StreamGridConfig]):
    name = "E3"
    config_type = StreamGridConfig

    def jobs(self, config: StreamGridConfig) -> list[TrainingJob]:
        return list(config.grid())

    def analyze(self, config: StreamGridConfig, store: ResultStore) -> pl.DataFrame:
        cache = EvaluationCache()
        streams = {(c.modality, c.setting, c.seed): c for c in config.grid()}
        rows = []
        for seed in range(config.seeds):
            for first in config.settings:
                for second in config.settings:
                    vision = streams["vision", first, seed]
                    text = streams["text", second, seed]
                    gaps = [ensure_stream(c, store)["gap"][-1] for c in (vision, text)]
                    rows.append(
                        {
                            **score_streams(vision, text, store, cache),
                            "shared_factors": float(shared_factors(first, second)),
                            "stream_information": pair_information(vision, text, cache),
                            "mean_gap": float(np.mean(gaps)),
                        }
                    )
        return pl.DataFrame(rows)

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        measured = metrics["measured"].to_numpy()
        memberships = pair_memberships(metrics)
        summary: Summary = {"pairs": len(metrics)}
        for name in (*PREDICTORS, *BASELINES):
            values = metrics[name].to_numpy()
            error = fitted_error if name in BASELINES else weighted_error
            summary[name] = {
                "correlation": rounded(
                    compare_interval(weighted_correlation, values, measured, memberships).as_dict()
                ),
                "mean_absolute_error": rounded(
                    compare_interval(error, values, measured, memberships).as_dict()
                ),
            }
            if name not in BASELINES:
                summary[name]["worst_error"] = round(float(np.abs(values - measured).max()), 4)
        summary["neighbors"] = {
            "highest": round(largest(metrics["neighbors"]), 4),
            "shuffled": round(average(metrics["neighbors_shuffled"]), 4),
            "correlation_with_prediction": round(
                float(np.corrcoef(metrics["neighbors"], metrics["parameter_free"])[0, 1]), 4
            ),
        }
        summary["debiased_shift"] = round(
            largest((metrics["measured"] - metrics["measured_debiased"]).abs()), 4
        )
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        figure, axes = panels(1, 2, 8.6, 4.3)
        titles = {
            "parameter_free": "Before training: posterior overlap",
            "calibrated": "After reading each model's own code",
        }
        for panel, (name, title) in zip(axes, titles.items(), strict=True):
            identity_line(panel)
            scatter(panel, metrics[name], metrics["measured"], 0)
            panel.set_xlim(-0.02, 1.02)
            panel.set_ylim(-0.02, 1.02)
            panel.set_aspect("equal")
            panel.set_title(title)
            panel.set_xlabel("predicted alignment (linear CKA)")
            panel.set_ylabel("measured alignment")
        save(figure, metrics, directory, "e3_alignment")
