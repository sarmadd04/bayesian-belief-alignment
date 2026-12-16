from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl

from belief_geometry.analysis.bootstrap import (
    compare_interval,
    weighted_correlation,
    weighted_error,
    weighted_mean,
)
from belief_geometry.analysis.necessity import Removal, remove_beliefs, rival_summaries
from belief_geometry.analysis.pairs import EvaluationCache
from belief_geometry.exact.alignment import belief_overlap, calibrated_prediction
from belief_geometry.experiments.base import (
    Experiment,
    StreamGridConfig,
    Summary,
    TrainingJob,
    rounded,
)
from belief_geometry.experiments.e3_alignment import pair_memberships
from belief_geometry.plotting import SERIES, identity_line, panels, save, scatter
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, load_activations
from belief_geometry.world import FloatArray

RIVALS = {
    "posterior": "exact posterior",
    "fading_average": "fading average",
    "last_three_observations": "last three observations",
    "running_average": "running average",
    "last_observation": "last observation",
}


def persistence(stream: StreamConfig) -> float:
    return float(np.linalg.eigvals(stream.world.factor_transitions()[0]).real.min())


def summaries(stream: StreamConfig, cache: EvaluationCache) -> dict[str, FloatArray]:
    evaluation = cache.get(stream)
    return {
        "posterior": evaluation.beliefs.marginal_features(),
        **rival_summaries(evaluation.symbols, persistence(stream)),
    }


class RemovalExperiment[C: StreamGridConfig](Experiment[C]):
    figure_name: ClassVar[str]

    def jobs(self, config: C) -> list[TrainingJob]:
        return list(config.grid())

    def analyze(self, config: C, store: ResultStore) -> pl.DataFrame:
        cache = EvaluationCache()
        streams = {(str(c.modality), c.setting, c.seed): c for c in config.grid()}
        states = {
            key: load_activations(c, store)[f"step_{c.training.steps}"]
            for key, c in streams.items()
        }
        theories = {key: summaries(c, cache) for key, c in streams.items()}
        rows = []
        for seed in range(config.seeds):
            for first in config.settings:
                for second in config.settings:
                    vision, text = ("vision", first, seed), ("text", second, seed)
                    rows.append(
                        {
                            "vision": first,
                            "text": second,
                            "seed": seed,
                            **self._compare(
                                (theories[vision], theories[text]),
                                (states[vision], states[text]),
                            ),
                        }
                    )
        return pl.DataFrame(rows)

    @staticmethod
    def _compare(
        theories: tuple[dict[str, FloatArray], dict[str, FloatArray]],
        states: tuple[FloatArray, FloatArray],
    ) -> dict[str, float]:
        fit = len(states[0]) // 2
        removal = remove_beliefs((theories[0]["posterior"], theories[1]["posterior"]), states)
        row = asdict(removal)
        for name in RIVALS:
            first, second = theories[0][name], theories[1][name]
            row[f"{name}_free"] = belief_overlap(first[fit:], second[fit:])
            row[f"{name}_calibrated"] = calibrated_prediction(first, second, *states, fit)
        return row

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        measured = metrics["intact"].to_numpy()
        memberships = pair_memberships(metrics)
        summary: Summary = {"pairs": len(metrics), "removal": {}, "theories": {}}
        for name in Removal.__dataclass_fields__:
            values = metrics[name].to_numpy().astype(np.float64)
            summary["removal"][name] = rounded(
                compare_interval(weighted_mean, values, measured, memberships).as_dict()
            )
        for name in RIVALS:
            summary["theories"][name] = {
                f"{kind}_{label}": rounded(
                    compare_interval(
                        statistic, metrics[f"{name}_{kind}"].to_numpy(), measured, memberships
                    ).as_dict()
                )
                for kind in ("free", "calibrated")
                for label, statistic in (
                    ("correlation", weighted_correlation),
                    ("error", weighted_error),
                )
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        figure, axes = panels(1, 2, 9.6, 4.3)
        identity_line(axes[0])
        scatter(
            axes[0], metrics["intact"], metrics["others_removed"], 0, "other directions removed"
        )
        scatter(axes[0], metrics["intact"], metrics["belief_removed"], 1, "belief removed")
        axes[0].set_title("Deleting the belief from both models")
        axes[0].set_xlabel("alignment of the intact models")
        axes[0].set_ylabel("alignment after the removal")
        axes[0].legend(loc="upper left")
        summary = self.summarize(metrics)["theories"]
        places = np.arange(len(RIVALS))
        for slot, (kind, label) in enumerate(
            (("free", "no training needed"), ("calibrated", "with each model's own code"))
        ):
            errors = [summary[name][f"{kind}_error"] for name in RIVALS]
            heights = places + (slot - 0.5) * 0.2
            lows, highs = [e["low"] for e in errors], [e["high"] for e in errors]
            axes[1].hlines(heights, lows, highs, color=SERIES[slot])
            axes[1].plot(
                [e["estimate"] for e in errors], heights, "o", color=SERIES[slot], label=label
            )
        axes[1].set_yticks(places, list(RIVALS.values()))
        axes[1].invert_yaxis()
        axes[1].set_xlim(left=0.0)
        axes[1].set_title("Which summary predicts alignment?")
        axes[1].set_xlabel("mean absolute error, 95% interval")
        axes[1].legend(loc="best")
        save(figure, metrics, directory, self.figure_name)


class Necessity(RemovalExperiment[StreamGridConfig]):
    name = "E9"
    config_type = StreamGridConfig
    figure_name = "e9_necessity"
