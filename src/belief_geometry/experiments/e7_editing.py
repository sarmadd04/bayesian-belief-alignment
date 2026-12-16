from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from belief_geometry.analysis.editing import assess_edits, capture_at
from belief_geometry.analysis.probes import LinearMap, fit_linear
from belief_geometry.channels import Modality
from belief_geometry.data import FusionBatch, Split, StreamBatch
from belief_geometry.exact.filter import FusionObserver, StreamObserver, factor_marginals
from belief_geometry.exact.loss import TokenOracle
from belief_geometry.experiments.base import (
    Experiment,
    ExperimentConfig,
    Summary,
    TrainingJob,
)
from belief_geometry.fused import FusionConfig, load_fusion
from belief_geometry.models.fusion import EarlyFusion
from belief_geometry.models.layers import LayerEdit
from belief_geometry.models.text import with_start
from belief_geometry.plotting import SERIES, panels, save
from belief_geometry.render.text import VOCABULARY
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, TrainingConfig, load_learner
from belief_geometry.world import STANDARD_WORLD, FloatArray, IntArray


class EditingConfig(ExperimentConfig):
    seeds: int = 1
    streams: tuple[tuple[str, Modality], ...] = (("S1", "vision"), ("S3", "vision"), ("S1", "text"))
    worlds: tuple[str, ...] = ("redundant", "synergistic", "mixed")
    fit: int = 2000
    edits: int = 500
    accounting_contexts: int = 128
    accounting_step: int = 12
    fusion_training: TrainingConfig | None = None

    def stream_jobs(self) -> list[StreamConfig]:
        return [
            StreamConfig(setting=setting, modality=modality, seed=seed, training=self.training)
            for seed in range(self.seeds)
            for setting, modality in self.streams
        ]

    def fusion_jobs(self) -> list[FusionConfig]:
        return [
            FusionConfig(
                world=world,
                kind="early",
                seed=seed,
                training=self.fusion_training or self.training,
                accounting_contexts=self.accounting_contexts,
                accounting_step=self.accounting_step,
            )
            for seed in range(self.seeds)
            for world in self.worlds
        ]


def choose_donors(rng: np.random.Generator, groups: IntArray) -> IntArray:
    donors = np.empty(len(groups), dtype=np.int64)
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        shuffled = rng.permutation(members)
        donors[shuffled] = np.roll(shuffled, 1)
    return donors


def flat_marginals(joint: FloatArray) -> FloatArray:
    return factor_marginals(joint).reshape(len(joint), -1)


class Editing(Experiment[EditingConfig]):
    name = "E7"
    config_type = EditingConfig

    def jobs(self, config: EditingConfig) -> list[TrainingJob]:
        return [
            *config.stream_jobs(),
            *config.fusion_jobs(),
        ]

    def analyze(self, config: EditingConfig, store: ResultStore) -> pl.DataFrame:
        rows: list[dict[str, Any]] = []
        for stream in config.stream_jobs():
            rows += self._edit_stream(stream, store, config)
        for fusion in config.fusion_jobs():
            rows += self._edit_fusion(fusion, store, config)
        return pl.DataFrame(rows)

    @torch.no_grad()
    def _edit_stream(
        self, job: StreamConfig, store: ResultStore, config: EditingConfig
    ) -> list[dict[str, Any]]:
        learner, source = load_learner(job, store)
        observer = StreamObserver(job.world, source.channel)
        oracle = TokenOracle(source.grammar)

        def run(batch: StreamBatch, edit: LayerEdit | None) -> FloatArray:
            if learner.vision is not None:
                output = learner.vision(batch.inputs, edit).output
            else:
                assert learner.text is not None
                output = learner.text(with_start(batch.inputs), edit).output
            scores = learner.head(output[:, -1]).double().softmax(dim=-1)
            return np.asarray(scores.cpu().numpy())

        fitting = source.batch(Split.SHIFTED, 0, 0, config.fit)
        captured: list[FloatArray] = []
        run(fitting, capture_at(-1, captured))
        known = flat_marginals(observer.beliefs(fitting.symbols).joint[:, -1])
        encodings = [fit_linear(known, layer) for layer in captured]

        batch = source.batch(Split.SHIFTED, 0, 1, config.edits)
        joint = observer.beliefs(batch.symbols).joint[:, -1]
        donors = choose_donors(np.random.default_rng(job.seed), np.zeros(len(joint), np.int64))
        exact = observer.next_class_distribution(joint)
        if learner.text is not None:
            exact = oracle.first_token_distribution(exact, len(VOCABULARY))
        outcomes = assess_edits(
            lambda edit: run(batch, edit),
            -1,
            encodings,
            flat_marginals(joint),
            donors,
            exact,
            exact[donors],
        )
        name = f"{job.modality} {job.setting}"
        return [{"model": name, "fused": False, "seed": job.seed, **asdict(o)} for o in outcomes]

    @torch.no_grad()
    def _edit_fusion(
        self, job: FusionConfig, store: ResultStore, config: EditingConfig
    ) -> list[dict[str, Any]]:
        model, source = load_fusion(job, store)
        assert isinstance(model, EarlyFusion)
        observer = FusionObserver(STANDARD_WORLD, job.spec)
        position = model.stop_index(job.training.horizon - 1)

        def run(batch: FusionBatch, edit: LayerEdit | None) -> FloatArray:
            scores = model(batch.frames, batch.tokens, edit=edit).image_scores[:, -1]
            return np.asarray(scores.double().softmax(dim=-1).cpu().numpy())

        def belief(batch: FusionBatch) -> FloatArray:
            return observer.beliefs(batch.image, batch.sentence).after_text[:, -1]

        fitting = source.batch(Split.SHIFTED, 2, 0, config.fit)
        captured: list[FloatArray] = []
        run(fitting, capture_at(position, captured))
        encodings: list[LinearMap] = [
            fit_linear(flat_marginals(belief(fitting)), layer) for layer in captured
        ]

        batch = source.batch(Split.SHIFTED, 2, 1, config.edits)
        joint, sentence = belief(batch), batch.sentence[:, -1]
        keys = np.zeros(len(joint), dtype=np.int64)
        for factor in job.spec.scrambled:
            keys = keys * 3 + sentence[:, factor]
        donors = choose_donors(np.random.default_rng(job.seed), keys)
        outcomes = assess_edits(
            lambda edit: run(batch, edit),
            position,
            encodings,
            flat_marginals(joint),
            donors,
            observer.image_distribution(joint, sentence),
            observer.image_distribution(joint[donors], sentence),
        )
        name = f"fused {job.world}"
        return [{"model": name, "fused": True, "seed": job.seed, **asdict(o)} for o in outcomes]

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        summary: Summary = {}
        for (model,), group in metrics.group_by("model", maintain_order=True):
            layers = (
                group.group_by("layer")
                .agg(
                    pl.col("unedited", "belief", "random", "transplant", "unchanged_target").mean()
                )
                .sort("layer")
            )
            summary[str(model)] = {
                f"after block {row['layer'] + 1}": {
                    key: round(value, 4) for key, value in row.items() if key != "layer"
                }
                for row in layers.iter_rows(named=True)
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        models = metrics["model"].unique(maintain_order=True).to_list()
        labels = {
            "random": "random push",
            "unedited": "no edit",
            "transplant": "full transplant",
            "belief": "belief edit",
        }
        columns = min(3, len(models))
        rows = int(np.ceil(len(models) / columns))
        figure, axes = panels(rows, columns, 3.0 * columns, 2.6 * rows)
        for panel, model in zip(axes, models, strict=False):
            group = metrics.filter(pl.col("model") == model)
            curves = group.group_by("layer").agg(pl.col(*labels).mean()).sort("layer")
            for slot, (column, label) in enumerate(labels.items()):
                panel.plot(
                    curves["layer"] + 1,
                    curves[column],
                    color=SERIES[slot],
                    marker="o",
                    mec="white",
                    label=label,
                )
            panel.set_xticks((curves["layer"] + 1).to_list())
            panel.set_ylim(0.0, 1.1 * max(curves[name].to_numpy().max() for name in labels))
            panel.set_title(model)
            panel.set_xlabel("edited after block")
        axes[0].set_ylabel("nats from the edited answer")
        axes[0].legend(fontsize=8)
        save(figure, metrics, directory, "e7_editing")
