from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from belief_geometry.analysis.bootstrap import mean_interval
from belief_geometry.channels import FUSION_WORLDS
from belief_geometry.data import Split
from belief_geometry.exact.filter import FusionObserver
from belief_geometry.exact.loss import kl_divergence
from belief_geometry.experiments.base import (
    Experiment,
    ExperimentConfig,
    Summary,
    TrainingJob,
    rounded,
)
from belief_geometry.fused import (
    FusionConfig,
    FusionEvaluator,
    ensure_fusion,
    evaluation_batches,
    load_accounts,
    load_fusion,
    make_fusion_source,
)
from belief_geometry.models.fusion import Ablation, FusionKind
from belief_geometry.plotting import SERIES, logarithmic_steps_axis, panels, reference, save
from belief_geometry.store import ResultStore
from belief_geometry.world import STANDARD_WORLD, WorldSpec

SHIFTED_WORLDS = {"calmer": WorldSpec(stay=(0.95,) * 3), "restless": WorldSpec(stay=(0.65,) * 3)}
ABLATIONS = {
    "image missing": Ablation(drop_vision=True),
    "text missing": Ablation(drop_text=True),
}


class FusionSweepConfig(ExperimentConfig):
    worlds: tuple[str, ...] = tuple(FUSION_WORLDS)
    kinds: tuple[FusionKind, ...] = ("early", "late", "cross")
    probes: int = 1000
    accounting_contexts: int = 128
    accounting_step: int = 12

    def models(self) -> list[FusionConfig]:
        return [
            FusionConfig(
                world=world,
                kind=kind,
                seed=seed,
                training=self.training,
                accounting_contexts=self.accounting_contexts,
                accounting_step=self.accounting_step,
            )
            for seed in range(self.seeds)
            for world in self.worlds
            for kind in self.kinds
        ]


class Fusion(Experiment[FusionSweepConfig]):
    name = "E6"
    config_type = FusionSweepConfig

    def jobs(self, config: FusionSweepConfig) -> list[TrainingJob]:
        return [*config.models()]

    def analyze(self, config: FusionSweepConfig, store: ResultStore) -> pl.DataFrame:
        rows: list[dict[str, Any]] = []
        for job in config.models():
            identity = {"world": job.world, "kind": job.kind, "seed": job.seed}
            for row in ensure_fusion(job, store).iter_rows(named=True):
                for quantity in ("captured", "gap"):
                    rows.append(
                        {
                            **identity,
                            "step": row["step"],
                            "measure": quantity,
                            "part": "all",
                            "value": row[quantity],
                        }
                    )
            for row in load_accounts(job, store).iter_rows(named=True):
                part = f"{row['prediction']}: {row['role']}"
                for quantity in ("available", "left", "captured_share"):
                    rows.append(
                        {
                            **identity,
                            "step": row["step"],
                            "measure": quantity,
                            "part": part,
                            "value": row[quantity],
                        }
                    )
            final = job.training.steps
            for part, value in self._robustness(job, store, config.probes).items():
                rows.append(
                    {
                        **identity,
                        "step": final,
                        "measure": "robustness",
                        "part": part,
                        "value": value,
                    }
                )
        return pl.DataFrame(rows, infer_schema_length=None)

    @staticmethod
    def _robustness(job: FusionConfig, store: ResultStore, count: int) -> dict[str, float]:
        model, source = load_fusion(job, store)
        evaluator = FusionEvaluator(job, source)
        batches = evaluation_batches(source, Split.SHIFTED, count)
        result = {"intact: gap": evaluator.measure(model, batches)["gap"]}
        for name, ablation in ABLATIONS.items():
            scores = evaluator.measure(model, batches, ablation, guard=False)
            result[f"{name}: gap"] = scores["gap"]
        for name, world in SHIFTED_WORLDS.items():
            shifted = evaluation_batches(make_fusion_source(job, world), Split.SHIFTED, count)
            result[f"{name}: gap to adapted observer"] = FusionEvaluator(
                job, source, world
            ).measure(model, shifted, guard=False)["gap"]
            result[f"{name}: gap to training observer"] = evaluator.measure(
                model, shifted, guard=False
            )["gap"]

        observer = FusionObserver(STANDARD_WORLD, job.spec)
        conflict = source.contradicting(Split.SHIFTED, 1, 0, min(count, 500))
        predicted = evaluator.image_distribution(model, conflict)[:, -1]
        last = conflict.sentence[:, -1]
        both = observer.beliefs(conflict.image, conflict.sentence).after_text[:, -1]
        result["contradiction: distance to joint observer"] = float(
            kl_divergence(observer.image_distribution(both, last), predicted).mean()
        )
        if not job.spec.scrambled:
            image_only, text_only = observer.single_modality_beliefs(
                conflict.image, conflict.sentence
            )
            for name, belief in (
                ("image-only", image_only.prior_joint[:, -1]),
                ("text-only", text_only.joint[:, -1]),
            ):
                distance = kl_divergence(observer.image_distribution(belief, last), predicted)
                result[f"contradiction: distance to {name} observer"] = float(distance.mean())
        return result

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        final = metrics.filter(pl.col("step") == pl.col("step").max())
        summary: Summary = {}
        for (world, kind), group in final.group_by("world", "kind", maintain_order=True):
            captured = group.filter(pl.col("measure") == "captured")["value"].to_numpy()
            shares = group.filter(
                (pl.col("measure") == "captured_share") & pl.col("value").is_not_nan()
            )
            robustness = group.filter(pl.col("measure") == "robustness")
            summary[f"{world}/{kind}"] = {
                "captured": rounded(mean_interval(captured).as_dict()),
                "by_kind": self._means(shares),
                "robustness": self._means(robustness),
            }
        summary["steps_to_half"] = self._steps_to_half(metrics)
        return summary

    @staticmethod
    def _means(group: pl.DataFrame) -> dict[str, float]:
        means = group.group_by("part", maintain_order=True).agg(pl.col("value").mean())
        return {part: round(value, 4) for part, value in means.iter_rows()}

    @staticmethod
    def _steps_to_half(metrics: pl.DataFrame) -> dict[str, float | None]:
        shares = metrics.filter(
            (pl.col("measure") == "captured_share") & pl.col("value").is_not_nan()
        )
        result: dict[str, float | None] = {}
        for (world, kind, part), group in shares.group_by(
            "world", "kind", "part", maintain_order=True
        ):
            curve = group.group_by("step").agg(pl.col("value").mean()).sort("step")
            reached = curve.filter(pl.col("value") >= 0.5)["step"]
            result[f"{world}/{kind}/{part}"] = int(reached[0]) if len(reached) else None
        return result

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        worlds = metrics["world"].unique(maintain_order=True).to_list()
        captured = metrics.filter((pl.col("measure") == "captured") & (pl.col("step") > 0))
        figure, axes = panels(1, len(worlds), 2.9 * len(worlds) + 0.6, 3.2)
        for panel, world in zip(axes, worlds, strict=True):
            for slot, kind in enumerate(("early", "late", "cross")):
                group = captured.filter((pl.col("world") == world) & (pl.col("kind") == kind))
                if not len(group):
                    continue
                curve = group.group_by("step").agg(pl.col("value").mean()).sort("step")
                panel.plot(
                    curve["step"],
                    np.maximum(curve["value"], -0.2),
                    color=SERIES[slot],
                    marker="o",
                    mec="white",
                    label=kind,
                )
            reference(panel, 1.0, "ideal observer")
            logarithmic_steps_axis(panel)
            panel.set_ylim(-0.22, 1.12)
            panel.set_title(world)
            panel.set_xlabel("training step")
        axes[0].set_ylabel("share of available information used")
        axes[0].legend()
        save(figure, metrics, directory, "e6_fusion")
