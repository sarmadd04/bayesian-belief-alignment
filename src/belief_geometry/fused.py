from __future__ import annotations

import math
import time

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

from belief_geometry.channels import FACTOR_ROLES, FUSION_WORLDS, FusionSpec
from belief_geometry.data import FusionBatch, FusionSource, Split
from belief_geometry.exact.filter import FusionObserver
from belief_geometry.exact.information import account_for_gap, captured_fraction
from belief_geometry.exact.loss import TokenOracle, kl_divergence, realized_loss
from belief_geometry.models.fusion import FUSION_MODELS, INTACT, Ablation, FusionKind, FusionModel
from belief_geometry.objectives.likelihood import cross_entropy
from belief_geometry.store import ResultStore, RunWriter
from belief_geometry.train import (
    TrainingConfig,
    choose_device,
    clustered_error,
    forbid_leakage,
    optimize,
)
from belief_geometry.world import JOINT_STATES, STANDARD_WORLD, FloatArray, WorldSpec


class FusionConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    world: str
    kind: FusionKind
    seed: int = 0
    width: int = 64
    layers: int = 3
    recognition_steps: int = 400
    recognition_batch: int = 32
    recognition_rate: float = 3e-3
    accounting_contexts: int = 128
    accounting_step: int = 12
    training: TrainingConfig = TrainingConfig()

    @property
    def label(self) -> str:
        return f"{self.kind}-{self.world}-seed{self.seed}"

    @property
    def spec(self) -> FusionSpec:
        return FUSION_WORLDS[self.world]


def build_fusion(config: FusionConfig, source: FusionSource) -> FusionModel:
    torch.manual_seed(config.seed)
    model = FUSION_MODELS[config.kind](
        config.width,
        config.layers,
        config.training.horizon,
        source.grammar.sentence_length,
        config.spec.vision.classes,
    )
    return model.to(source.device)


class FusionEvaluator:
    def __init__(
        self, config: FusionConfig, source: FusionSource, world: WorldSpec = STANDARD_WORLD
    ) -> None:
        self.config = config
        self.source = source
        self.observer = FusionObserver(world, config.spec)
        self.oracle = TokenOracle(source.grammar)

    def optimal_losses(self, batch: FusionBatch) -> tuple[FloatArray, FloatArray]:
        beliefs = self.observer.beliefs(batch.image, batch.sentence)
        sentences = self.observer.sentence_distribution(beliefs.before_text[:, 1:])
        images = self.observer.image_distribution(beliefs.after_text[:, 1:], batch.sentence[:, 1:])
        text = self.oracle.token_losses(sentences[:, :, None, :], batch.sentence_ids[:, 1:, None])
        return (
            text.sum(axis=-1)[..., 0],
            realized_loss(images, batch.image_classes[:, 1:]),
        )

    def blind_losses(self, batch: FusionBatch) -> tuple[FloatArray, FloatArray]:
        uniform = np.full((*batch.image_classes.shape, JOINT_STATES), 1.0 / JOINT_STATES)
        sentences = self.observer.sentence_distribution(uniform)
        images = self.observer.image_distribution(self._text_only(batch), batch.sentence)
        text = self.oracle.token_losses(sentences[:, :, None, :], batch.sentence_ids[:, :, None])
        return (
            text.sum(axis=-1)[:, 1:, 0],
            realized_loss(images, batch.image_classes)[:, 1:],
        )

    def _text_only(self, batch: FusionBatch) -> FloatArray:
        count, steps = batch.image_classes.shape
        single = self.observer.beliefs(
            batch.image.reshape(count * steps, 1, -1), batch.sentence.reshape(count * steps, 1, -1)
        )
        return single.after_text.reshape(count, steps, JOINT_STATES)

    @torch.no_grad()
    def model_losses(
        self, model: FusionModel, batch: FusionBatch, ablation: Ablation = INTACT
    ) -> tuple[FloatArray, FloatArray]:
        output = model(batch.frames, batch.tokens, ablation)
        words = output.word_scores.double().log_softmax(dim=-1)
        images = output.image_scores.double().log_softmax(dim=-1)
        classes = torch.from_numpy(batch.image_classes).to(images.device)
        text_loss = -words.gather(-1, batch.tokens.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        image_loss = -images.gather(-1, classes.unsqueeze(-1)).squeeze(-1)
        return text_loss[:, 1:].cpu().numpy(), image_loss[:, 1:].cpu().numpy()

    def measure(
        self,
        model: FusionModel,
        batches: list[FusionBatch],
        ablation: Ablation = INTACT,
        guard: bool = True,
    ) -> dict[str, float]:
        parts: dict[str, list[FloatArray]] = {}
        for batch in batches:
            for name, losses in (
                ("optimal", self.optimal_losses(batch)),
                ("blind", self.blind_losses(batch)),
                ("model", self.model_losses(model, batch, ablation)),
            ):
                for kind, loss in zip(("text", "image"), losses, strict=True):
                    parts.setdefault(f"{kind}_{name}", []).append(loss.mean(axis=1))
        columns = {name: np.concatenate(chunks) for name, chunks in parts.items()}
        result = {name: float(values.mean()) for name, values in columns.items()}
        total = {
            name: columns[f"text_{name}"] + columns[f"image_{name}"]
            for name in ("optimal", "blind", "model")
        }
        gap = total["model"] - total["optimal"]
        result["gap"] = float(gap.mean())
        result["gap_error"] = clustered_error(gap)
        result["captured"] = captured_fraction(
            float(total["blind"].mean()),
            float(total["model"].mean()),
            float(total["optimal"].mean()),
        )
        if guard:
            forbid_leakage(result["gap"], result["gap_error"], self.config.label)
        return result

    @torch.no_grad()
    def image_distribution(
        self, model: FusionModel, batch: FusionBatch, ablation: Ablation = INTACT
    ) -> FloatArray:
        scores = model(batch.frames, batch.tokens, ablation).image_scores
        return np.asarray(scores.double().softmax(dim=-1).cpu().numpy())

    @torch.no_grad()
    def sentence_distribution(
        self, model: FusionModel, batch: FusionBatch, step: int
    ) -> FloatArray:
        grammar = self.source.grammar
        table = grammar.token_table
        count, length = len(batch.states), grammar.sentence_length
        log_probability = np.zeros((count, len(table)))
        for depth in range(length):
            prefixes, rows = np.unique(table[:, :depth], axis=0, return_inverse=True)
            scores = np.empty((count, len(prefixes), model.word_head.out_features))
            for index, prefix in enumerate(prefixes):
                tokens = batch.tokens.clone()
                tokens[:, step, :depth] = torch.from_numpy(prefix).to(tokens.device)
                words = model(batch.frames, tokens).word_scores[:, step, depth]
                scores[:, index] = words.double().log_softmax(dim=-1).cpu().numpy()
            log_probability += scores[:, rows.reshape(-1), table[:, depth]]
        return np.asarray(np.exp(log_probability))

    def account(self, model: FusionModel, batch: FusionBatch) -> list[dict[str, float | str]]:
        step = self.config.accounting_step
        beliefs = self.observer.beliefs(batch.image, batch.sentence)
        spec = self.config.spec
        roles = FACTOR_ROLES[self.config.world]
        uniform = np.full((len(batch.states), JOINT_STATES), 1.0 / JOINT_STATES)
        rows: list[dict[str, float | str]] = []

        exact_image = self.observer.image_distribution(
            beliefs.after_text[:, step], batch.sentence[:, step]
        )
        blind_image = self.observer.image_distribution(
            self._text_only(batch)[:, step], batch.sentence[:, step]
        )
        model_image = self.image_distribution(model, batch)[:, step]
        available = account_for_gap(spec.vision, exact_image, blind_image)
        left = account_for_gap(spec.vision, exact_image, model_image)
        for factor in spec.vision.shown:
            rows.append(
                _account_row(
                    "image", roles[factor], available.factors[factor], left.factors[factor]
                )
            )
        rows.append(_account_row("image", "interaction", 0.0, left.interaction))

        exact_text = self.observer.sentence_distribution(beliefs.before_text[:, step])
        blind_text = self.observer.sentence_distribution(uniform)
        sentences = self.sentence_distribution(model, batch, step)
        classes = self.source.grammar.sentence_classes
        model_text = np.stack(
            [sentences[:, classes == c].sum(axis=1) for c in range(spec.text.classes)], axis=1
        )
        normalized = model_text / model_text.sum(axis=1, keepdims=True)
        exact_sentences = exact_text[:, classes] * self.source.grammar.sentence_probabilities
        wording = float(kl_divergence(exact_sentences, sentences).mean()) - float(
            kl_divergence(exact_text, normalized).mean()
        )
        available = account_for_gap(spec.text, exact_text, blind_text)
        left = account_for_gap(spec.text, exact_text, normalized)
        for factor in spec.text.shown:
            role = "key" if factor in spec.scrambled else roles[factor]
            rows.append(_account_row("text", role, available.factors[factor], left.factors[factor]))
        rows.append(_account_row("text", "interaction", 0.0, left.interaction))
        rows.append(_account_row("text", "wording", 0.0, wording))
        return rows


def _account_row(
    prediction: str, role: str, available: float, left: float
) -> dict[str, float | str]:
    captured = 1.0 - left / available if available > 1e-6 else math.nan
    return {
        "prediction": prediction,
        "role": role,
        "available": available,
        "left": left,
        "captured_share": captured,
    }


def make_fusion_source(config: FusionConfig, world: WorldSpec = STANDARD_WORLD) -> FusionSource:
    return FusionSource(world, config.spec, config.training.horizon, choose_device())


def evaluation_batches(
    source: FusionSource, split: Split, total: int, chunk: int = 250
) -> list[FusionBatch]:
    starts = range(0, total, chunk)
    return [
        source.batch(split, 0, index, min(chunk, total - start))
        for index, start in enumerate(starts)
    ]


def teach_recognition(model: FusionModel, source: FusionSource, config: FusionConfig) -> None:
    readout = nn.Linear(config.width, config.spec.vision.classes).to(source.device)
    optimizer = torch.optim.AdamW(
        [*model.frames.parameters(), *readout.parameters()], lr=config.recognition_rate
    )
    for step in range(config.recognition_steps):
        batch = source.batch(
            Split.TRAIN, config.seed, config.training.steps + step, config.recognition_batch
        )
        classes = torch.from_numpy(batch.image_classes).to(source.device)
        optimizer.zero_grad(set_to_none=True)
        cross_entropy(readout(model.frames(batch.frames)), classes).backward()
        optimizer.step()
    sample = source.batch(Split.TRAIN, config.seed, 0, config.training.batch)
    model.standardize(sample.frames)
    model.frames.requires_grad_(False)


def train_fusion(config: FusionConfig, writer: RunWriter) -> pl.DataFrame:
    source = make_fusion_source(config)
    model = build_fusion(config, source)
    teach_recognition(model, source, config)
    evaluator = FusionEvaluator(config, source)
    started = time.perf_counter()
    rows: list[dict[str, float | int]] = []
    accounts: list[dict[str, float | int | str]] = []
    monitor = evaluation_batches(source, Split.MONITOR, config.training.monitor_trajectories)
    contexts = source.batch(Split.MONITOR, 1, 0, config.accounting_contexts)

    def loss_at(step: int) -> torch.Tensor:
        batch = source.batch(Split.TRAIN, config.seed, step, config.training.batch)
        output = model(batch.frames, batch.tokens)
        classes = torch.from_numpy(batch.image_classes).to(source.device)
        words = cross_entropy(output.word_scores, batch.tokens) * source.grammar.sentence_length
        return words + cross_entropy(output.image_scores, classes)

    def observe(step: int, training_loss: float) -> None:
        final = step == config.training.steps
        batches = (
            evaluation_batches(source, Split.EVALUATE, config.training.evaluation_trajectories)
            if final
            else monitor
        )
        row = {"step": step, "training_loss": training_loss, **evaluator.measure(model, batches)}
        row["seconds"] = time.perf_counter() - started
        rows.append(row)
        accounts.extend({"step": step, **line} for line in evaluator.account(model, contexts))
        writer.log(" ".join(f"{key}={value}" for key, value in row.items()))

    optimize(model, config.training, loss_at, observe)
    torch.save(model.state_dict(), writer.path / "model.pt")
    pl.DataFrame(accounts).write_parquet(writer.path / "accounts.parquet")
    metrics = pl.DataFrame(rows)
    metrics.write_parquet(writer.path / "metrics.parquet")
    return metrics


def ensure_fusion(config: FusionConfig, store: ResultStore) -> pl.DataFrame:
    if not store.completed("fusion", config):
        with store.recording("fusion", config) as writer:
            return train_fusion(config, writer)
    return store.metrics("fusion", config)


def load_accounts(config: FusionConfig, store: ResultStore) -> pl.DataFrame:
    return pl.read_parquet(store.directory("fusion", config) / "accounts.parquet")


def load_fusion(config: FusionConfig, store: ResultStore) -> tuple[FusionModel, FusionSource]:
    source = make_fusion_source(config)
    model = build_fusion(config, source)
    path = store.directory("fusion", config) / "model.pt"
    model.load_state_dict(torch.load(path, map_location=source.device, weights_only=True))
    return model, source
