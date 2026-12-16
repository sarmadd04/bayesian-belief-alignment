from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Literal

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from belief_geometry.channels import SETTINGS, Modality
from belief_geometry.data import NuisanceLevel, Split, StreamBatch, StreamSource
from belief_geometry.exact.filter import StreamObserver
from belief_geometry.exact.loss import TokenOracle, kl_divergence, realized_loss
from belief_geometry.models.layers import Trace
from belief_geometry.models.temporal import Architecture
from belief_geometry.models.text import SentenceEncoder, TextStream, with_start
from belief_geometry.models.vision import VisionStream
from belief_geometry.objectives.contrastive import ContrastiveHead
from belief_geometry.objectives.jepa import JepaHead
from belief_geometry.objectives.likelihood import NextSymbolHead, cross_entropy
from belief_geometry.render.text import VOCABULARY
from belief_geometry.store import ResultStore, RunWriter
from belief_geometry.world import STANDARD_WORLD, FloatArray, WorldSpec

ObjectiveName = Literal["likelihood", "contrastive", "jepa"]


class LeakageError(RuntimeError):
    pass


class TrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    steps: int = 3000
    batch: int = 128
    learning_rate: float = 3e-3
    weight_decay: float = 1e-3
    warmup: int = 100
    horizon: int = 24
    evaluation_trajectories: int = 4000
    monitor_trajectories: int = 500


class StreamConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    setting: str
    modality: Modality
    seed: int = 0
    objective: ObjectiveName = "likelihood"
    world: WorldSpec = STANDARD_WORLD
    architecture: Architecture = Architecture()
    nuisance: NuisanceLevel = "standard"
    training: TrainingConfig = TrainingConfig()

    @property
    def label(self) -> str:
        return f"{self.modality}-{self.setting}-{self.objective}-seed{self.seed}"


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def logarithmic_steps(total: int) -> list[int]:
    marks = {0, total}
    scale = 10
    while scale < total:
        marks.update(step for step in (scale, 3 * scale) if step < total)
        scale *= 10
    return sorted(marks)


class StreamLearner(nn.Module):
    def __init__(self, config: StreamConfig, sentence_length: int) -> None:
        super().__init__()
        architecture, horizon = config.architecture, config.training.horizon
        self.objective = config.objective
        self.vision: VisionStream | None = None
        self.text: TextStream | None = None
        self.sentences: SentenceEncoder | None = None
        if config.modality == "vision":
            self.vision = VisionStream(architecture, horizon)
            width = self.vision.width
            classes = SETTINGS[config.setting].classes
        else:
            self.text = TextStream(architecture, horizon, sentence_length)
            width = self.text.width
            classes = len(VOCABULARY)
            if config.objective != "likelihood":
                self.sentences = SentenceEncoder(architecture.width)
        self.head: nn.Module
        if config.objective == "likelihood":
            self.head = NextSymbolHead(width, classes)
        elif config.objective == "contrastive":
            self.head = ContrastiveHead(width, architecture.width)
        else:
            self.head = JepaHead(width, architecture.width)

    def trace(self, inputs: Tensor) -> Trace:
        if self.vision is not None:
            return self.vision(inputs)
        assert self.text is not None
        return self.text(with_start(inputs))

    def step_states(self, trace: Trace) -> list[Tensor]:
        if self.text is None:
            return trace.every_layer()
        return [self.text.at_stops(layer) for layer in trace.every_layer()]

    def loss(self, batch: StreamBatch, generator: torch.Generator) -> Tensor:
        if self.objective == "likelihood":
            return self._likelihood(batch)
        if self.vision is not None:
            embeddings = self.vision.encoder(batch.inputs)
            states = self.vision.temporal(embeddings).output
        else:
            assert self.sentences is not None
            embeddings = self.sentences(batch.inputs)
            states = self.step_states(self.trace(batch.inputs))[-1]
        if self.objective == "contrastive":
            return self.head(states, embeddings)
        return self.head(states, embeddings, generator)

    def _likelihood(self, batch: StreamBatch) -> Tensor:
        states = self.trace(batch.inputs).output[:, :-1]
        if self.vision is not None:
            targets = torch.from_numpy(batch.classes[:, 1:]).to(states.device)
        else:
            targets = batch.inputs.flatten(1)
        return cross_entropy(self.head(states), targets)

    def observation_losses(self, batch: StreamBatch, trace: Trace) -> Tensor:
        log_probabilities = self.head(trace.output[:, :-1]).double().log_softmax(dim=-1)
        if self.vision is not None:
            targets = torch.from_numpy(batch.classes[:, 1:]).to(trace.output.device)
            return -log_probabilities.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        assert self.text is not None
        tokens = batch.inputs.flatten(1)
        losses = -log_probabilities.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return losses.unflatten(1, (-1, self.text.sentence_length)).sum(dim=-1)[:, 1:]


def optimize(
    model: nn.Module,
    config: TrainingConfig,
    loss_at: Callable[[int], Tensor],
    observe: Callable[[int, float], None],
) -> None:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    warmup = min(config.warmup, max(1, config.steps // 10))

    def schedule(step: int) -> float:
        rise = min(1.0, (step + 1) / warmup)
        return rise * 0.5 * (1.0 + math.cos(math.pi * step / config.steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    marks = set(logarithmic_steps(config.steps))
    observe(0, float("nan"))
    for step in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_at(step)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss became {loss.item()} at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step + 1 in marks:
            observe(step + 1, loss.item())


def clustered_error(per_trajectory: FloatArray) -> float:
    return float(per_trajectory.std(ddof=1) / math.sqrt(len(per_trajectory)))


def forbid_leakage(gap: float, error: float, label: str) -> None:
    if gap < -(4.0 * error + 1e-4):
        raise LeakageError(f"{label} beats the exact optimum by {-gap:.5f} nats")


class StreamEvaluator:
    def __init__(self, config: StreamConfig, source: StreamSource) -> None:
        self.config = config
        self.source = source
        self.observer = StreamObserver(config.world, source.channel)
        self.oracle = TokenOracle(source.grammar)

    def optimal_losses(self, batch: StreamBatch) -> tuple[FloatArray, FloatArray]:
        beliefs = self.observer.beliefs(batch.symbols)
        predicted = self.observer.next_class_distribution(beliefs.joint[:, :-1])
        if batch.sentence_ids is None:
            return realized_loss(predicted, batch.classes[:, 1:]), predicted
        losses = self.oracle.token_losses(predicted[:, :, None, :], batch.sentence_ids[:, 1:, None])
        return losses.sum(axis=-1)[..., 0], predicted

    def blind_loss(self) -> float:
        loss = math.log(self.source.channel.classes)
        if self.config.modality == "text":
            p = self.source.grammar.sentence_probabilities / self.source.channel.classes
            loss = float(-np.sum(p * np.log(p)))
        return loss

    @torch.no_grad()
    def measure(self, learner: StreamLearner, split: Split, total: int) -> dict[str, float | None]:
        gaps, optima, divergences = [], [], []
        for batch in self.source.batches(split, 0, total):
            optimal, predicted = self.optimal_losses(batch)
            trace = learner.trace(batch.inputs)
            model = learner.observation_losses(batch, trace).cpu().numpy()
            gaps.append((model - optimal).mean(axis=1))
            optima.append(optimal.mean(axis=1))
            if learner.vision is not None:
                scores = learner.head(trace.output[:, :-1]).double().softmax(dim=-1)
                divergences.append(kl_divergence(predicted, scores.cpu().numpy()).mean(axis=1))
        gap = np.concatenate(gaps)
        optimum = float(np.concatenate(optima).mean())
        mean_gap, error = float(gap.mean()), clustered_error(gap)
        forbid_leakage(mean_gap, error, self.config.label)
        return {
            "optimal_loss": optimum,
            "model_loss": optimum + mean_gap,
            "blind_loss": self.blind_loss(),
            "gap": mean_gap,
            "gap_error": error,
            "divergence": float(np.concatenate(divergences).mean()) if divergences else None,
        }

    @torch.no_grad()
    def final_activations(self, learner: StreamLearner, total: int) -> list[FloatArray]:
        chunks: list[list[FloatArray]] = []
        for batch in self.source.batches(Split.EVALUATE, 0, total):
            layers = learner.step_states(learner.trace(batch.inputs))
            chunks.append([layer[:, -1].cpu().numpy() for layer in layers])
        return [np.concatenate(layer) for layer in zip(*chunks, strict=True)]


def make_source(config: StreamConfig, device: torch.device) -> StreamSource:
    return StreamSource(
        config.world,
        SETTINGS[config.setting],
        config.modality,
        config.nuisance,
        config.training.horizon,
        device,
    )


def build_learner(config: StreamConfig, source: StreamSource) -> StreamLearner:
    torch.manual_seed(config.seed)
    return StreamLearner(config, source.grammar.sentence_length).to(source.device)


def train_stream(config: StreamConfig, writer: RunWriter) -> pl.DataFrame:
    device = choose_device()
    source = make_source(config, device)
    learner = build_learner(config, source)
    evaluator = StreamEvaluator(config, source)
    generator = torch.Generator(device=device).manual_seed(config.seed + 1)
    started = time.perf_counter()
    rows: list[dict[str, float | int | None]] = []
    history: dict[str, FloatArray] = {}

    def observe(step: int, training_loss: float) -> None:
        row: dict[str, float | int | None] = {"step": step, "training_loss": training_loss}
        if config.objective == "likelihood":
            final = step == config.training.steps
            split = Split.EVALUATE if final else Split.MONITOR
            amount = (
                config.training.evaluation_trajectories
                if final
                else config.training.monitor_trajectories
            )
            row |= evaluator.measure(learner, split, amount)
        row["seconds"] = time.perf_counter() - started
        rows.append(row)
        layers = evaluator.final_activations(learner, config.training.evaluation_trajectories)
        history[f"step_{step}"] = layers[-1]
        if step == config.training.steps:
            history.update({f"layer_{index}": layer for index, layer in enumerate(layers)})
        writer.log(" ".join(f"{key}={value}" for key, value in row.items()))

    optimize(
        learner,
        config.training,
        lambda step: learner.loss(
            source.batch(Split.TRAIN, config.seed, step, config.training.batch), generator
        ),
        observe,
    )
    np.savez(writer.path / "activations.npz", allow_pickle=False, **history)
    torch.save(learner.state_dict(), writer.path / "model.pt")
    metrics = pl.DataFrame(rows, infer_schema_length=None)
    metrics.write_parquet(writer.path / "metrics.parquet")
    return metrics


def ensure_stream(config: StreamConfig, store: ResultStore) -> pl.DataFrame:
    if not store.completed("streams", config):
        with store.recording("streams", config) as writer:
            return train_stream(config, writer)
    return store.metrics("streams", config)


def load_activations(config: StreamConfig, store: ResultStore) -> dict[str, FloatArray]:
    with np.load(store.directory("streams", config) / "activations.npz") as archive:
        return {name: archive[name].astype(np.float64) for name in archive.files}


def load_learner(config: StreamConfig, store: ResultStore) -> tuple[StreamLearner, StreamSource]:
    source = make_source(config, choose_device())
    learner = build_learner(config, source)
    path = store.directory("streams", config) / "model.pt"
    learner.load_state_dict(torch.load(path, map_location=source.device, weights_only=True))
    return learner, source
