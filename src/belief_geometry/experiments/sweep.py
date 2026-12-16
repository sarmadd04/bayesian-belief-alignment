from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import polars as pl
import torch
import yaml

from belief_geometry.experiments.base import Experiment, ExperimentConfig, TrainingJob
from belief_geometry.experiments.registry import EXPERIMENTS
from belief_geometry.fused import FusionConfig, ensure_fusion
from belief_geometry.store import ResultStore
from belief_geometry.train import ensure_stream

Announce = Callable[[str], None]


def load_config(
    experiment: Experiment[Any], profile: str, configs: Path, **overrides: object
) -> ExperimentConfig:
    path = configs / profile / f"{experiment.name.lower()}.yaml"
    raw = yaml.safe_load(path.read_text()) or {}
    return experiment.config_type.model_validate({**raw, **overrides})


def available_experiments(profile: str, configs: Path) -> list[str]:
    return [name for name in EXPERIMENTS if (configs / profile / f"{name.lower()}.yaml").exists()]


def _collection(job: TrainingJob) -> str:
    return "fusion" if isinstance(job, FusionConfig) else "streams"


def _run_job(job: TrainingJob, root: Path) -> str | None:
    torch.set_num_threads(1)
    store = ResultStore(root)
    try:
        if isinstance(job, FusionConfig):
            ensure_fusion(job, store)
        else:
            ensure_stream(job, store)
    except (RuntimeError, ArithmeticError, ValueError) as error:
        reason = f"{type(error).__name__}: {error}"
        store.record_failure(_collection(job), job, reason)
        return reason
    store.clear_failure(_collection(job), job)
    return None


def train_all(
    jobs: list[TrainingJob], store: ResultStore, workers: int, announce: Announce
) -> None:
    for collection in ("streams", "fusion"):
        stage = [job for job in jobs if _collection(job) == collection]
        _train_stage(stage, store, workers, announce)


def _train_stage(
    jobs: list[TrainingJob], store: ResultStore, workers: int, announce: Announce
) -> None:
    pending = {
        store.directory(_collection(job), job): job
        for job in jobs
        if not store.completed(_collection(job), job)
    }
    if not pending:
        return
    os.environ["OMP_NUM_THREADS"] = "1"
    started = time.perf_counter()
    announce(f"training {len(pending)} models with {workers} workers")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = {pool.submit(_run_job, job, store.root): job for job in pending.values()}
        for done, future in enumerate(as_completed(futures), start=1):
            outcome = future.result() or "done"
            elapsed = (time.perf_counter() - started) / 60
            label = futures[future].label
            announce(f"[{done}/{len(pending)}] {label}: {outcome} ({elapsed:.1f} min)")


def run_experiment(
    experiment: Experiment[Any],
    config: ExperimentConfig,
    store: ResultStore,
    workers: int,
    announce: Announce,
) -> pl.DataFrame:
    if not store.completed(experiment.name, config):
        train_all(experiment.jobs(config), store, workers, announce)
        with store.recording(experiment.name, config) as writer:
            metrics = experiment.analyze(config, store)
            metrics.write_parquet(writer.path / "metrics.parquet")
            writer.log(f"{experiment.name}: {len(metrics)} rows")
    return store.metrics(experiment.name, config)


def publish(
    experiment: Experiment[Any], metrics: pl.DataFrame, profile: str, store: ResultStore
) -> None:
    experiment.draw(metrics, store.root / "figures" / profile)
    path = store.root / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    summary.setdefault(profile, {})[experiment.name] = experiment.summarize(metrics)
    path.write_text(json.dumps(summary, indent=2) + "\n")
