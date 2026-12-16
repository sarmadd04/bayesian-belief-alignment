from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, cast

import numpy as np
import torch
import typer

from belief_geometry.analysis.alignment import linear_cka
from belief_geometry.analysis.bootstrap import Interval
from belief_geometry.analysis.pairs import EvaluationCache, score_pair
from belief_geometry.channels import SETTINGS, Modality
from belief_geometry.exact.alignment import belief_overlap
from belief_geometry.exact.filter import StreamObserver
from belief_geometry.experiments.registry import EXPERIMENTS
from belief_geometry.experiments.sweep import (
    available_experiments,
    load_config,
    publish,
    run_experiment,
)
from belief_geometry.explorer.build import write_explorer
from belief_geometry.report import refresh_readme
from belief_geometry.store import ResultStore
from belief_geometry.train import (
    ObjectiveName,
    StreamConfig,
    TrainingConfig,
    ensure_stream,
    load_activations,
)
from belief_geometry.world import STANDARD_WORLD, FloatArray, IntArray

app = typer.Typer(no_args_is_help=True, add_completion=False)

ResultsOption = Annotated[Path, typer.Option(help="Directory that holds every run.")]
ConfigsOption = Annotated[Path, typer.Option(help="Directory of experiment profiles.")]
ProfileOption = Annotated[str, typer.Option(help="smoke, laptop or extended.")]


def _default_workers() -> int:
    return max(1, (os.cpu_count() or 2) // 2)


def _check_setting(name: str) -> str:
    if name not in SETTINGS:
        raise typer.BadParameter(f"choose one of {', '.join(SETTINGS)}")
    return name


def _resample(
    statistic: Callable[[IntArray], float], count: int, replicates: int = 200
) -> Interval:
    rng = np.random.default_rng(0)
    draws = [statistic(rng.integers(0, count, count)) for _ in range(replicates)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return Interval(statistic(np.arange(count)), float(low), float(high), count)


@app.command(help="Train one stream and print its loss next to the exact optimum.")
def train(
    channel: Annotated[str, typer.Option(callback=_check_setting)],
    modality: Annotated[str, typer.Option()] = "vision",
    objective: Annotated[str, typer.Option()] = "likelihood",
    seed: int = 0,
    steps: int = 3000,
    results: ResultsOption = Path("results"),
) -> None:
    config = StreamConfig.model_validate(
        {
            "setting": channel,
            "modality": cast(Modality, modality),
            "objective": cast(ObjectiveName, objective),
            "seed": seed,
            "training": TrainingConfig(steps=steps),
        }
    )
    store = ResultStore(results)
    final = ensure_stream(config, store).row(-1, named=True)
    typer.echo(f"run      {store.directory('streams', config).name}")
    if config.objective == "likelihood":
        typer.echo(f"model    {final['model_loss']:.4f} nats per observation")
        typer.echo(f"optimum  {final['optimal_loss']:.4f}")
        typer.echo(f"blind    {final['blind_loss']:.4f}")
        typer.echo(f"gap      {final['gap']:.4f} ± {1.96 * final['gap_error']:.4f}")
    else:
        typer.echo("this objective has no likelihood, so there is no optimum to compare with")


@app.command(help="Predict the alignment of two streams without training anything.")
def predict(
    vision: Annotated[str, typer.Option(callback=_check_setting)],
    text: Annotated[str, typer.Option(callback=_check_setting)],
    trajectories: int = 4000,
    steps: int = 24,
) -> None:
    states = STANDARD_WORLD.sample(np.random.default_rng(0), trajectories, steps)
    features = []
    for seed, name in enumerate((vision, text), start=1):
        channel = SETTINGS[name]
        symbols = channel.observe(np.random.default_rng(seed), states)
        features.append(
            StreamObserver(STANDARD_WORLD, channel).beliefs(symbols).marginal_features()
        )
    first, second = features
    interval = _resample(lambda rows: belief_overlap(first[rows], second[rows]), trajectories)
    typer.echo(
        f"predicted alignment {interval.estimate:.4f} [{interval.low:.4f}, {interval.high:.4f}]"
    )


def _find_stream(run: str, store: ResultStore) -> StreamConfig:
    matches = sorted((store.root / "streams").glob(f"{run}*/config.json"))
    if len(matches) != 1:
        raise typer.BadParameter(f"{run!r} matches {len(matches)} completed runs")
    return StreamConfig.model_validate_json(matches[0].read_text())


@app.command(help="Compare measured, parameter-free and calibrated alignment of two trained runs.")
def align(first: str, second: str, results: ResultsOption = Path("results")) -> None:
    store = ResultStore(results)
    configs = [_find_stream(run, store) for run in (first, second)]
    if configs[0].world != configs[1].world:
        raise typer.BadParameter("the two runs live in different worlds")
    cache = EvaluationCache()
    beliefs = [cache.get(config).beliefs for config in configs]
    states: list[FloatArray] = [
        load_activations(config, store)[f"step_{config.training.steps}"] for config in configs
    ]
    scores = score_pair(beliefs[0], beliefs[1], states[0], states[1])
    fit = len(states[0]) // 2
    marginals = [belief.marginal_features()[fit:] for belief in beliefs]
    held = [state[fit:] for state in states]
    measured = _resample(lambda rows: linear_cka(held[0][rows], held[1][rows]), fit)
    free = _resample(lambda rows: belief_overlap(marginals[0][rows], marginals[1][rows]), fit)
    typer.echo(f"measured        {measured.estimate:.4f} [{measured.low:.4f}, {measured.high:.4f}]")
    typer.echo(f"parameter-free  {free.estimate:.4f} [{free.low:.4f}, {free.high:.4f}]")
    typer.echo(f"calibrated      {scores.calibrated:.4f}")


@app.command(help="Run experiments, skipping everything that already finished.")
def sweep(
    experiments: Annotated[list[str] | None, typer.Argument()] = None,
    profile: ProfileOption = "laptop",
    workers: Annotated[int, typer.Option(min=1)] = _default_workers(),
    allow_download: Annotated[bool, typer.Option(help="Let E8 fetch its encoders.")] = False,
    results: ResultsOption = Path("results"),
    configs: ConfigsOption = Path("configs"),
) -> None:
    torch.set_num_threads(workers)
    store = ResultStore(results)
    names = experiments or [
        name for name in available_experiments(profile, configs) if name != "E8" or allow_download
    ]
    for name in names:
        experiment = EXPERIMENTS[name.upper()]
        overrides = {"allow_download": True} if name == "E8" and allow_download else {}
        config = load_config(experiment, profile, configs, **overrides)
        typer.echo(f"{name}: started")
        publish(
            experiment,
            run_experiment(experiment, config, store, workers, typer.echo),
            profile,
            store,
        )
        typer.echo(f"{name}: finished")


@app.command(help="Redraw every figure and summary from stored results.")
def figures(
    profile: ProfileOption = "laptop",
    results: ResultsOption = Path("results"),
    configs: ConfigsOption = Path("configs"),
) -> None:
    store = ResultStore(results)
    for name in available_experiments(profile, configs):
        experiment = EXPERIMENTS[name]
        config = load_config(experiment, profile, configs)
        if store.completed(name, config):
            publish(experiment, store.metrics(name, config), profile, store)
            typer.echo(f"{name}: redrawn")
        else:
            typer.echo(f"{name}: no completed run")


@app.command(help="Write the self-contained explorer page.")
def explore(
    profile: ProfileOption = "laptop",
    output: Path = Path("results/explorer.html"),
    results: ResultsOption = Path("results"),
    configs: ConfigsOption = Path("configs"),
) -> None:
    write_explorer(output, ResultStore(results), profile, configs)
    typer.echo(f"wrote {output}")


@app.command(help="Refresh the README numbers from results/summary.json.")
def readme(path: Path = Path("README.md"), results: ResultsOption = Path("results")) -> None:
    refresh_readme(path, results / "summary.json")


if __name__ == "__main__":
    app()
