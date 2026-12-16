from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from belief_geometry.analysis.probes import fit_linear
from belief_geometry.channels import SETTINGS, Modality
from belief_geometry.data import Split
from belief_geometry.exact.filter import StreamObserver
from belief_geometry.experiments.e3_alignment import Alignment
from belief_geometry.experiments.sweep import load_config
from belief_geometry.render.text import decode
from belief_geometry.store import ResultStore
from belief_geometry.train import StreamConfig, load_learner
from belief_geometry.world import FACTORS, FloatArray

TEMPLATE = Path(__file__).with_name("template.html")
PLACEHOLDER = "/*DATA*/null"


def _round(values: FloatArray) -> Any:
    return np.round(values, 3).tolist()


@torch.no_grad()
def describe_stream(job: StreamConfig, store: ResultStore, trajectories: int) -> dict[str, Any]:
    learner, source = load_learner(job, store)
    observer = StreamObserver(job.world, SETTINGS[job.setting])
    fitting = source.batch(Split.SHIFTED, 7, 0, 600)
    shown = source.batch(Split.SHIFTED, 7, 1, trajectories)
    states = {
        name: learner.step_states(learner.trace(batch.inputs))[-1].double().cpu().numpy()
        for name, batch in (("fit", fitting), ("shown", shown))
    }
    width = states["fit"].shape[-1]
    target = observer.beliefs(fitting.symbols).marginals.reshape(-1, len(FACTORS) * 3)
    probe = fit_linear(states["fit"].reshape(-1, width), target)
    decoded = probe(states["shown"].reshape(-1, width)).reshape(*shown.states.shape, 3)
    entry: dict[str, Any] = {
        "setting": job.setting,
        "modality": job.modality,
        "reliabilities": SETTINGS[job.setting].reliabilities,
        "states": shown.states.tolist(),
        "symbols": shown.symbols.tolist(),
        "exact": _round(observer.beliefs(shown.symbols).marginals),
        "decoded": _round(decoded),
    }
    if job.modality == "vision":
        pixels = (shown.inputs.clamp(0, 1) * 255).byte().permute(0, 1, 3, 4, 2).cpu().numpy()
        entry["frames"] = [base64.b64encode(row.tobytes()).decode() for row in pixels]
    else:
        entry["sentences"] = [
            [decode(sentence) for sentence in row] for row in shown.inputs.cpu().numpy()
        ]
    return entry


def write_explorer(
    output: Path, store: ResultStore, profile: str, configs: Path, trajectories: int = 4
) -> None:
    experiment = Alignment()
    config = load_config(experiment, profile, configs)
    pairs = store.metrics(experiment.name, config)
    modalities: tuple[Modality, ...] = ("vision", "text")
    streams = [
        describe_stream(job, store, trajectories)
        for job in experiment.config_type.model_validate(config.model_dump()).grid()
        if job.seed == 0 and job.modality in modalities
    ]
    columns = ["vision", "text", "seed", "measured", "parameter_free", "calibrated"]
    payload = {
        "streams": streams,
        "pairs": [
            {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
            for row in pairs.select(columns).iter_rows(named=True)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":"))
    output.write_text(TEMPLATE.read_text().replace(PLACEHOLDER, data))
