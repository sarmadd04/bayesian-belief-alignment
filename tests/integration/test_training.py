from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from typer.testing import CliRunner

from belief_geometry.cli import app
from belief_geometry.data import Split, StreamSource
from belief_geometry.exact.alignment import belief_overlap
from belief_geometry.exact.filter import StreamObserver
from belief_geometry.fused import FusionConfig, ensure_fusion, load_accounts
from belief_geometry.models.fusion import FUSION_MODELS, FusionKind
from belief_geometry.models.temporal import Architecture
from belief_geometry.render.vision import FrameRenderer
from belief_geometry.store import ResultStore
from belief_geometry.train import (
    LeakageError,
    StreamConfig,
    TrainingConfig,
    build_learner,
    ensure_stream,
    forbid_leakage,
    make_source,
)
from belief_geometry.world import STANDARD_WORLD, WorldSpec

SHORT = TrainingConfig(
    steps=200, batch=32, horizon=8, evaluation_trajectories=400, monitor_trajectories=100
)
CPU = torch.device("cpu")


@pytest.fixture
def store(tmp_path: Path) -> ResultStore:
    torch.set_num_threads(1)
    return ResultStore(tmp_path)


@pytest.mark.parametrize("modality", ["vision", "text"])
@pytest.mark.parametrize("objective", ["likelihood", "contrastive", "jepa"])
def test_every_objective_trains(modality: str, objective: str, store: ResultStore) -> None:
    config = StreamConfig(setting="S3", modality=modality, objective=objective, training=SHORT)
    history = ensure_stream(config, store)
    assert history["step"][-1] == 200
    assert np.isfinite(history["training_loss"][-1])
    if objective == "likelihood":
        assert history["gap"][-1] < history["gap"][0]
    again = ensure_stream(config, store)
    assert again.equals(history, null_equal=True)


def test_recurrent_streams_train(store: ResultStore) -> None:
    config = StreamConfig(
        setting="S5", modality="text", architecture=Architecture(recurrent=True), training=SHORT
    )
    assert ensure_stream(config, store)["gap"][-1] < 0.2


@pytest.mark.parametrize("kind", ["early", "late", "cross"])
def test_every_fusion_trains_and_accounts_for_its_gap(kind: FusionKind, store: ResultStore) -> None:
    config = FusionConfig(
        world="unique", kind=kind, training=SHORT, accounting_contexts=16, accounting_step=5
    )
    history = ensure_fusion(config, store)
    assert history["gap"][-1] < history["gap"][0]
    accounts = load_accounts(config, store).filter(pl.col("step") == 200)
    assert {"unique to image", "unique to text"} <= set(accounts["role"])


@pytest.mark.parametrize("kind", ["early", "late", "cross"])
def test_fusion_models_cannot_see_the_future(kind: FusionKind) -> None:
    torch.manual_seed(0)
    model = FUSION_MODELS[kind](32, 3, 6, 4, 9).eval()
    frames = torch.randn(2, 6, 3, 20, 20)
    tokens = torch.randint(2, 20, (2, 6, 4))
    reference = model(frames, tokens)
    for step in range(6):
        later_frames = frames.clone()
        later_frames[:, step:] = torch.randn_like(frames[:, step:])
        changed = model(later_frames, tokens)
        torch.testing.assert_close(
            changed.image_scores[:, : step + 1], reference.image_scores[:, : step + 1]
        )
        torch.testing.assert_close(
            changed.word_scores[:, : step + 1], reference.word_scores[:, : step + 1]
        )
        later_tokens = tokens.clone()
        later_tokens[:, step, 2:] = (tokens[:, step, 2:] + 1) % 20
        later_tokens[:, step + 1 :] = 3
        changed = model(frames, later_tokens)
        torch.testing.assert_close(
            changed.word_scores[:, step, :3], reference.word_scores[:, step, :3]
        )
        torch.testing.assert_close(changed.image_scores[:, :step], reference.image_scores[:, :step])


@pytest.mark.parametrize("modality", ["vision", "text"])
def test_same_seed_gives_the_same_loss(modality: str, tmp_path: Path) -> None:
    torch.set_num_threads(1)
    short = SHORT.model_copy(update={"steps": 40})
    config = StreamConfig(setting="S1", modality=modality, training=short)
    runs = [ensure_stream(config, ResultStore(tmp_path / str(i))) for i in range(2)]
    assert abs(runs[0]["model_loss"][-1] - runs[1]["model_loss"][-1]) < 1e-6


def test_unpredictable_streams_cannot_be_beaten(store: ResultStore) -> None:
    memoryless = WorldSpec(stay=(1 / 3, 1 / 3, 1 / 3))
    config = StreamConfig(setting="S3", modality="vision", world=memoryless, training=SHORT)
    final = ensure_stream(config, store).row(-1, named=True)
    assert final["optimal_loss"] == pytest.approx(final["blind_loss"], abs=1e-12)
    assert final["model_loss"] > final["blind_loss"] - 4 * final["gap_error"]


def test_leakage_stops_the_run() -> None:
    with pytest.raises(LeakageError):
        forbid_leakage(-0.05, 0.001, "suspicious")
    forbid_leakage(-0.001, 0.001, "noise")


def test_untrained_networks_break_the_prediction() -> None:
    config = StreamConfig(setting="S5", modality="vision", training=SHORT)
    other = StreamConfig(setting="S5", modality="text", training=SHORT)
    from belief_geometry.analysis.alignment import linear_cka

    states, beliefs = [], []
    for item in (config, other):
        source = make_source(item, CPU)
        learner = build_learner(item, source)
        batch = source.batch(Split.EVALUATE, 0, 0, 800)
        with torch.no_grad():
            final = learner.step_states(learner.trace(batch.inputs))[-1][:, -1]
        states.append(final.double().numpy())
        observer = StreamObserver(STANDARD_WORLD, source.channel)
        beliefs.append(observer.beliefs(batch.symbols).marginal_features())
    assert belief_overlap(*beliefs) - linear_cka(*states) > 0.3


def test_both_modalities_share_the_hidden_trajectories() -> None:
    from belief_geometry.channels import SETTINGS

    batches = [
        StreamSource(STANDARD_WORLD, SETTINGS["S1"], m, "standard", 8, CPU).batch(
            Split.EVALUATE, 0, 0, 50
        )
        for m in ("vision", "text")
    ]
    np.testing.assert_array_equal(batches[0].states, batches[1].states)
    assert (batches[0].symbols != batches[1].symbols).any()


def test_rendering_is_reproducible() -> None:
    symbols = np.random.default_rng(0).integers(0, 4, size=(5, 2, 3))
    frames = [FrameRenderer().render(symbols, torch.Generator().manual_seed(3)) for _ in range(2)]
    torch.testing.assert_close(frames[0], frames[1], rtol=0, atol=0)
    assert frames[0].shape == (5, 2, 3, 20, 20)


def test_predict_command_needs_no_training() -> None:
    result = CliRunner().invoke(
        app, ["predict", "--vision", "S3", "--text", "S4", "--trajectories", "500"]
    )
    assert result.exit_code == 0
    assert "predicted alignment" in result.output
