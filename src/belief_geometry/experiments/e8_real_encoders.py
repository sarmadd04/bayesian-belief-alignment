from __future__ import annotations

from itertools import combinations, product
from pathlib import Path

import numpy as np
import polars as pl
import torch
from pydantic import Field

from belief_geometry.analysis.alignment import linear_cka
from belief_geometry.analysis.bootstrap import (
    compare_interval,
    weighted_correlation,
    weighted_error,
)
from belief_geometry.exact.alignment import belief_overlap, calibrated_prediction
from belief_geometry.experiments.base import (
    Experiment,
    ExperimentConfig,
    Summary,
    TrainingJob,
    rounded,
)
from belief_geometry.plotting import identity_line, panels, save, scatter
from belief_geometry.store import ResultStore
from belief_geometry.world import FloatArray, IntArray

ATTRIBUTES: dict[str, tuple[str, str, str]] = {
    "size": ("small", "medium", "large"),
    "color": ("red", "green", "blue"),
    "shape": ("square", "circle", "triangle"),
    "background": ("black", "gray", "white"),
    "place": ("on the left", "in the middle", "on the right"),
}
COLORS = ((220, 40, 40), (40, 180, 60), (50, 80, 220))
BACKGROUNDS = ((15, 15, 15), (128, 128, 128), (240, 240, 240))
RADII = (22, 38, 54)
PLACES = (60, 112, 164)
IMAGE_SIZE = 224


class RealEncoderConfig(ExperimentConfig):
    seeds: int = 1
    scenes: int = 2000
    vision_model: str = "facebook/dinov2-small"
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    allow_download: bool = Field(default=False, exclude=True)


def subsets() -> list[tuple[int, ...]]:
    indices = range(len(ATTRIBUTES))
    return [s for size in range(1, len(ATTRIBUTES) + 1) for s in combinations(indices, size)]


def draw_scene(values: IntArray, rng: np.random.Generator) -> np.ndarray:
    size, color, shape, background, place = values
    rows, columns = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    jitter = rng.integers(-8, 9, size=2)
    y, x = rows - IMAGE_SIZE // 2 - jitter[0], columns - PLACES[place] - jitter[1]
    radius = RADII[size]
    mask = (
        (np.abs(y) <= radius) & (np.abs(x) <= radius),
        y**2 + x**2 <= radius**2,
        (np.abs(y) <= radius) & (2 * np.abs(x) <= y + radius),
    )[shape]
    image = np.empty((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    image[:] = BACKGROUNDS[background]
    image[mask] = COLORS[color]
    return image


def write_caption(values: IntArray, mentioned: tuple[int, ...]) -> str:
    words = {
        name: options[values[index]]
        for index, (name, options) in enumerate(ATTRIBUTES.items())
        if index in mentioned
    }
    noun = words.get("shape", "object")
    lead = " ".join(words[name] for name in ("size", "color") if name in words)
    caption = f"a {lead} {noun}".replace("  ", " ")
    if "place" in words:
        caption += f" {words['place']}"
    if "background" in words:
        caption += f", {words['background']} background"
    return caption + "."


def caption_beliefs(values: IntArray, mentioned: tuple[int, ...]) -> FloatArray:
    beliefs = np.full((len(values), len(ATTRIBUTES), 3), 1.0 / 3.0)
    for attribute in mentioned:
        beliefs[:, attribute] = np.eye(3)[values[:, attribute]]
    return beliefs.reshape(len(values), -1)


class RealEncoders(Experiment[RealEncoderConfig]):
    name = "E8"
    config_type = RealEncoderConfig

    def jobs(self, config: RealEncoderConfig) -> list[TrainingJob]:
        return []

    def analyze(self, config: RealEncoderConfig, store: ResultStore) -> pl.DataFrame:
        rng = np.random.default_rng(0)
        grid = np.array(list(product(range(3), repeat=len(ATTRIBUTES))))
        values = grid[rng.integers(0, len(grid), size=config.scenes)]
        images = self._encode_images(config, values, rng)
        image_beliefs = caption_beliefs(values, tuple(range(len(ATTRIBUTES))))
        fit = config.scenes // 2
        rows = []
        for mentioned in subsets():
            captions = [write_caption(row, mentioned) for row in values]
            sentences = self._encode_captions(config, captions)
            beliefs = caption_beliefs(values, mentioned)
            rows.append(
                {
                    "mentioned": "+".join(list(ATTRIBUTES)[i] for i in mentioned),
                    "count": len(mentioned),
                    "measured": linear_cka(images[fit:], sentences[fit:]),
                    "parameter_free": belief_overlap(image_beliefs[fit:], beliefs[fit:]),
                    "calibrated": calibrated_prediction(
                        image_beliefs, beliefs, images, sentences, fit
                    ),
                }
            )
        return pl.DataFrame(rows)

    @staticmethod
    @torch.no_grad()
    def _encode_images(
        config: RealEncoderConfig, values: IntArray, rng: np.random.Generator
    ) -> FloatArray:
        from transformers import AutoModel

        local = not config.allow_download
        model = AutoModel.from_pretrained(config.vision_model, local_files_only=local).eval()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        deviation = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        chunks = []
        for start in range(0, len(values), 32):
            scenes = np.stack([draw_scene(row, rng) for row in values[start : start + 32]])
            pixels = torch.from_numpy(scenes).permute(0, 3, 1, 2).float() / 255.0
            output = model(pixel_values=(pixels - mean) / deviation)
            chunks.append(output.last_hidden_state[:, 0].double().numpy())
        return np.concatenate(chunks)

    @staticmethod
    @torch.no_grad()
    def _encode_captions(config: RealEncoderConfig, captions: list[str]) -> FloatArray:
        from transformers import AutoModel, AutoTokenizer

        local = not config.allow_download
        tokenizer = AutoTokenizer.from_pretrained(config.text_model, local_files_only=local)
        model = AutoModel.from_pretrained(config.text_model, local_files_only=local).eval()
        distinct = sorted(set(captions))
        position = {caption: index for index, caption in enumerate(distinct)}
        chunks = []
        for start in range(0, len(distinct), 128):
            tokens = tokenizer(distinct[start : start + 128], return_tensors="pt", padding=True)
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            chunks.append(((hidden * mask).sum(1) / mask.sum(1)).double().numpy())
        embedded = np.concatenate(chunks)
        return np.asarray(embedded[[position[caption] for caption in captions]])

    def summarize(self, metrics: pl.DataFrame) -> Summary:
        measured = metrics["measured"].to_numpy()
        unit = [[np.arange(len(metrics))]]
        summary: Summary = {"caption_subsets": len(metrics)}
        for name in ("parameter_free", "calibrated"):
            values = metrics[name].to_numpy()
            summary[name] = {
                "correlation": rounded(
                    compare_interval(weighted_correlation, values, measured, unit).as_dict()
                ),
                "mean_absolute_error": rounded(
                    compare_interval(weighted_error, values, measured, unit).as_dict()
                ),
            }
        return summary

    def draw(self, metrics: pl.DataFrame, directory: Path) -> None:
        figure, (axes,) = panels(1, 1, 4.8, 4.6)
        identity_line(axes)
        scatter(axes, metrics["parameter_free"], metrics["measured"], 0, "attribute overlap")
        scatter(axes, metrics["calibrated"], metrics["measured"], 1, "calibrated")
        axes.set_xlabel("predicted alignment")
        axes.set_ylabel("measured alignment")
        axes.set_title("DINOv2-small against MiniLM captions")
        axes.legend()
        save(figure, metrics, directory, "e8_real_encoders")
