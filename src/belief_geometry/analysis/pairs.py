from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from belief_geometry.analysis.alignment import debiased_cka, linear_cka, mutual_neighbors
from belief_geometry.channels import SETTINGS
from belief_geometry.data import Split
from belief_geometry.exact.alignment import (
    belief_overlap,
    calibrated_prediction,
    fit_encoding,
    log_belief_features,
)
from belief_geometry.exact.filter import Beliefs, StreamObserver
from belief_geometry.exact.information import stream_information
from belief_geometry.train import StreamConfig, choose_device, make_source
from belief_geometry.world import FloatArray, IntArray


@dataclass(frozen=True)
class PairScores:
    measured: float
    measured_debiased: float
    neighbors: float
    neighbors_shuffled: float
    parameter_free: float
    parameter_free_joint: float
    parameter_free_log: float
    calibrated: float
    calibrated_joint: float
    calibrated_log: float
    vision_explained: float
    text_explained: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class EvaluationSet:
    def __init__(self, config: StreamConfig) -> None:
        source = make_source(config, choose_device())
        total = config.training.evaluation_trajectories
        batches = source.batches(Split.EVALUATE, 0, total)
        self.symbols: IntArray = np.concatenate([batch.symbols for batch in batches])
        self.beliefs: Beliefs = StreamObserver(config.world, SETTINGS[config.setting]).beliefs(
            self.symbols
        )


class EvaluationCache:
    def __init__(self) -> None:
        self._entries: dict[tuple[object, ...], EvaluationSet] = {}

    def get(self, config: StreamConfig) -> EvaluationSet:
        training = config.training
        key = (
            config.world,
            config.setting,
            config.modality,
            training.horizon,
            training.evaluation_trajectories,
        )
        if key not in self._entries:
            self._entries[key] = EvaluationSet(config)
        return self._entries[key]


def score_pair(
    vision: Beliefs, text: Beliefs, vision_states: FloatArray, text_states: FloatArray
) -> PairScores:
    fit = len(vision_states) // 2
    held = slice(fit, None)
    vision_marginals, text_marginals = vision.marginal_features(), text.marginal_features()
    vision_joint, text_joint = vision.joint_features(), text.joint_features()
    vision_logs = log_belief_features(vision.marginals[:, -1])
    text_logs = log_belief_features(text.marginals[:, -1])
    shuffled = np.random.default_rng(0).permutation(len(vision_states) - fit)

    def calibrated(first: FloatArray, second: FloatArray) -> float:
        return calibrated_prediction(first, second, vision_states, text_states, fit)

    return PairScores(
        measured=linear_cka(vision_states[held], text_states[held]),
        measured_debiased=debiased_cka(vision_states[held], text_states[held]),
        neighbors=mutual_neighbors(vision_states[held], text_states[held]),
        neighbors_shuffled=mutual_neighbors(vision_states[held], text_states[held][shuffled]),
        parameter_free=belief_overlap(vision_marginals[held], text_marginals[held]),
        parameter_free_joint=belief_overlap(vision_joint[held], text_joint[held]),
        parameter_free_log=belief_overlap(vision_logs[held], text_logs[held]),
        calibrated=calibrated(vision_marginals, text_marginals),
        calibrated_joint=calibrated(vision_joint, text_joint),
        calibrated_log=calibrated(vision_logs, text_logs),
        vision_explained=fit_encoding(vision_marginals[:fit], vision_states[:fit]).explained,
        text_explained=fit_encoding(text_marginals[:fit], text_states[:fit]).explained,
    )


def shared_factors(vision: str, text: str) -> int:
    return len(set(SETTINGS[vision].shown) & set(SETTINGS[text].shown))


def pair_information(vision: StreamConfig, text: StreamConfig, cache: EvaluationCache) -> float:
    return stream_information(
        vision.world,
        SETTINGS[vision.setting],
        SETTINGS[text.setting],
        cache.get(vision).symbols,
        cache.get(text).symbols,
    )
