from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from belief_geometry.channels import ChannelSpec, FusionSpec, emission_matrix
from belief_geometry.world import (
    FACTOR_COUNT,
    JOINT_FACTOR_VALUES,
    JOINT_STATES,
    VALUES,
    FloatArray,
    IntArray,
    WorldSpec,
)


def factor_likelihoods(channel: ChannelSpec, symbols: IntArray) -> FloatArray:
    likelihoods = np.ones((*symbols.shape, VALUES))
    for factor in channel.shown:
        emission = emission_matrix(channel.reliabilities[factor])
        likelihoods[..., factor, :] = emission.T[symbols[..., factor]]
    return likelihoods


def join_factors(per_factor: FloatArray) -> FloatArray:
    joint = np.ones((*per_factor.shape[:-2], JOINT_STATES))
    for factor in range(FACTOR_COUNT):
        joint *= per_factor[..., factor, JOINT_FACTOR_VALUES[:, factor]]
    return joint


def factor_marginals(joint: FloatArray) -> FloatArray:
    cube = joint.reshape(*joint.shape[:-1], *(VALUES,) * FACTOR_COUNT)
    axes = range(-FACTOR_COUNT, 0)
    return np.stack([cube.sum(axis=tuple(a for a in axes if a != kept)) for kept in axes], axis=-2)


@dataclass(frozen=True)
class Filtered:
    posterior: FloatArray
    prior: FloatArray
    log_evidence: FloatArray


def _condition(prior: FloatArray, likelihood: FloatArray) -> tuple[FloatArray, FloatArray]:
    weighted = prior * likelihood
    evidence = weighted.sum(axis=-1, keepdims=True)
    return weighted / evidence, np.log(evidence[..., 0])


def filter_factored(likelihoods: FloatArray, transitions: FloatArray) -> Filtered:
    count, steps = likelihoods.shape[:2]
    posterior = np.empty_like(likelihoods)
    priors = np.empty_like(likelihoods)
    log_evidence = np.empty((count, steps))
    prior = np.full((count, FACTOR_COUNT, VALUES), 1.0 / VALUES)
    for step in range(steps):
        priors[:, step] = prior
        posterior[:, step], evidence = _condition(prior, likelihoods[:, step])
        log_evidence[:, step] = evidence.sum(axis=-1)
        prior = np.einsum("nfs,fso->nfo", posterior[:, step], transitions)
    return Filtered(posterior, priors, log_evidence)


def filter_joint(likelihoods: FloatArray, transition: FloatArray) -> Filtered:
    count, steps, states = likelihoods.shape
    posterior = np.empty_like(likelihoods)
    priors = np.empty_like(likelihoods)
    log_evidence = np.empty((count, steps))
    prior = np.full((count, states), 1.0 / states)
    for step in range(steps):
        priors[:, step] = prior
        posterior[:, step], log_evidence[:, step] = _condition(prior, likelihoods[:, step])
        prior = posterior[:, step] @ transition
    return Filtered(posterior, priors, log_evidence)


@dataclass(frozen=True)
class Beliefs:
    marginals: FloatArray
    joint: FloatArray
    prior_joint: FloatArray
    log_evidence: FloatArray

    def marginal_features(self, step: int = -1) -> FloatArray:
        return self.marginals[:, step].reshape(len(self.marginals), -1)

    def joint_features(self, step: int = -1) -> FloatArray:
        return cast(FloatArray, self.joint[:, step])


def run_filter(world: WorldSpec, likelihoods: FloatArray) -> Beliefs:
    if world.coupled:
        result = filter_joint(join_factors(likelihoods), world.joint_transition())
        return Beliefs(
            factor_marginals(result.posterior), result.posterior, result.prior, result.log_evidence
        )
    result = filter_factored(likelihoods, world.factor_transitions())
    return Beliefs(
        result.posterior,
        join_factors(result.posterior),
        join_factors(result.prior),
        result.log_evidence,
    )


class StreamObserver:
    def __init__(self, world: WorldSpec, channel: ChannelSpec) -> None:
        self.world = world
        self.channel = channel
        self._transition = world.joint_transition()
        self._emission = class_emission(channel)

    def beliefs(self, symbols: IntArray) -> Beliefs:
        return run_filter(self.world, factor_likelihoods(self.channel, symbols))

    def next_class_distribution(self, joint_belief: FloatArray) -> FloatArray:
        return cast(FloatArray, joint_belief @ self._transition @ self._emission)


def class_emission(channel: ChannelSpec) -> FloatArray:
    emission = np.ones((JOINT_STATES, channel.classes))
    values = channel.class_values()
    for column, factor in enumerate(channel.shown):
        matrix = emission_matrix(channel.reliabilities[factor])
        emission *= matrix[JOINT_FACTOR_VALUES[:, factor]][:, values[:, column]]
    return emission


@dataclass(frozen=True)
class FusedBeliefs:
    after_both: Beliefs
    before_text: FloatArray
    after_text: FloatArray


class FusionObserver:
    def __init__(self, world: WorldSpec, spec: FusionSpec) -> None:
        self.world = world
        self.spec = spec

    def _text_likelihoods(self, sentence: IntArray) -> FloatArray:
        likelihoods = factor_likelihoods(self.spec.text, sentence)
        for factor in self.spec.scrambled:
            likelihoods[..., factor, :] = 1.0 / VALUES
        return likelihoods

    def _image_likelihoods(self, image: IntArray, sentence: IntArray) -> FloatArray:
        unscrambled = image.copy()
        for factor in self.spec.scrambled:
            unscrambled[..., factor] = (image[..., factor] - sentence[..., factor]) % VALUES
        return factor_likelihoods(self.spec.vision, unscrambled)

    def beliefs(self, image: IntArray, sentence: IntArray) -> FusedBeliefs:
        from_text = self._text_likelihoods(sentence)
        both = run_filter(self.world, from_text * self._image_likelihoods(image, sentence))
        after_text, _ = _condition(both.prior_joint, join_factors(from_text))
        return FusedBeliefs(both, both.prior_joint, after_text)

    def single_modality_beliefs(
        self, image: IntArray, sentence: IntArray
    ) -> tuple[Beliefs, Beliefs]:
        image_channel = self.spec.vision
        blind = np.ones((*image.shape, VALUES))
        from_image = factor_likelihoods(image_channel, image)
        for factor in self.spec.scrambled:
            from_image[..., factor, :] = 1.0 / VALUES
        from_text = self._text_likelihoods(sentence)
        return run_filter(self.world, from_image * blind), run_filter(self.world, from_text)

    def sentence_distribution(self, belief: FloatArray) -> FloatArray:
        emission = np.ones((JOINT_STATES, self.spec.text.classes))
        values = self.spec.text.class_values()
        for column, factor in enumerate(self.spec.text.shown):
            if factor in self.spec.scrambled:
                emission /= VALUES
                continue
            matrix = emission_matrix(self.spec.text.reliabilities[factor])
            emission *= matrix[JOINT_FACTOR_VALUES[:, factor]][:, values[:, column]]
        return cast(FloatArray, belief @ emission)

    def image_distribution(self, belief: FloatArray, sentence: IntArray) -> FloatArray:
        plain = belief @ class_emission(self.spec.vision)
        if not self.spec.scrambled:
            return cast(FloatArray, plain)
        values = self.spec.vision.class_values()
        shown = self.spec.vision.shown
        source = np.broadcast_to(values, (*plain.shape[:-1], *values.shape)).copy()
        for factor in self.spec.scrambled:
            column = shown.index(factor)
            key = sentence[..., factor][..., None]
            source[..., column] = (source[..., column] - key) % VALUES
        index = np.ravel_multi_index(tuple(np.moveaxis(source, -1, 0)), (VALUES,) * len(shown))
        return np.take_along_axis(plain, index, axis=-1)
