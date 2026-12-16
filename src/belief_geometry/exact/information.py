from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from belief_geometry.channels import ChannelSpec, FusionSpec, emission_matrix
from belief_geometry.exact.filter import factor_likelihoods, run_filter
from belief_geometry.exact.loss import kl_divergence
from belief_geometry.world import VALUES, FloatArray, IntArray, WorldSpec


def mutual_information(joint: FloatArray) -> float:
    independent = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    mask = joint > 0.0
    return float(np.sum(joint[mask] * np.log(joint[mask] / independent[mask])))


@dataclass(frozen=True)
class FactorInformation:
    redundant: float
    unique_image: float
    unique_text: float
    synergistic: float

    @property
    def total(self) -> float:
        return self.redundant + self.unique_image + self.unique_text + self.synergistic


def _specific_information(joint: FloatArray) -> FloatArray:
    state = joint.sum(axis=1)
    observation = joint.sum(axis=0)
    given_state = joint / state[:, None]
    given_observation = joint / np.where(observation > 0, observation, 1.0)
    ratio = np.where(joint > 0, given_observation / state[:, None], 1.0)
    return np.asarray(np.sum(given_state * np.log(ratio), axis=1))


def factor_tables(spec: FusionSpec, factor: int) -> FloatArray:
    image = np.full((VALUES, 1), 1.0)
    sentence = np.full((VALUES, 1), 1.0)
    if factor in spec.vision.shown:
        image = emission_matrix(spec.vision.reliabilities[factor])
    if factor in spec.scrambled:
        table = np.zeros((VALUES, VALUES, VALUES))
        for key in range(VALUES):
            for shown in range(VALUES):
                table[:, shown, key] = image[:, (shown - key) % VALUES] / VALUES
        return table / VALUES
    if factor in spec.text.shown:
        sentence = emission_matrix(spec.text.reliabilities[factor])
    return np.einsum("si,st->sit", image, sentence) / VALUES


def decompose(spec: FusionSpec, factor: int) -> FactorInformation:
    table = factor_tables(spec, factor)
    with_image, with_text = table.sum(axis=2), table.sum(axis=1)
    state = table.sum(axis=(1, 2))
    shared = np.minimum(_specific_information(with_image), _specific_information(with_text))
    redundant = float(state @ shared)
    image_total = mutual_information(with_image)
    text_total = mutual_information(with_text)
    total = mutual_information(table.reshape(VALUES, -1))
    return FactorInformation(
        redundant=redundant,
        unique_image=image_total - redundant,
        unique_text=text_total - redundant,
        synergistic=total - image_total - text_total + redundant,
    )


def stream_information(
    world: WorldSpec,
    first: ChannelSpec,
    second: ChannelSpec,
    first_symbols: IntArray,
    second_symbols: IntArray,
) -> float:
    first_likelihoods = factor_likelihoods(first, first_symbols)
    second_likelihoods = factor_likelihoods(second, second_symbols)
    together = run_filter(world, first_likelihoods * second_likelihoods).log_evidence
    apart = (
        run_filter(world, first_likelihoods).log_evidence
        + run_filter(world, second_likelihoods).log_evidence
    )
    return float((together - apart).sum(axis=1).mean())


@dataclass(frozen=True)
class LossAccount:
    factors: dict[int, float]
    interaction: float
    total: float


def _class_marginals(channel: ChannelSpec, distribution: FloatArray) -> list[FloatArray]:
    cube = distribution.reshape(*distribution.shape[:-1], *(VALUES,) * len(channel.shown))
    axes = range(-len(channel.shown), 0)
    return [cube.sum(axis=tuple(a for a in axes if a != kept)) for kept in axes]


def account_for_gap(channel: ChannelSpec, exact: FloatArray, model: FloatArray) -> LossAccount:
    exact_marginals = _class_marginals(channel, exact)
    model_marginals = _class_marginals(channel, model)
    factors = {
        factor: float(kl_divergence(p, q).mean())
        for factor, p, q in zip(channel.shown, exact_marginals, model_marginals, strict=True)
    }
    values = channel.class_values()
    independent = np.ones_like(model)
    for column, marginal in enumerate(model_marginals):
        independent = independent * marginal[..., values[:, column]]
    interaction = np.sum(exact * (np.log(independent) - np.log(model)), axis=-1)
    return LossAccount(
        factors=factors,
        interaction=float(interaction.mean()),
        total=float(kl_divergence(exact, model).mean()),
    )


def captured_fraction(blind: float, model: float, optimal: float) -> float:
    available = blind - optimal
    return float("nan") if available < 1e-9 else (blind - model) / available
