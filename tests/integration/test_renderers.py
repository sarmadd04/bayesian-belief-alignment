import numpy as np
import pytest
import torch
from torch import nn

from belief_geometry.channels import SETTINGS
from belief_geometry.render.text import Grammar, decode, parse
from belief_geometry.render.vision import FrameRenderer


def test_parser_recovers_one_hundred_thousand_sentences() -> None:
    channel = SETTINGS["S1"]
    grammar = Grammar(channel)
    rng = np.random.default_rng(0)
    symbols = rng.integers(0, 3, size=(100_000, 3))
    ids = grammar.sample(rng, channel.class_index(symbols))
    meanings = np.array([parse(decode(tokens)) for tokens in grammar.token_table])
    np.testing.assert_array_equal(meanings[ids], symbols)


def test_sentence_frequencies_match_their_probabilities() -> None:
    grammar = Grammar(SETTINGS["S3"])
    ids = grammar.sample(np.random.default_rng(0), np.zeros(200_000, dtype=np.int64))
    observed = np.bincount(ids, minlength=len(grammar.sentences))[: grammar.sentences_per_class]
    expected = grammar.sentence_probabilities[: grammar.sentences_per_class]
    assert expected.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(observed / 200_000, expected, atol=0.005)


@pytest.mark.parametrize("text", ["square", "red blue .", "purple .", ""])
def test_malformed_sentences_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match=r"sentence|factor|word"):
        parse(text)


@pytest.mark.slow
def test_small_classifier_recovers_image_symbols() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    renderer, generator = FrameRenderer(), torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    model = nn.Sequential(
        nn.Conv2d(3, 24, 5),
        nn.ReLU(),
        nn.Conv2d(24, 32, 4, stride=2),
        nn.ReLU(),
        nn.Conv2d(32, 48, 3, stride=2),
        nn.ReLU(),
        nn.Flatten(),
        nn.LazyLinear(9),
    )
    model(torch.zeros(1, 3, 20, 20))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 2500)

    def batch(count: int) -> tuple[torch.Tensor, torch.Tensor]:
        symbols = rng.integers(0, 3, size=(count, 3))
        return renderer.render(symbols, generator), torch.from_numpy(symbols)

    for _ in range(2500):
        frames, symbols = batch(192)
        scores = model(frames).view(-1, 3, 3)
        loss = nn.functional.cross_entropy(scores.flatten(0, 1), symbols.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        frames, symbols = batch(20_000)
        decoded = model(frames).view(-1, 3, 3).argmax(dim=-1)
    assert (decoded == symbols).float().mean().item() >= 0.999
