from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

LayerEdit = Callable[[int, Tensor], Tensor]


@dataclass(frozen=True)
class Trace:
    layers: list[Tensor]
    output: Tensor

    def every_layer(self) -> list[Tensor]:
        return [*self.layers, self.output]


def attention_bias(allowed: Tensor) -> Tensor:
    return torch.zeros(allowed.shape, device=allowed.device).masked_fill(~allowed, -torch.inf)


def causal_bias(length: int, device: torch.device) -> Tensor:
    return attention_bias(torch.ones(length, length, dtype=torch.bool, device=device).tril())


def recency(queries: int, keys: int, device: torch.device) -> Tensor:
    ages = torch.arange(queries, device=device)[:, None] - torch.arange(keys, device=device)
    return ages.clamp(min=0).float()


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, ordered: bool = False) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by the number of heads")
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.project = nn.Linear(width, width)
        self.decay = nn.Parameter(2.0 ** -torch.arange(heads).float()) if ordered else None

    def forward(self, queries: Tensor, context: Tensor, bias: Tensor) -> Tensor:
        batch, length, width = queries.shape
        query = self._split(self.query(queries))
        key, value = (self._split(part) for part in self.key_value(context).chunk(2, dim=-1))
        scale = 1.0 / math.sqrt(width // self.heads)
        if self.decay is not None:
            age = recency(length, context.shape[1], queries.device)
            bias = (bias - self.decay.abs()[:, None, None] * age).repeat(batch, 1, 1)
        weights = torch.baddbmm(bias, query, key.transpose(1, 2), alpha=scale).softmax(dim=-1)
        mixed = (weights @ value).unflatten(0, (batch, self.heads)).transpose(1, 2)
        return self.project(mixed.reshape(batch, length, width))

    def _split(self, tensor: Tensor) -> Tensor:
        return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2).flatten(0, 1)


class FeedForward(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.expand = nn.Linear(width, 4 * width)
        self.contract = nn.Linear(4 * width, width)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.contract(F.gelu(self.expand(inputs)))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, crossed: bool = False) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads, ordered=True)
        self.cross_norm = nn.LayerNorm(width) if crossed else None
        self.cross_attention = Attention(width, heads) if crossed else None
        self.feed_norm = nn.LayerNorm(width)
        self.feed = FeedForward(width)

    def forward(
        self,
        inputs: Tensor,
        bias: Tensor,
        context: Tensor | None = None,
        context_bias: Tensor | None = None,
    ) -> Tensor:
        normed = self.attention_norm(inputs)
        hidden = inputs + self.attention(normed, normed, bias)
        if self.cross_attention is not None and self.cross_norm is not None:
            if context is None or context_bias is None:
                raise ValueError("a crossed block needs a context")
            hidden = hidden + self.cross_attention(self.cross_norm(hidden), context, context_bias)
        return hidden + self.feed(self.feed_norm(hidden))


def heads_for(width: int) -> int:
    return 1 if width < 16 else 4


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, max_length: int) -> None:
        super().__init__()
        self.positions = nn.Parameter(torch.randn(max_length, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads_for(width)) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(self, inputs: Tensor, edit: LayerEdit | None = None) -> Trace:
        length = inputs.shape[1]
        hidden = inputs + self.positions[:length]
        bias = causal_bias(length, inputs.device)
        layers = []
        for index, block in enumerate(self.blocks):
            hidden = block(hidden, bias)
            if edit is not None:
                hidden = edit(index, hidden)
            layers.append(hidden)
        return Trace(layers, self.norm(hidden))


class Recurrent(nn.Module):
    def __init__(self, input_width: int, width: int) -> None:
        super().__init__()
        self.cell = nn.GRU(input_width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(self, inputs: Tensor, edit: LayerEdit | None = None) -> Trace:
        if edit is not None:
            raise ValueError("recurrent models do not support layer edits")
        hidden, _ = self.cell(inputs)
        return Trace([hidden], self.norm(hidden))
