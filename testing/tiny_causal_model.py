"""Small CPU-friendly fixture for tests that need a differentiable sequence model."""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TinyConfig:
    vocab: int = 97
    d: int = 12
    physical: int = 3


class CausalLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.wd = nn.Linear(width, width, bias=False)

    def forward(self, inputs):
        positions = torch.arange(1, inputs.size(1) + 1, device=inputs.device)
        prefix_mean = inputs.cumsum(1) / positions.view(1, -1, 1)
        return (inputs + self.wd(prefix_mean).tanh(),)


class TinyCausalModel(nn.Module):
    """Implements the interface used by the latent-feedback and merge tests."""
    def __init__(self):
        super().__init__()
        self.config = TinyConfig()
        self.embed = nn.Embedding(self.config.vocab, self.config.d)
        self.layers = nn.ModuleList(CausalLayer(self.config.d) for _ in range(self.config.physical))

    @property
    def lm_head_weight(self):
        return self.embed.weight

    def logits(self, state):
        return state @ self.lm_head_weight.T

    def hidden_from_embeddings(self, ids, x, real, k):
        for _ in range(k):
            for layer in self.layers:
                x, = layer(x)
        return x

    def forward(self, ids, k=1):
        return self.logits(self.hidden_from_embeddings(ids, self.embed(ids), None, k))
