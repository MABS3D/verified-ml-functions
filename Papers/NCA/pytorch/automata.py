"""Toroidal neural cellular automata and the paper's patch-token generator."""

import gzip
import math
import struct
from itertools import count
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def _grid_indices(grid, alphabet):
    if grid.ndim < 2 or grid.numel() == 0 or grid.is_floating_point() or grid.is_complex():
        raise ValueError("the grid must have nonempty integer spatial dimensions")
    grid = grid.long()
    if torch.any((grid < 0) | (grid >= alphabet)):
        raise ValueError("grid states must be in the alphabet")
    return grid


class NCARule(nn.Module):
    """3×3 circular convolution, cell-wise affine–ReLU–affine map."""

    def __init__(self, alphabet=10, channels=4, hidden=16, *, device=None, dtype=None, generator=None):
        super().__init__()
        if alphabet < 2 or min(channels, hidden) < 1:
            raise ValueError("the rule needs at least two states and nonempty hidden layers")
        if device is None and generator is not None:
            device = generator.device
        self.alphabet = alphabet

        def weight(shape, fan_in):
            # Standard deviation of a standard normal truncated at two sigma.
            scale = 1 / (0.8796256610342398 * math.sqrt(fan_in))
            parameter = torch.empty(shape, device=device, dtype=dtype)
            cdf_edge = math.erf(math.sqrt(2))
            parameter.uniform_(-cdf_edge, cdf_edge, generator=generator)
            parameter.erfinv_().mul_(math.sqrt(2) * scale)
            return nn.Parameter(parameter, requires_grad=False)

        def bias(size):
            return nn.Parameter(torch.zeros(size, device=device, dtype=dtype), requires_grad=False)

        self.kernel = weight((channels, alphabet, 3, 3), 9 * alphabet)
        self.conv_bias = bias(channels)
        self.hidden_weight = weight((hidden, channels), channels)
        self.hidden_bias = bias(hidden)
        self.output_weight = weight((alphabet, hidden), hidden)
        self.output_bias = bias(alphabet)

    def forward(self, grid):
        """Return logits of shape [..., rows, columns, alphabet]."""
        grid = _grid_indices(grid, self.alphabet)
        one_hot = F.one_hot(grid.reshape(-1, *grid.shape[-2:]), self.alphabet)
        one_hot = one_hot.movedim(-1, 1).to(self.kernel.dtype)
        features = F.conv2d(F.pad(one_hot, (1, 1, 1, 1), mode="circular"),
                            self.kernel, self.conv_bias).movedim(1, -1)
        hidden = F.relu(F.linear(features, self.hidden_weight, self.hidden_bias))
        return F.linear(hidden, self.output_weight, self.output_bias).reshape(*grid.shape, self.alphabet)


def transition_probabilities(logits, temperature=1e-3):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return ((logits - logits.amax(dim=-1, keepdim=True)) / temperature).softmax(dim=-1)


@torch.no_grad()
def rollout(rule, initial, steps, *, temperature=1e-3, generator=None):
    """Draw all cells from the old grid and keep the rule fixed for T updates."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    grid = _grid_indices(initial, rule.alphabet)
    states = [grid]
    for _ in range(steps):
        probabilities = transition_probabilities(rule(grid), temperature)
        draws = torch.multinomial(probabilities.reshape(-1, rule.alphabet), 1, generator=generator)
        grid = draws.reshape(grid.shape)
        states.append(grid)
    return torch.stack(states, dim=-3)


def _patch_vocabulary(alphabet, patch_size):
    if alphabet < 2 or patch_size < 1:
        raise ValueError("alphabet must be at least two and patch size must be positive")
    vocabulary = alphabet ** (patch_size * patch_size)
    if vocabulary + 1 > torch.iinfo(torch.long).max:
        raise ValueError("patch tokens and delimiters must fit signed 64-bit integers")
    return vocabulary


def grid_tokens(grid, alphabet=10, patch_size=2):
    """Encode row-major patches, with the first cell as the least significant digit."""
    _patch_vocabulary(alphabet, patch_size)
    grid = _grid_indices(grid, alphabet)
    if any(size % patch_size for size in grid.shape[-2:]):
        raise ValueError("both grid dimensions must be divisible by the patch size")
    windows = grid.unfold(-2, patch_size, patch_size).unfold(-2, patch_size, patch_size)
    powers = torch.tensor([alphabet**i for i in range(patch_size**2)], device=grid.device, dtype=torch.long)
    return (windows.flatten(-2) * powers).sum(dim=-1).flatten(-2)


def tokenize_trajectory(trajectory, alphabet=10, patch_size=2, *, delimiters=True, max_tokens=2048):
    """Serialize [..., time, rows, columns] into one token stream per trajectory."""
    if trajectory.ndim < 3 or (max_tokens is not None and max_tokens < 0):
        raise ValueError("expected a time dimension and a nonnegative token cap")
    patches = grid_tokens(trajectory, alphabet, patch_size)
    if delimiters:
        vocabulary = _patch_vocabulary(alphabet, patch_size)
        start = torch.full_like(patches[..., :1], vocabulary)
        patches = torch.cat((start, patches, start + 1), dim=-1)
    return patches.flatten(-2)[..., :max_tokens]


def token_bytes(tokens):
    """Serialize patch IDs as signed little-endian 32-bit integers."""
    values = tokens.reshape(-1).tolist()
    return struct.pack(f"<{len(values)}i", *values)


def compression_ratio(raw):
    if not raw:
        raise ValueError("gzip compression ratio needs a nonempty byte stream")
    return len(gzip.compress(raw, compresslevel=9, mtime=0)) / len(raw)


class Sample(NamedTuple):
    rule: NCARule
    trajectory: torch.Tensor
    tokens: torch.Tensor
    ratio: float


@torch.no_grad()
def sample_complex_nca(rows=12, cols=12, *, steps, alphabet=10, patch_size=2, temperature=1e-3,
                       minimum_ratio=.5, max_attempts=512, generator=None, device=None,
                       dtype=None, serialize=token_bytes):
    """Algorithm 1 with fresh weights and initial states for every trial."""
    _patch_vocabulary(alphabet, patch_size)
    if min(rows, cols) < 1 or rows % patch_size or cols % patch_size or steps < 0:
        raise ValueError("grid dimensions must tile exactly and steps must be nonnegative")
    if not math.isfinite(minimum_ratio) or minimum_ratio < 0 or (max_attempts is not None and max_attempts < 0):
        raise ValueError("invalid complexity threshold or trial budget")
    attempts = count() if max_attempts is None else range(max_attempts)
    for _ in attempts:
        rule = NCARule(alphabet, device=device, dtype=dtype, generator=generator)
        start = torch.randint(alphabet, (rows, cols), device=rule.kernel.device, generator=generator)
        states = rollout(rule, start, steps, temperature=temperature, generator=generator)
        tokens = tokenize_trajectory(states, alphabet, patch_size, delimiters=False, max_tokens=None)
        ratio = compression_ratio(serialize(tokens))
        if ratio > minimum_ratio:
            return Sample(rule, states, tokens, ratio)
    return None
