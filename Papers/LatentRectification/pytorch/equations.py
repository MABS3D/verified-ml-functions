"""Depth control, rectified residuals and per-token clipping. See the companion guide for conventions."""

import torch
from torch import nn
from torch.nn import functional as F


def clip_update(delta, cap, eps=1e-6):
    if cap <= 0 or eps <= 0:
        raise ValueError("positive threshold and stabilizer required")
    norm = delta.norm(dim=-1, keepdim=True)
    return delta * (cap / (norm + eps)).clamp(max=1)


def _network(d_in, width, d_out):
    layers = nn.Sequential(
        nn.Linear(d_in, width),
        nn.GELU(),
        nn.Linear(width, width),
        nn.GELU(),
        nn.Linear(width, d_out),
    )
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class RLD(nn.Module):
    def __init__(self, hidden, state, width, cap, eps=1e-6):
        super().__init__()
        self.encoder = _network(hidden + state, width, state)
        self.decoder = nn.Linear(state, 1, bias=False)
        self.rectifier = _network(hidden, width, hidden)
        self.cap, self.eps = cap, eps

    def step(self, h, z, state):
        zn = F.layer_norm(z, (z.shape[-1],))
        sn = F.layer_norm(state, (state.shape[-1],))
        state = state + self.encoder(torch.cat((zn, sn), dim=-1))
        eta = 2 * self.decoder(state).sigmoid()
        delta = z - h
        delta = delta + self.rectifier(delta)
        return h + eta * clip_update(delta, self.cap, self.eps), state, eta

    def forward(self, block, h, loops):
        if loops < 0:
            raise ValueError("negative depth")
        state = h.new_zeros(*h.shape[:-1], self.decoder.in_features)
        for _ in range(loops):
            h, state, _ = self.step(h, block(h), state)
        return h


def sequence_loss(logits, targets, ignore=-100):
    mask = targets != ignore
    if not mask.any(1).all():
        raise ValueError("empty sequence")
    ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=ignore)
    return (ce.sum(1) / mask.sum(1)).mean()


def movement(z, h, previous_delta):
    delta = z - h
    return delta.norm(dim=-1) / h.norm(dim=-1), F.cosine_similarity(delta, previous_delta, dim=-1)
