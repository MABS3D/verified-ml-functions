"""Nested sparse attention, active tokens and INT4 cache reconstruction. See the companion guide for conventions."""

import torch
import math


def active_tokens(prev, older, active, budget, eps=1e-6):
    if not 0 <= budget <= len(active):
        raise ValueError("budget must fit active set")
    score = (prev - older).norm(dim=-1) / (prev.norm(dim=-1) + eps)
    return active[score[active].topk(budget).indices]


def attend(query, keys, values, mass=1.0):
    p = ((keys @ query) / math.sqrt(query.numel())).softmax(0) * mass
    return p @ values, p


def sparse_step(prev_out, old_q, new_q, old_k, new_k, old_v, new_v, candidates, budget, mass=1.0):
    if not 1 <= budget <= len(candidates):
        raise ValueError("invalid key budget")
    _, prior = attend(old_q, old_k[candidates], old_v[candidates], mass)
    p, local = prior.topk(budget)
    selected, selected_mass = candidates[local], p.sum()
    contribution, _ = attend(new_q, new_k[selected], new_v[selected], selected_mass)
    return prev_out - p @ old_v[selected] + contribution, selected, selected_mass


def pack4(x, axis, group=64):
    """Two unsigned nibbles per byte. Pad the last group with its endpoint."""
    if group < 2 or group % 2 or not x.is_floating_point():
        raise ValueError("floating inputs and even groups required")
    y = x.movedim(axis, -1)
    n = y.size(-1)
    if n == 0:
        raise ValueError("empty group")
    y = torch.cat((y, y[..., -1:].expand(*y.shape[:-1], (-n) % group)), -1)
    y = y.unflatten(-1, (-1, group))
    lo = y.amin(-1, keepdim=True)
    scale = (y.amax(-1, keepdim=True) - lo) / 15
    codes = ((y - lo) / torch.where(scale == 0, 1.0, scale) + 0.5).floor().clamp(0, 15).byte()
    return codes[..., 0::2] | (codes[..., 1::2] << 4), lo, scale, n, axis


def unpack4(payload):
    packed, lo, scale, n, axis = payload
    q = torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2)
    return (lo + q * scale).flatten(-2)[..., :n].movedim(-1, axis)


def reconstruct(x, prev=None, axis=1, group=64):
    residual = x if prev is None else x - prev
    payload = pack4(residual, axis, group)
    hat = unpack4(payload)
    return (hat if prev is None else prev + hat), payload


def residual_update(prev, x, active, key=False, tail=64, group=64):
    if tail < 0:
        raise ValueError("invalid high-precision tail")
    old = active < max(0, len(x) - tail)
    ids, fresh = active[old], active[~old]
    out, payload = prev.clone(), None
    if len(ids):
        out[ids], payload = reconstruct(x[ids], prev[ids], 0 if key else 1, group)
    out[fresh] = x[fresh]
    return out, payload


def unroll(block, hidden, loops):
    if loops < 0:
        raise ValueError("negative number of calls")
    for _ in range(loops):
        hidden = block(hidden)
    return hidden
