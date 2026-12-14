"""Shallow execution alignment, clean and denoising waiting-state consistency. See the companion guide for conventions."""

import torch
import math
from torch.nn import functional as F


def chain(table, x, relations):
    values = [x]
    for r in relations.unbind(-1):
        values.append(table[r, values[-1]])
    return torch.stack(values, -1)


def role_masks(q, length):
    """Boolean [batch, length] masks for the constructed-state branch."""
    if q.ndim != 1 or ((q < 0) | (q + 1 >= length)).any():
        raise ValueError("one frontier per example required")
    i = torch.arange(length, device=q.device)[None, :]
    f = q[:, None] + 1
    return dict(
        root=(i == 0).expand(len(q), -1), hold=(i > 0) & (i < f), frontier=i == f, wait=i > f
    )


def construct(entities, relations, q, depth, generator=None):
    """Sample independent states without relation-table lookups."""
    shape = (q.numel(), depth + 1)
    masks = role_masks(q, depth + 1)
    e, r = [
        a.detach()[torch.randint(len(a), shape, device=q.device, generator=generator)]
        for a in (entities, relations)
    ]
    return torch.where((masks["hold"] | masks["root"])[..., None], e, r)


def displacement(a, b, eps=1e-12):
    return (a - b).square().sum(-1) / (a.square().sum(-1) + b.square().sum(-1)).clamp_min(eps)


def consistency(block, clean, q, roles=("wait",), sigma_max=0.0, eps=1e-12, generator=None):
    """Equations 3 and 7. The denominator is independent of the ablation."""
    if sigma_max < 0 or eps <= 0 or not set(roles) <= {"root", "hold", "wait"}:
        raise ValueError("invalid noise, epsilon or role")
    masks = role_masks(q, clean.size(1))
    target = clean.detach()
    inp = target
    if sigma_max:
        opts = dict(device=target.device, dtype=target.dtype, generator=generator)
        scale = torch.rand(*target.shape[:-1], 1, **opts) * sigma_max
        std = scale * target.norm(dim=-1, keepdim=True) / math.sqrt(target.size(-1))
        perturb = torch.randn(target.shape, **opts) * std
        inp = target + perturb * (masks["wait"] | masks["hold"])[..., None]
    selected = torch.zeros_like(masks["wait"])
    for role in roles:
        selected |= masks[role]
    residual = displacement(block(inp), target, eps)
    return residual.masked_fill(~selected, 0).sum() / (~masks["frontier"]).sum()


def predecessor(block, norm, table, original, state, mode):
    if mode not in (2, 3):
        raise ValueError("expected predecessor mode 2 or 3")
    o = block(original[:, 1:], state[:, :-1])
    u = (norm(o) @ table.T).softmax(-1) @ table
    return torch.cat((original[:, :1], u + original[:, 1:] if mode == 2 else u), 1)


def shallow(block, readout, x, completed, valid, root, depth, labels):
    """Four recurrent steps. valid excludes padding. root is an index per sample."""
    if not ((depth == 1) | (depth == 2)).all():
        raise ValueError("only one- and two-hop supervision")
    local = torch.arange(x.size(1), device=x.device)[None] - root[:, None]
    h, ce, anchors = x, [], []
    for t in range(1, 5):
        h = block(h)
        target = torch.where(((local > 0) & (local <= t))[..., None], completed, x).detach()
        anchors.append((h - target)[valid].square().sum() / target[valid].square().sum())
        rows = (depth <= t) & (t <= depth + 2)
        logits = readout(h[rows, (root + depth)[rows]])
        ce.append(F.cross_entropy(logits, labels[rows], reduction="none"))
    return torch.cat(ce).mean(), torch.stack(anchors).mean()


def objective(ce, anchor, cs, beta_a, beta_c):
    return ce + beta_a * anchor + beta_c * cs


def recovery(block, initial, clean, q0, replacements):
    """Controlled rollout for one chain. Exclude empty final waiting sets."""
    state, residuals = initial, []
    for j, entity in enumerate(replacements):
        f = q0 + j + 1
        if not 0 <= f < len(clean):
            raise ValueError("frontier outside chain")
        if f + 1 < len(clean):
            residuals.append(displacement(state[f + 1 :], clean[f + 1 :], eps=0.0).mean())
        state = block(state).clone()
        state[f] = entity
    return state, residuals


def diagnostics(delta, embedding_scale):
    mean = delta.mean(-1, keepdim=True)
    visible = (delta - mean).norm(dim=-1) / embedding_scale
    return visible, math.sqrt(delta.size(-1)) * mean.squeeze(-1).abs() / embedding_scale


def distance_ratio(h, table, correct, norm, tolerance=1.0):
    dist = (norm(h).unsqueeze(-2) - norm(table)).norm(dim=-1)
    target = dist.gather(-1, correct[..., None]).squeeze(-1)
    mask = F.one_hot(correct, len(table)).bool()
    nearest = dist.masked_fill(mask, torch.inf).amin(-1)
    return target / nearest / tolerance


def rotate_towards(x, competitor, fraction):
    """Spherical interpolation of centered directions at the source radius."""
    mean = x.mean(-1, keepdim=True)
    radius = (x - mean).norm(dim=-1, keepdim=True)
    a = F.normalize(x - mean, dim=-1)
    b = F.normalize(competitor - competitor.mean(-1, keepdim=True), dim=-1)
    cosine = (a * b).sum(-1, keepdim=True).clamp(-1, 1)
    tangent = b - cosine * a
    if (tangent.norm(dim=-1) < 1e-7).any() or (radius == 0).any():
        raise ValueError("need two distinct non-collinear centered directions")
    t = fraction * cosine.acos()
    return mean + radius * (t.cos() * a + t.sin() * F.normalize(tangent, dim=-1))


def mix(x, predicted_embedding, alpha):
    return (1 - alpha) * x + alpha * predicted_embedding


def relative_error(x, ref, eps=1e-12):
    return (x - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(eps)


def drift_scale(entities):
    centered = entities - entities.mean(-1, keepdim=True)
    distances = torch.cdist(centered, centered)
    diagonal = torch.eye(len(entities), device=entities.device, dtype=torch.bool)
    return distances.masked_fill(diagonal, torch.inf).amin(-1).mean()


def scheduled_loss(step, ce, anchor, cs):
    return objective(ce, anchor, cs, 1.0, float(step >= 20000))
