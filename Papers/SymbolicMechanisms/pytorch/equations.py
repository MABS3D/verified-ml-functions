"""Role vectors, binding tasks, mediation and attention controls. See the companion guide for conventions."""

import torch
from torch.nn import functional as F


def roles(activations, is_b):
    """Use [example, layer, hidden] activations at the distinguishing position."""
    if is_b.dtype != torch.bool or not is_b.any() or is_b.all():
        raise ValueError("two nonempty roles required")
    return activations[~is_b].mean(0), activations[is_b].mean(0)


def intervene(states, is_b, a, b):
    sign = (1 - 2 * is_b.to(states.dtype)).reshape(-1, *([1] * (states.ndim - 1)))
    return states + sign * (b - a)


def flip_rate(prediction, opposite):
    return prediction.eq(opposite).double().mean()


def binding(x):
    first, a, second, b, q = x.unbind(-1)
    if ((first == second) | (a == b) | ((q != first) & (q != second))).any():
        raise ValueError("ill-formed binding task")
    return torch.where(q == first, a, b)


def binding_trials(base):
    if not torch.equal(base[..., 0], base[..., 4]):
        raise ValueError("control must query the first entity")
    return base[..., [2, 3, 0, 1, 4]], base[..., [0, 3, 2, 1, 4]]


def bias_pools(vocab, fraction, reverse=False):
    if not 0 <= fraction <= 1:
        raise ValueError("fraction outside [0,1]")
    k = round(vocab * fraction / 2)
    ids = torch.arange(vocab)
    left, right = torch.cat((ids[:k], ids[2 * k :])), ids[k:]
    return (right, left) if reverse else (left, right)


def shared(x, w):
    return (x @ w.T,) * 3


def mlp_attention(q, k, v, w1, b1, w2, b2):
    a, b = torch.broadcast_tensors(q.unsqueeze(-2), k.unsqueeze(-3))
    mid = F.gelu(F.linear(torch.cat([a, b], -1), w1, b1))
    s = F.linear(mid, w2, b2).squeeze(-1)
    mask = torch.ones_like(s, dtype=torch.bool).triu(1)
    return s.masked_fill(mask, -torch.inf).softmax(-1) @ v


def mediation(before, after, causal, original):
    delta = after - before
    return (delta.gather(-1, causal[..., None]) - delta.gather(-1, original[..., None])).squeeze(-1)


def weighted_similarity(head_outputs, scores, threshold=0.5):
    """[heads, prompts, features], [heads]."""
    selected = scores > scores.mean() + threshold * scores.std(unbiased=False)
    w = scores[selected]
    if not len(w) or w.sum() == 0:
        raise ValueError("undefined head-weight average")
    x = F.normalize(head_outputs[selected], dim=-1)
    return torch.einsum("h,hij->ij", w / w.sum(), x @ x.transpose(-1, -2))


def schedule(progress, peak):
    return peak * torch.where(
        progress <= 0.1, progress / 0.1, (1 + torch.cos(torch.pi * (progress - 0.1) / 0.9)) / 2
    )


def matched_prompts(tokens):
    """End both demonstrations on the same token while changing the rule."""
    a, b, u, v = tokens.unbind(-1)
    if (tokens.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("four distinct identities required")
    aba = torch.stack((a, b, a, u, v), -1)
    abb = torch.stack((b, a, a, u, v), -1)
    return aba, abb, u, v


def joint_pca(activations, components=2):
    x = activations.flatten(0, -2)
    if not 1 <= components <= min(x.shape):
        raise ValueError("invalid number of components")
    mean = x.mean(0)
    _, s, axes = torch.linalg.svd(x - mean, full_matrices=False)
    return (activations - mean) @ axes[:components].T, axes[:components], s[:components]
