"""Per-loop Jacobian maps, causal edits and cancellation diagnostics. See the companion guide for conventions."""

import torch


def mean_jacobian(fn, states):
    """Samples [N,D]. fn maps one independent state to a target vector."""
    if states.ndim != 2 or not len(states):
        raise ValueError("expected nonempty [samples, hidden]")
    return torch.func.vmap(torch.func.jacrev(fn))(states).mean(0)


def readout(h, jac, unembed):
    logits = (h @ jac.T) @ unembed.T
    descending = (-logits).sort(dim=-1).values
    return logits, torch.searchsorted(descending, (-logits).contiguous(), right=False) + 1


def directions(jac, unembed):
    pulled = unembed @ jac
    lengths = pulled.norm(dim=-1, keepdim=True)
    if (lengths == 0).any():
        raise ValueError("undefined pullback direction")
    return pulled / lengths


def transfer(h, a, b):
    return h + (h * a).sum(-1, keepdim=True) * (b - a)


def margin(logits, token, controls):
    return logits[..., token] - logits[..., controls].mean(-1)


def dynamics(carried, current):
    written = current - carried
    projection = (written * carried).sum(-1) / carried.square().sum(-1)
    return projection, torch.nn.functional.cosine_similarity(written, carried, dim=-1)


def erase(h, rows):
    """Project out the row span, including linearly dependent control vectors."""
    return h - (h @ torch.linalg.pinv(rows)) @ rows


def pursuit(h, directions, count=25, threshold=0.05):
    if h.ndim != 1 or directions.ndim != 2 or count < 0:
        raise ValueError("single state and row dictionary required")
    weights = h.new_zeros(len(directions))
    support = torch.zeros_like(weights, dtype=torch.bool)
    for _ in range(min(count, len(weights))):
        residual = h - weights @ directions
        grad = directions @ residual
        i = grad.masked_fill(support, -torch.inf).argmax()
        support = support.clone()
        support[i] = True
        grad = grad * support
        move = grad @ directions
        norm2 = move @ move
        if norm2 == 0:
            break
        weights = weights + grad * ((move @ residual) / norm2)
    return weights, support & (weights > threshold * h.norm())


def r2(y, pred):
    return 1 - (y - pred).square().sum() / (y - y.mean(0)).square().sum()


def recovery(ranks, tokens, cutoff=10):
    """[prompts, sites, vocabulary] and one iterable of concepts per prompt."""
    if len(tokens) != len(ranks) or any(len(group) == 0 for group in tokens):
        raise ValueError("need a nonempty concept set for each prompt")
    best = ranks.amin(1)
    return torch.stack(
        [(r[list(group)] <= cutoff).double().mean() for r, group in zip(best, tokens)]
    ).mean()
