"""Common finite categorical distributions for the uncertainty papers."""

import torch


def entropy(probability):
    """Shannon entropy along the last axis, using 0 log 0 = 0."""
    return torch.special.entr(probability).sum(dim=-1)


def cross_entropy(probability, reference):
    return -torch.special.xlogy(probability, reference).sum(dim=-1)


def kl(probability, reference):
    """Forward KL, with infinite divergence for a missing reference support."""
    return cross_entropy(probability, reference) - entropy(probability)


def weighted_mixture(laws, weights=None):
    """Average categorical laws over the leading member axis."""
    if laws.ndim < 2 or not laws.shape[0] or not laws.shape[-1]:
        raise ValueError("Provide nonempty member and category axes.")
    if weights is None:
        return laws.mean(dim=0)
    if weights.shape != (laws.shape[0],) or not (weights >= 0).all():
        raise ValueError("Provide one nonnegative mass per law.")
    if not torch.isclose(weights.sum(), weights.new_tensor(1.0)):
        raise ValueError("Member masses must sum to one.")
    return torch.tensordot(weights.to(laws), laws, dims=1)


def member_mean(values, weights=None):
    return values.mean(dim=0) if weights is None else torch.tensordot(weights.to(values), values, dims=1)


def mutual_information(laws, weights=None):
    mixture = weighted_mixture(laws, weights)
    return entropy(mixture) - member_mean(entropy(laws), weights)


def binary_law(success):
    return torch.stack((1 - success, success), dim=-1)
