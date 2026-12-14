"""Shallow training, full-depth deployment and substitution probes."""
import torch


def execute(context, embed, block, depth, trained=None, positions=()):
    if depth < 0 or any(i < 1 or i > depth for i in positions):
        raise ValueError("positions are one-based and bounded by deployment depth")
    h = embed(context)
    for i in range(1, depth+1):
        h = (trained if i in positions else block)(h, context)
    return h


def objective(data, policy, rewards):
    if policy.shape != rewards.shape or data.shape != policy.shape[:-1]:
        raise ValueError("distribution and reward axes disagree")
    return (data*(policy*rewards).sum(-1)).sum()


def reward(correct, credit):
    return .5*(correct.to(credit.dtype)+credit)


def metrics(base, trained, partial, shallow):
    gain = trained-base
    # Undefined ratios stay undefined, including a zero measured improvement.
    return gain, (partial-base)/gain, shallow/base


def paired(a, b, indices, margin):
    differences = 100*(a-b)
    samples = differences[indices].mean(-1)
    bounds = torch.quantile(samples, samples.new_tensor([.025, .975]))
    return differences.mean(), bounds, bounds[0] >= -margin


def qualified(score):
    return score >= .7
