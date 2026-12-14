"""Post-RoPE transfers, composition gain and conditional rescue. See the companion guide for conventions."""

import torch


def rotate(x, positions, freq):
    """Broadcast positions against x[..., :half] with a final singleton axis."""
    if x.size(-1) != freq.numel() * 2:
        raise ValueError("one frequency per coordinate pair")
    u, v = x.chunk(2, -1)
    theta = torch.as_tensor(positions, device=x.device)[..., None] * freq
    c, s = theta.cos(), theta.sin()
    return torch.cat((u * c - v * s, v * c + u * s), -1)


def qkv(x, wq, wk, wv, positions, freq):
    return (rotate(x @ wq.T, positions, freq), rotate(x @ wk.T, positions, freq), x @ wv.T)


def patch(native, donor, positions, donor_positions=None, freq=None):
    """Tensors [..., sequence, width]. The donor may be from a different prompt."""
    source = positions if donor_positions is None else donor_positions
    value = donor.index_select(-2, source)
    if freq is not None:
        value = rotate(value, positions - source, freq)
    return native.index_copy(-2, positions, value)


def candidate_margin(scores, target):
    mask = torch.nn.functional.one_hot(target, scores.size(-1)).bool()
    return scores.gather(-1, target[..., None]).squeeze(-1) - scores.masked_fill(
        mask, -torch.inf
    ).amax(-1)


def composition(early, late):
    two, a, b = (late.double() - early.double()).unbind(-1)
    return (two - torch.maximum(a, b)).mean()


def freeze_stats(early, late, frozen):
    base, clean, changed = [a.double().mean(0) for a in (early, late, frozen)]
    diff = clean - changed
    return (changed[0] - base[0]) / (clean[0] - base[0]), diff[0] - diff[1:].max()


def rescue(early, late, patched, shuffled):
    targets = ~early.bool() & late.bool()
    if not targets.any():
        raise ValueError("no repaired items")
    own, control = [x[targets].double().mean() for x in (patched, shuffled)]
    return own, control, own - control


def selectivity(target, given, frozen_target, frozen_given):
    return (target - frozen_target) - (given - frozen_given)


def crossed(prediction, bridge_answer, donor_answer):
    keep = bridge_answer != donor_answer
    if not keep.any():
        raise ValueError("indistinguishable donor hypotheses")
    return tuple(
        (prediction[keep] == answer[keep]).double().mean()
        for answer in (bridge_answer, donor_answer)
    )


def paired_interval(values, draws=20000, alpha=0.05, seed=0):
    """Bootstrap signed item contributions, preserving the pairing."""
    g = torch.Generator(device=values.device).manual_seed(seed)
    samples = torch.randint(len(values), (draws, len(values)), generator=g, device=values.device)
    means = values.double()[samples].mean(1)
    return means.quantile(means.new_tensor([alpha / 2, 1 - alpha / 2]))


def behavioral_gate(correct, late=2, draws=20000, seed=0, tests=1):
    """[scenes, exits, 3]. Require both one-hop answers at every exit."""
    if correct.ndim != 3 or correct.size(2) != 3 or not 1 <= late < correct.size(1) or tests < 1:
        raise ValueError("invalid paired correctness or correction count")
    keep = correct[..., 1:].bool().all(2).all(1)
    if not keep.any():
        raise ValueError("no eligible scenes")
    early, end = correct[:, 0], correct[:, late]
    interval = paired_interval(
        (end[:, 0].double() - early[:, 0].double())[keep], draws, 0.05 / tests, seed
    )
    gain = composition(early, end)
    return keep, interval, gain, bool(interval[0] > 0 and gain > 0)
