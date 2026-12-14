"""Shortcut counts, pinning probabilities, semantic losses and role interventions. See the companion guide for conventions."""

import torch
import itertools
import math


def prompt(rule, example, query):
    """Integer rule roles index the two disjoint token assignments."""
    if not rule or rule[-1] not in rule[:-1]:
        raise ValueError("answer role missing from query")
    return [example[r] for r in rule] + [query[r] for r in rule[:-1]], query[rule[-1]]


def class_types(exclusive=True, shared=True, unseen=False):
    """Enumerate ABA/ABB types. A, B are exclusive, S shared and U unseen."""
    labels = "AB" * exclusive + "S" * shared + "U" * unseen
    for role, slots in itertools.product("AB", itertools.product(labels, repeat=4)):
        covered = all(c == "S" or c == expected for c, expected in zip(slots, "ABAB"))
        yield (role, slots), covered


def count_solutions(types, choices):
    return math.prod(choices(t) for t, covered in types if not covered)


def augment_covers(types, witnesses):
    return all(covered or t in witnesses for t, covered in types)


def exposure(vocab, samples, delta=0.05, bias=0.0):
    if vocab < 2 or samples < 0 or not 0 < delta < 1 or not 0 <= bias <= 1:
        raise ValueError("invalid exposure parameters")
    p, m = 1 / ((2 - bias) * vocab), vocab * (vocab - 1) // 2
    unpinned = 2 * (1 - p) ** samples - (1 - 2 * p) ** samples
    return dict(
        unpinned=bias + (1 - bias) * unpinned,
        pair_hit_unbiased=1 - (1 - 1 / m) ** samples,
        token_bound_unbiased=math.ceil(2 * vocab * math.log(2 * vocab / delta)),
        pair_bound_unbiased=math.ceil(m * math.log(m / delta)),
    )


def pinned(last, roles, vocab):
    """A token must have occurred under both roles."""
    return (
        torch.bincount(2 * last + roles.long(), minlength=2 * vocab).reshape(vocab, 2).gt(0).all(1)
    )


def semantic_loss(role_logits, token_logits, answers):
    logp = token_logits.log_softmax(-1).gather(-1, answers)
    return -(role_logits.log_softmax(-1) + logp).logsumexp(-1)


def interchange(site, donor, basis=None):
    if basis is None:
        return donor
    return site + ((donor - site) @ basis.T) @ basis


def steering(site, mean_source, mean_target):
    return site + (mean_target - mean_source)


def role_code(token, role_b, vocab):
    return torch.nn.functional.one_hot(token, vocab).double() * (1 - 2 * role_b.double())[..., None]


def compare(acc, templates):
    return (templates - acc).abs().mean(-1)


def preference(logp_v_given_u, logp_u_given_v):
    return logp_v_given_u - logp_u_given_v


def lookup_accuracy(rule, slots, example_lookup=False, query_lookup=False):
    """Expected accuracy for the four named predictors. No sampled tie-break."""
    selected = rule
    if example_lookup:
        label = slots[int(rule == "B")]
        if label in ("A", "B"):
            selected = label
    if query_lookup:
        hits = [r for r, c in zip("AB", slots[2:]) if c == selected]
        if hits:
            return float(rule in hits) / len(hits)
    return float(selected == rule)


def emergence(values, threshold):
    for i, val in enumerate(values):
        later = values[i + 1 :]
        if val >= threshold and sum(v > 0.95 * threshold for v in later) >= 0.9 * len(later):
            return i
    return None


def exponent(sizes, steps):
    x, y = sizes.double().log(), steps.double().log()
    x, y = x - x.mean(), y - y.mean()
    return x.dot(y) / x.dot(x)
