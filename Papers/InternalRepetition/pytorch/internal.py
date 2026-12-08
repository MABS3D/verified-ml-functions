"""Repetition budgets, scaling curves and repeated-design least squares."""

import torch


def training_budget(parameters, overtraining):
    tokens = 20 * overtraining * parameters
    return tokens, 6 * parameters * tokens


def target_pools(tokens, fraction, repeats):
    if tokens < 0 or not 0 <= fraction <= 1 or repeats < 1:
        raise ValueError("Require a nonnegative budget, a fraction in [0, 1] and positive repeats.")
    return fraction * tokens / repeats, (1 - fraction) * tokens


def document_pools(lengths, repeat_budget, nonrepeat_budget):
    """Split a supplied shuffled document ordering at the first qualifying prefixes."""
    if min(repeat_budget, nonrepeat_budget) < 0 or any(length < 0 for length in lengths):
        raise ValueError("Document lengths and budgets must be nonnegative.")

    def end_of_prefix(start, budget):
        total = 0
        for index in range(start, len(lengths)):
            if total >= budget:
                return index
            total += lengths[index]
        if total < budget:
            raise ValueError("The ordering does not contain enough tokens for both pools.")
        return len(lengths)

    split = end_of_prefix(0, repeat_budget)
    stop = end_of_prefix(split, nonrepeat_budget)
    return range(split), range(split, stop)


def gaussian_loss(log_repeats, base, amplitude, center, width):
    if width <= 0:
        raise ValueError("The Gaussian width must be positive.")
    return base + amplitude * torch.exp(-((log_repeats - center) ** 2) / (2 * width ** 2))


def peak_fits(parameters, compute):
    """Equations (4)–(5), with raw parameter and FLOP counts."""
    return ((2.31e10 * parameters ** -0.96, 7.58e-10 * parameters ** 1.84),
            (1.47e7 * compute ** -0.25, 5.49e-12 * compute ** 0.93))


def no_repetition_loss(compute, floor=2.365, scale=664700.0, exponent=0.317):
    return floor + scale * compute ** (-exponent)


def equivalent_metrics(measured_loss, actual_compute, *, floor=2.365, scale=664700.0, exponent=0.317):
    if (
        torch.as_tensor(measured_loss <= floor).any()
        or torch.as_tensor(actual_compute <= 0).any()
        or scale <= 0 or exponent <= 0
    ):
        raise ValueError("Inversion requires positive compute, scale and exponent and loss above the floor.")
    equivalent = (scale / (measured_loss - floor)) ** (1 / exponent)
    gain = equivalent / actual_compute
    return equivalent, gain, 1 - gain


def duplicate_covariance(unique, repeated, copies, *, dtype=None, device=None):
    """Equation (8) in row order unique then consecutive copies of each repeated row."""
    if min(unique, repeated, copies) < 0:
        raise ValueError("Row counts must be nonnegative.")
    ids = torch.arange(unique + repeated, device=device)
    expanded = torch.cat((ids[:unique], ids[unique:].repeat_interleave(copies)))
    return (expanded[:, None] == expanded[None, :]).to(dtype=dtype or torch.get_default_dtype())


def repeated_grams(unique, repeated, copies):
    if unique.ndim != 2 or repeated.ndim != 2 or unique.shape[1] != repeated.shape[1] or copies < 0:
        raise ValueError("Supply two designs of equal observed width and a nonnegative repetition count.")
    u, d = unique.mT @ unique, repeated.mT @ repeated
    return u + copies * d, u + copies ** 2 * d


def conditional_risks(unique, repeated, copies, omitted_energy):
    """Equations (9)–(10) with a full-rank observed design."""
    gram, covariance_gram = repeated_grams(unique, repeated, copies)
    rows = len(unique) + copies * len(repeated)
    if rows <= 0:
        raise ValueError("Conditional risk requires a nonempty expanded design.")
    left_solved = torch.linalg.solve(gram, covariance_gram)
    alias_covariance = torch.linalg.solve(gram.mT, left_solved.mT).mT
    train = omitted_energy * (1 - torch.trace(left_solved) / rows)
    test = omitted_energy * (1 + torch.trace(alias_covariance))
    return train, test


def ols_alias(unique, repeated, copies, unique_signal, repeated_signal):
    gram, _ = repeated_grams(unique, repeated, copies)
    return torch.linalg.solve(gram, unique.mT @ unique_signal + copies * repeated.mT @ repeated_signal)


def population_test_loss(omitted_energy, alias):
    return omitted_energy + alias.square().sum()


def sample_efficiency(equivalent_clean, actual):
    return equivalent_clean / actual
