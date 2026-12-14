"""Depth-specific LoRA, mixed batches and low-rank risk bounds. See the companion guide for conventions."""

import torch
import math
from torch import nn
from torch.nn import functional as F


class DepthLinear(nn.Module):
    """One frozen projection plus LoRA indexed by total depth and stack call."""

    def __init__(self, base, calls, rank, alpha=None, shared=False):
        super().__init__()
        if rank < 1 or not calls or min(calls.values()) < 1:
            raise ValueError("positive ranks and call counts required")
        self.base = base.requires_grad_(False)
        self.calls = dict(calls)
        self.scale = (2 * rank if alpha is None else alpha) / rank
        self.shared = shared
        self.down, self.up = nn.ParameterDict(), nn.ParameterDict()
        for depth, count in self.calls.items():
            for i in range(1 if shared else count):
                key = f"d{depth}_r{i}"
                w = self.base.weight
                self.down[key] = nn.Parameter(w.new_empty(rank, base.in_features))
                nn.init.kaiming_uniform_(self.down[key], a=math.sqrt(5))
                self.up[key] = nn.Parameter(w.new_zeros(base.out_features, rank))

    def factors(self, depth, call):
        if not 0 <= call < self.calls[depth]:
            raise IndexError("invalid stack call")
        key = f"d{depth}_r{0 if self.shared else call}"
        return self.down[key], self.up[key]

    def forward(self, x, depth, call):
        a, b = self.factors(depth, call)
        return self.base(x) + self.scale * F.linear(F.linear(x, a), b)

    def merged(self, depth, call):
        a, b = self.factors(depth, call)
        return self.base.weight + self.scale * (b @ a)


def recurrent(block, x, depth, calls):
    for call in range(calls[depth]):
        x = block(x, depth, call)
    return x


def schedule(calls, tokens, block_size):
    """A fixed admitted batch, one stack call per live request per round."""
    if len(calls) != len(tokens) or min(calls) < 1 or min(tokens) < 0 or block_size < 1:
        raise ValueError("invalid request batch")
    blocks = [(t + block_size - 1) // block_size for t in tokens]
    rounds = [[i for i, d in enumerate(calls) if r < d] for r in range(max(calls))]
    return rounds, sum(b * d for b, d in zip(blocks, calls)), max(calls) * sum(blocks)


def token_risk(logits, targets, ignore=-100):
    if not (targets != ignore).any():
        raise ValueError("no supervised tokens")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.flatten(), ignore_index=ignore
    )


def tangent(steps, direction, output_derivative):
    """Each step contains the local state and parameter Jacobians (A_r, B_r)."""
    dh = direction.new_zeros(steps[0][0].size(1))
    for a, b in steps:
        dh = a @ dh + b @ direction
    return output_derivative @ dh


def truncated_solution(jac, gap, shapes, rank, eta=1.0, kappa=2.0):
    """Equations 8.9–8.15. Use sqrt-probability weighted rows for both inputs."""
    if jac.ndim != 2 or gap.shape != jac.shape[:1] or sum(i * j for i, j in shapes) != jac.size(1):
        raise ValueError("inconsistent flattened Jacobian and sites")
    if kappa <= 0 or not 0 <= eta <= 1 or rank < 1:
        raise ValueError("invalid comparator")
    c = torch.linalg.pinv(jac) @ gap
    u = gap - jac @ c
    factors, pieces, tails = [], [], []
    start = 0
    for m, n in shapes:
        x = c[start : start + m * n].view(m, n)
        start += m * n
        left, singular, right = torch.linalg.svd(x, full_matrices=False)
        s = singular[:rank]
        uk, vt = left[:, :rank], right[:rank]
        pieces.append(((uk * s) @ vt).flatten())
        tails.append(singular[rank:].square().sum())
        root = (s * eta / kappa).sqrt()
        factors.append((root[:, None] * vt, uk * root))
    ck, tail_sq = torch.cat(pieces), torch.stack(tails).sum()
    jnorm = torch.linalg.matrix_norm(jac, ord=2)
    err = (u.square().sum() + jnorm.square() * tail_sq).sqrt()
    return dict(c=c, ck=ck, u=u, tau2=tail_sq, error=err, op=jnorm, factors=factors)


def ce_geometry(hidden, w, bias, conditional, direction):
    """Conditional target probabilities may be one-hot."""
    logits = F.linear(hidden, w, bias)
    p = logits.softmax(-1)
    q = (p - conditional) @ w
    dz = direction @ w.T
    curvature = (p * dz.square()).sum(-1) - (p * dz).sum(-1).square()
    return -(conditional * logits.log_softmax(-1)).sum(-1), q, curvature


def certificate(gap, err, op, gap_ce, q, head_norm, lipschitz, radius, eta, c_sq, opt, gamma):
    """Caller provides true norm and smoothness bounds, not training estimates."""
    if min(gap, err, op, q, head_norm, lipschitz, radius, c_sq, opt, gamma) < 0:
        raise ValueError("negative norm or error")
    if not 0 <= eta <= 1 or eta * math.sqrt(c_sq) > radius:
        raise ValueError("comparator outside radius")
    m1 = op + lipschitz * radius
    beta = head_norm**2 * m1**2 + math.sqrt(2) * head_norm * lipschitz
    mu = gap_ce - q * err
    benefit = eta * mu - 0.5 * beta * eta**2 * c_sq
    bound = -benefit + opt + 2 * gamma
    distance = (1 - eta) * gap + eta * err + 0.5 * lipschitz * eta**2 * c_sq
    return dict(
        m1=m1,
        beta=beta,
        mu=mu,
        benefit=benefit,
        risk_change=bound,
        distance=distance,
        sufficient=bool(mu > 0 and bound < 0),
    )


def deviation(
    samples, dimension, radius, mesh, zeta, loss_lip, max_loss, max_tokens, mean_tokens, depths=1
):
    if (
        samples < 1
        or dimension < 1
        or mesh <= 0
        or not 0 < zeta < 1
        or depths < 1
        or not 1 <= mean_tokens <= max_tokens
        or min(loss_lip, radius, max_loss) < 0
    ):
        raise ValueError("invalid covering bound parameters")
    log_cover = dimension * math.log1p(2 * radius / mesh)
    t = math.sqrt((log_cover + math.log(4 * depths / zeta)) / (2 * samples))
    gamma = 2 * loss_lip * mesh + (2 * max_loss * max_tokens / mean_tokens) * t
    return t, gamma


def ce_remainder(z, other, label):
    diff = other - z
    before, after = [
        -x.log_softmax(-1).gather(-1, label[..., None]).squeeze(-1) for x in (z, other)
    ]
    linear = (diff * z.softmax(-1)).sum(-1) - diff.gather(-1, label[..., None]).squeeze(-1)
    return after - before - linear, 0.5 * diff.square().sum(-1)


def pullback(jac, q):
    return jac.T @ q


def site_stats(shapes, rank, factors):
    dim = sum(rank * (m + n) for m, n in shapes)
    squared = sum(a.square().sum() + b.square().sum() for a, b in factors)
    return dim, squared


def token_measure(sequence_probability, events, counts):
    """E[number of included events] / E[number of supervised tokens]."""
    if ((counts < 1) | (events < 0) | (events > counts)).any():
        raise ValueError("invalid event counts")
    return (sequence_probability * events).sum() / (sequence_probability * counts).sum()


def concentration(n, t, max_loss, max_tokens):
    return 2 * math.exp(-2 * n * t * t), max_loss * max_tokens * t, max_tokens * t


def spectral_condition(q, op, tau_sq, gap, unreachable_sq):
    return q**2 * op**2 * tau_sq < gap**2 - q**2 * unreachable_sq


def risk_checks(j0, j1, q0, q1, du, distance, radius, lipschitz, w_op):
    """Finite pair diagnostics for 8.4–6 and 8.18–25. Slacks use bound minus LHS."""
    op = torch.linalg.matrix_norm(j0, ord=2)
    m1 = op + lipschitz * radius
    beta = w_op**2 * m1**2 + math.sqrt(2) * w_op * lipschitz
    split = j0.T @ (q0 - q1) + (j0 - j1).T @ q1
    return dict(
        local=lipschitz * distance - torch.linalg.matrix_norm(j0 - j1, ord=2),
        jac=m1 - torch.linalg.matrix_norm(j1, ord=2),
        grad=math.sqrt(2) * w_op - q0.norm(),
        hidden=w_op**2 * du.norm() - (q0 - q1).norm(),
        risk=beta * distance - split.norm(),
        pullback_difference=split,
    )


def ratio_difference(s, w, expected_s, expected_w):
    return (s - expected_s) / w - (expected_s / expected_w) * (w - expected_w) / w


def geometry(states, initial, jac, delta, component):
    """Finite weighted coordinates, using an externally evaluated hidden map."""
    remainder = states - initial - jac @ component
    mismatch = delta - jac @ component
    return remainder, mismatch, mismatch.square().sum()


def comparator(delta, solution, jac, gradient, eta):
    """Use the eta supplied to truncated_solution for the balanced factors."""
    c, ck = solution["c"], solution["ck"]
    linearized = jac @ ck
    mismatch = delta - linearized
    components = jac @ (c - ck)
    norm2 = solution["u"].square().sum() + components.square().sum()
    return dict(
        residual=delta - eta * linearized,
        mismatch_sq=norm2,
        projected=gradient @ linearized,
        gap_inner=gradient @ delta,
        error_inner=gradient @ mismatch,
        factor_norm2=sum(2 * torch.linalg.svdvals(b @ a).sum() for a, b in solution["factors"])
        if eta > 0
        else 0.0,
    )


def risk_slack(population, empirical, best_empirical, opt, gamma):
    """Finite class. The first entry corresponds to the trained parameter."""
    return opt - (empirical[0] - best_empirical), gamma - (population - empirical).abs().max()
