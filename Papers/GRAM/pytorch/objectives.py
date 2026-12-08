"""Numerical counterparts of the loss and probability definitions in Lean."""

from dataclasses import dataclass
from math import log, pi

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class DiagonalGaussian:
    mean: Tensor
    log_var: Tensor

    def detached(self):
        return DiagonalGaussian(self.mean.detach(), self.log_var.detach())

    def rsample(self, standard=None, *, generator=None):
        """Return a reparameterized draw, with optional supplied standard noise."""
        if standard is None:
            standard = torch.randn(
                self.mean.shape, dtype=self.mean.dtype, device=self.mean.device,
                generator=generator,
            )
        return self.mean + (0.5 * self.log_var).exp() * standard

    def log_prob(self, sample):
        mean = _math_precision(self.mean)
        var = _math_precision(self.log_var)
        sample = _math_precision(sample)
        return -0.5 * (log(2 * pi) + var + (sample - mean).square() * (-var).exp())


def _math_precision(value):
    return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value


def diagonal_kl(posterior, prior):
    """Elementwise KL(q || p). Use an explicit reduction for the desired event."""
    m_q, v_q = map(_math_precision, (posterior.mean, posterior.log_var))
    m_p, v_p = map(_math_precision, (prior.mean, prior.log_var))
    delta = v_q - v_p
    return 0.5 * (torch.expm1(delta) - delta + (m_q - m_p).square() * (-v_p).exp())


def balanced_kl(posterior, prior, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    return alpha * diagonal_kl(posterior.detached(), prior) + (
        1 - alpha
    ) * diagonal_kl(posterior, prior.detached())


def scored_tokens(logits, target, ignore_index):
    """Per-token cross entropy, valid-position mask and exact-match target."""
    if logits.shape[:-1] != target.shape or target.ndim != 2:
        raise ValueError("expected logits [batch, length, vocab] and target [batch, length]")
    keep = torch.ones_like(target, dtype=torch.bool) if ignore_index is None else target.ne(ignore_index)
    safe_target = torch.where(keep, target.long(), 0)
    losses = F.cross_entropy(
        _math_precision(logits).transpose(1, 2), safe_target, reduction="none"
    )
    correct = ((logits.argmax(dim=-1) == safe_target) | ~keep).all(dim=1) & keep.any(dim=1)
    return torch.where(keep, losses, 0), keep, correct


def surrogate_loss(ce, last_kl, halt_loss, beta):
    """Minimization form of Eq. (14) with the extra ACT loss from Algorithm 1."""
    return ce + beta * last_kl + halt_loss


def halt_bce(logits, correct):
    return F.binary_cross_entropy_with_logits(
        _math_precision(logits), correct.to(_math_precision(logits)), reduction="none"
    )


def act_q_loss(q_values, correct, next_q, *, terminal=None):
    """Equation (15) with an explicit optional zero terminal bootstrap."""
    next_value = next_q.detach().amax(dim=-1)
    if terminal is not None:
        next_value = torch.where(terminal, 0, next_value)
    return (q_values[..., 0] - correct.to(q_values)).square() + (
        q_values[..., 1] - next_value
    ).square()


def lprm_loss(values, final_correct):
    """Eq. (16). The last axis indexes recursive states."""
    return (values - final_correct.to(values).unsqueeze(-1)).square().sum(dim=-1)


def generalized_advantage(reward, value, next_value, done, *, gamma=0.99, lam=0.95):
    """GAE, with time along the last axis and binary termination flags."""
    if reward.shape != value.shape or next_value.shape != value.shape or done.shape != value.shape:
        raise ValueError("reward, value, next_value and done must have the same shape")
    alive = (~done.bool()).to(value)
    delta = reward + gamma * alive * next_value - value
    if value.shape[-1] == 0:
        return delta
    advantage = []
    running = torch.zeros_like(delta[..., -1])
    for t in range(delta.shape[-1] - 1, -1, -1):
        running = delta[..., t] + gamma * lam * alive[..., t] * running
        advantage.append(running)
    return torch.stack(list(reversed(advantage)), dim=-1)


def ppo_clipped(new_log_prob, old_log_prob, advantage, *, clip=0.2):
    ratio = (new_log_prob - old_log_prob).exp()
    return torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
