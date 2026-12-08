"""Reproduce the detached RLSD credits and their integration with GRPO."""

import math
import torch

from .rlsd import credit


@torch.no_grad()
def group_advantage(rewards):
    """Equation (1) with population SD and zero credit on a tied group."""
    if not rewards.ndim or rewards.shape[-1] == 0:
        raise ValueError("the last axis must contain a nonempty rollout group")
    if rewards.dtype not in (torch.float32, torch.float64):
        rewards = rewards.float()
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    sd = centered.square().mean(dim=-1, keepdim=True).sqrt()
    return centered / torch.where(sd > 0, sd, 1)


def mixing_coefficient(step, initial=0.5, steps=50):
    if step < 0 or steps < 0 or not 0 <= initial <= 1:
        raise ValueError("invalid mixing schedule")
    return initial * max(0, 1 - step / steps) if steps else 0.0


@torch.no_grad()
def refresh_teacher(teacher, student, step, period=10):
    """Keep a distinct teacher frozen and copy the student's state on refresh steps."""
    if teacher is student or step < 0 or period < 1:
        raise ValueError("use distinct models, a nonnegative step and a positive period")
    teacher.requires_grad_(False)
    teacher.eval()
    if step % period == 0:
        teacher.load_state_dict(student.state_dict())
        return True
    return False


@torch.no_grad()
def mixed_credit(advantage, teacher_logp, student_logp, valid, *, eps=0.2, mix=0.5):
    if not 0 <= mix <= 1:
        raise ValueError("mix must lie in [0, 1]")
    if teacher_logp.shape != valid.shape or student_logp.shape != valid.shape:
        raise ValueError("teacher, student and mask must have the same token shape")
    if advantage.shape != valid.shape[:-1]:
        raise ValueError("one advantage is required per response")
    teacher = torch.where(valid, teacher_logp, 0)
    student = torch.where(valid, student_logp, 0)
    base = advantage.unsqueeze(-1)
    return torch.where(valid, (1 - mix) * base + mix * credit(advantage, teacher, student, eps), 0)


def _per_response(values, valid):
    return torch.where(valid, values, 0).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)


def rlsd_grpo_loss(log_new, log_old, teacher_logp, student_logp, rewards, valid, *,
                   weight_eps=0.2, mix=0.5, ratio_low=0.2, ratio_high=0.28):
    """Minimization form of Eq. (2) with the token credits of Algorithm 1."""
    if log_new.shape != valid.shape or log_old.shape != valid.shape or rewards.shape != valid.shape[:-1]:
        raise ValueError("expected grouped responses with an explicit token axis")
    if not 0 <= ratio_low < 1 or ratio_high < 0:
        raise ValueError("invalid policy ratio clip")
    valid = valid.bool()
    a = mixed_credit(group_advantage(rewards), teacher_logp, student_logp, valid,
                     eps=weight_eps, mix=mix)
    delta = torch.where(valid, log_new, 0) - torch.where(valid, log_old.detach(), 0)
    lo, hi = math.log1p(-ratio_low), math.log1p(ratio_high)
    # For A >= 0, clipping PPO's minimum caps the ratio from above.
    # For A < 0, it caps the ratio from below.
    ratio_log = torch.where(a > 0, delta.clamp(max=hi),
                            torch.where(a < 0, delta.clamp(min=lo), 0))
    return -_per_response(ratio_log.exp() * a, valid).mean()


def score_loss(log_new, detached_credit, valid):
    """Surrogate with the gradient in Eq. (17)/(38) at the sampled rollout."""
    valid = valid.bool()
    logp = torch.where(valid, log_new, 0)
    weights = torch.where(valid, detached_credit.detach(), 0)
    return -_per_response(logp * weights, valid).mean()


@torch.no_grad()
def printed_objective(weight, sequence_advantage, valid, eps=0.2):
    """Literal Equation (16) with rollout and evidence fixed."""
    a = sequence_advantage.unsqueeze(-1)
    term = torch.minimum(weight * a, weight.clamp(1 - eps, 1 + eps) * a)
    return _per_response(term, valid.bool()).mean()
