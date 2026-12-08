"""LEAD on a prepared on-policy batch, using the caller's token scorer."""

import copy
from dataclasses import dataclass

import torch
from torch import Tensor

from Papers.SelfDistilledRLVR.pytorch.objective import group_advantage
from Papers.SelfDistilledRLVR.pytorch.rlsd_theory import policy_surrogate


def opsd_kl(student_logits, teacher_logits):
    """Value of Eq. (3), with KL in the student-to-teacher direction."""
    student = student_logits.log_softmax(dim=-1)
    teacher = teacher_logits.detach().log_softmax(dim=-1)
    return (student.exp() * (student - teacher)).sum(dim=-1)


def opsd_loss(student_logits, teacher_logits, valid):
    """Eq. (3) with a frozen teacher and per-response reduction."""
    valid = valid.bool()
    student = torch.where(valid[..., None], student_logits, 0)
    teacher = torch.where(valid[..., None], teacher_logits, 0)
    kl = opsd_kl(student, teacher)
    return (kl.sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)).mean()


def first_order_terms(advantage, rollout_scores, privileged_score, index):
    """Return Proposition 1's self and cross coefficients before multiplying by η."""
    terms = (rollout_scores * privileged_score).sum(dim=-1) * advantage
    own = terms[index]
    return own, torch.cat((terms[:index], terms[index + 1:])).sum()


def virtual_teacher(model, optimizer, loss, *, rate=1e-5, beta1=None, enabled=True):
    """Run one optimizer step on an independent copy including optimizer statistics."""
    if rate < 0 or (beta1 is not None and not 0 <= beta1 < 1):
        raise ValueError("invalid virtual optimizer settings")
    if not enabled:
        return copy.deepcopy(model).requires_grad_(False).eval()
    model_ids = {id(p) for p in model.parameters()}
    if any(id(p) not in model_ids for group in optimizer.param_groups for p in group["params"]):
        raise ValueError("the optimizer must manage parameters of the supplied model")
    teacher, virtual_optimizer = copy.deepcopy((model, optimizer))
    for group in virtual_optimizer.param_groups:
        group["lr"] = rate
        if beta1 is not None and "betas" in group:
            group["betas"] = (beta1, group["betas"][1])
    with torch.enable_grad():
        virtual_optimizer.zero_grad(set_to_none=True)
        loss(teacher).backward()
        virtual_optimizer.step()
        virtual_optimizer.zero_grad(set_to_none=True)
    return teacher.requires_grad_(False).eval()


def _half_mask(rewards, left):
    if rewards.ndim != 2 or not rewards.shape[0] or rewards.shape[1] < 2 or rewards.shape[1] % 2:
        raise ValueError("rewards must be [questions, even rollout count >= 2]")
    if left is None:
        left = torch.arange(rewards.shape[1], device=rewards.device) < rewards.shape[1] // 2
        return left.expand_as(rewards)
    if left.dtype != torch.bool or left.shape != rewards.shape or left.device != rewards.device:
        raise ValueError("left must be a boolean mask on the rollout grid")
    if not (left.sum(dim=-1) == rewards.shape[1] // 2).all():
        raise ValueError("each question must contribute equally to both halves")
    return left


def _grpo(new, old, credit, valid, eps):
    return policy_surrogate(torch.where(valid, new, 0), torch.where(valid, old, 0),
                            torch.where(valid, credit, 0), valid, eps)


@torch.no_grad()
def normalized_evidence(gap, valid, c=3.0):
    """Eq. (8), using the population SD over all scored tokens in the batch."""
    if not c > 0 or gap.shape != valid.shape:
        raise ValueError("expected positive clip and aligned mask")
    if gap.dtype not in (torch.float32, torch.float64):
        gap = gap.float()
    valid = valid.bool()
    count = valid.sum().clamp_min(1)
    mean = torch.where(valid, gap, 0).sum() / count
    centered = torch.where(valid, gap - mean, 0)
    sd = (centered.square().sum() / count).sqrt()
    return (centered / (sd + 1e-6)).clamp(-c, c)


@torch.no_grad()
def harmonious_credit(advantage, evidence, *, c=3.0, amplify=0.1, suppress=0.3):
    """Eqs. (9)–(11) for already clipped evidence and broadcastable advantages."""
    if not c > 0 or not amplify >= 0 or not 0 <= suppress <= 1:
        raise ValueError("invalid modulation parameters")
    magnitude = evidence.abs().clamp_max(c) / c
    both_positive = (advantage > 0) & (evidence > 0)
    disagree = ((advantage > 0) & (evidence < 0)) | ((advantage < 0) & (evidence > 0))
    weight = torch.where(both_positive, 1 + amplify * magnitude,
                         torch.where(disagree, 1 - suppress * magnitude, 1))
    return advantage * weight, weight


def suppression_at(progress, initial=0.3):
    if not 0 <= progress <= 1 or not 0 <= initial <= 1:
        raise ValueError("progress and initial suppression must be in [0, 1]")
    return initial * max(0, 1 - progress / 0.7)


@dataclass(frozen=True)
class LeadLoss:
    loss: Tensor
    gap: Tensor
    evidence: Tensor
    weight: Tensor
    credit: Tensor


def lead_loss(model, optimizer, scorer, rewards, old_logp, valid, *, left=None, step=0,
              progress=0.0, warmup_steps=10, rate=1e-5, beta1=0.7, eps=0.2,
              c=3.0, amplify=0.1, suppress=0.3):
    """Assemble the LEAD loss. The caller performs the actual outer optimizer step.

    scorer(model, selection, privileged) returns [selected rollouts, tokens] in
    boolean-index order. It reads the same sampled token IDs in both modes.
    """
    left = _half_mask(rewards, left)
    if (valid.ndim != 3 or old_logp.shape != valid.shape or valid.shape[:2] != rewards.shape
            or step < 0 or warmup_steps < 0 or not 0 <= eps < 1):
        raise ValueError("expected aligned [questions, rollouts, tokens] and valid schedule")
    valid = valid.bool()
    old_logp = old_logp.detach()
    suppression = suppression_at(progress, suppress)
    advantage = group_advantage(rewards)
    nominal = advantage[..., None].expand_as(old_logp)
    teacher_logp = torch.zeros_like(old_logp)
    for source in (left, ~left):
        def inner(teacher):
            return _grpo(scorer(teacher, source, False), old_logp[source], nominal[source],
                         valid[source], eps)

        teacher = virtual_teacher(model, optimizer, inner, rate=rate, beta1=beta1,
                                  enabled=step >= warmup_steps)
        with torch.no_grad():
            teacher_logp[~source] = scorer(teacher, ~source, True).to(teacher_logp)
        del teacher

    live = scorer(model, torch.ones_like(left), False).reshape_as(old_logp)
    with torch.no_grad():
        gap = torch.where(valid, teacher_logp - live.detach(), 0)
        evidence = normalized_evidence(gap, valid, c)
        credit, weight = harmonious_credit(nominal, evidence, c=c, amplify=amplify, suppress=suppression)
    return LeadLoss(_grpo(live, old_logp, credit, valid, eps), gap, evidence, weight, credit)
