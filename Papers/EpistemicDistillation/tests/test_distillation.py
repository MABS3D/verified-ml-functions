import torch

from Papers.EpistemicDistillation.pytorch.distillation import (
    bias_variance, calibrated_error, fit_calibration, group_drafts, hallucination_metrics,
    osd_loss, sequence_uncertainty, target_bound,
)
from Papers.Shared.pytorch.uncertainty import kl


def test_target_and_draft_decompositions_have_distinct_kl_directions():
    teachers = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64)
    draft = torch.tensor([[0.6, 0.4], [0.4, 0.6]], dtype=teachers.dtype)
    variance, bias, estimate = bias_variance(draft, teachers.mean(0))
    torch.testing.assert_close(estimate, kl(draft, teachers.mean(0)).mean())
    target, penalty, direct = target_bound(teachers, draft.mean(0))
    torch.testing.assert_close(direct, target + penalty)
    assert variance > 0 and bias > 0 and direct > target
    torch.testing.assert_close(group_drafts(torch.stack((draft, teachers))), torch.stack((draft.mean(0), teachers.mean(0))))


def test_osd_minimizer_and_teacher_frozen():
    teacher = torch.tensor([[[3., 1.]], [[0., 2.]]], dtype=torch.float64, requires_grad=True)
    average_logits = teacher.detach().softmax(-1).mean(0).log().requires_grad_()
    loss = osd_loss(teacher, average_logits, mask=torch.tensor([True]))
    loss.backward()
    torch.testing.assert_close(average_logits.grad, torch.zeros_like(average_logits))
    assert teacher.grad is None


def test_hallucination_calibration_metrics():
    values = torch.tensor([[0.1, 0.2, 99], [0.8, 0.9, 1.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    score = sequence_uncertainty(values, mask)
    labels = torch.tensor([False, True])
    weight, bias = fit_calibration(score, labels)
    p = calibrated_error(score, weight, bias)
    auc, ece, brier = hallucination_metrics(p, labels)
    assert auc.item() == 1 and ece < 0.01 and brier < 0.01
