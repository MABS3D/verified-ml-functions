import torch
from torch.testing import assert_close

from Papers.SelfDistilledRLVR.pytorch.objective import (
    group_advantage, mixed_credit, mixing_coefficient, printed_objective,
    refresh_teacher, rlsd_grpo_loss, score_loss,
)
from Papers.SelfDistilledRLVR.pytorch.rlsd import kl_decomposition
from Papers.SelfDistilledRLVR.pytorch.rlsd_theory import score_statistics


def test_group_and_schedule():
    a = group_advantage(torch.tensor([[0, 1], [1, 1]]))
    assert_close(a, torch.tensor([[-1., 1.], [0., 0.]]))
    assert [mixing_coefficient(i) for i in (0, 25, 50, 80)] == [.5, .25, 0., 0.]


def test_frozen_teacher_is_refreshed_every_ten_steps():
    student = torch.nn.Linear(2, 2)
    teacher = torch.nn.Linear(2, 2)
    assert refresh_teacher(teacher, student, 0)
    frozen = teacher.weight.detach().clone()
    with torch.no_grad():
        student.weight.add_(1)
    assert not refresh_teacher(teacher, student, 9)
    assert_close(teacher.weight, frozen)
    assert refresh_teacher(teacher, student, 10)
    assert_close(teacher.weight, student.weight)
    assert not teacher.training and not teacher.weight.requires_grad and student.weight.requires_grad


def test_detached_mixed_credit_sign_and_bounds():
    a = torch.tensor([[-1., 1., 0.]])
    teacher = torch.tensor([[[-100., 0.], [0., -100.], [0., 0.]]], requires_grad=True)
    student = torch.full_like(teacher, -10., requires_grad=True)
    mask = torch.ones_like(teacher, dtype=torch.bool)
    result = mixed_credit(a, teacher, student, mask, mix=.5)
    assert_close(result, torch.tensor([[[-1.1, -.9], [1.1, .9], [0., 0.]]]))
    assert not result.requires_grad
    assert not printed_objective(teacher.exp(), a, mask).requires_grad


def test_asymmetric_clips_and_pad_values():
    new = torch.tensor([[[0.5, float("nan")], [0.8, 0.2]]], requires_grad=True)
    old = torch.zeros_like(new, requires_grad=True)
    teacher = torch.zeros_like(new, requires_grad=True)
    student = torch.zeros_like(new, requires_grad=True)
    valid = torch.tensor([[[True, False], [True, True]]])
    rewards = torch.tensor([[0., 1.]])
    actual = rlsd_grpo_loss(new, old, teacher, student, rewards, valid)
    expected = -(torch.tensor(1.28) + torch.tensor(.2).exp()) / 4 + torch.tensor(.5).exp() / 2
    assert_close(actual, expected)
    actual.backward()
    assert_close(new.grad, torch.tensor([[[torch.tensor(.5).exp() / 2, 0.],
                                         [0., -torch.tensor(.2).exp() / 4]]]))
    assert old.grad is None and teacher.grad is None and student.grad is None


def test_same_sign_changes_aggregate_direction():
    params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    logp = -2 + params.view(1, 2)
    mask = torch.ones_like(logp, dtype=torch.bool)
    a = torch.ones(1, dtype=torch.float64)
    teacher = logp.detach() + torch.tensor([[0., 2.]], dtype=torch.float64)
    weighted = mixed_credit(a, teacher, logp, mask, mix=1)
    base = torch.autograd.grad(score_loss(logp, a.expand_as(logp), mask), params, retain_graph=True)[0]
    changed = torch.autograd.grad(score_loss(logp, weighted, mask), params)[0]
    assert_close(base, torch.tensor([-.5, -.5], dtype=torch.float64))
    assert_close(changed, torch.tensor([-.5, -.6], dtype=torch.float64))
    assert not torch.isclose(base[0] * changed[1], base[1] * changed[0])


def test_teacher_information_can_be_in_score_nullspace():
    teachers = torch.tensor([[.4, .1, .5], [.1, .4, .5]], dtype=torch.float64)
    w = torch.tensor([.5, .5], dtype=torch.float64)
    scores = torch.tensor([[1.], [1.], [-1.]], dtype=torch.float64)
    _, information, _ = kl_decomposition(teachers, w, w @ teachers)
    _, _, deviation, variance, _ = score_statistics(teachers, w, scores)
    assert information > 0
    assert_close(deviation, torch.zeros_like(deviation))
    assert_close(variance, torch.zeros_like(variance))
