import copy
import unittest

import torch
from torch import nn
from torch.testing import assert_close

from Papers.LEAD.pytorch.lead import (
    first_order_terms, harmonious_credit, lead_loss, normalized_evidence, opsd_loss,
    suppression_at, virtual_teacher,
)


class LeadTests(unittest.TestCase):
    def test_virtual_adamw_uses_history_and_leaves_live_state(self):
        torch.manual_seed(4)
        model = nn.Linear(2, 1, dtype=torch.float64)
        optim = torch.optim.AdamW(model.parameters(), lr=.015)
        x = torch.tensor([[2., -3.]], dtype=torch.float64)
        model(x).square().sum().backward()
        optim.step()
        live = copy.deepcopy(model.state_dict())
        state = copy.deepcopy(optim.state_dict())
        grads = [p.grad.clone() for p in model.parameters()]
        expected, expected_optimizer = copy.deepcopy((model, optim))
        expected_optimizer.param_groups[0]["lr"] = .01
        expected_optimizer.zero_grad()
        (expected(-x) - 1).square().sum().backward()
        expected_optimizer.step()
        actual = virtual_teacher(model, optim, lambda m: (m(-x) - 1).square().sum(), rate=.01)
        assert_close(actual.state_dict(), expected.state_dict())
        assert_close(model.state_dict(), live)
        assert_close(optim.state_dict(), state)
        for p, saved_grad in zip(model.parameters(), grads):
            assert_close(p.grad, saved_grad)
        self.assertTrue(all(not p.requires_grad for p in actual.parameters()))

    def test_first_order_decomposition_matches_directional_derivative(self):
        theta = torch.tensor([.1, -.2], dtype=torch.float64, requires_grad=True)
        v = torch.tensor([[2., 1.], [1., 3.], [-1., 1.]], dtype=torch.float64)
        a = torch.tensor([1., -2., .5], dtype=torch.float64)
        privileged = lambda p: p.exp().sum()
        h, = torch.autograd.grad(privileged(theta), theta)
        own, cross = first_order_terms(a, v, h, 1)
        eta = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        derivative, = torch.autograd.grad(privileged(theta + eta * (a[:, None] * v).sum(0)), eta)
        assert_close(own + cross, derivative)
        assert_close(own, a[1] * (v[1] @ h))

    def test_masked_evidence_and_modulation(self):
        gap = torch.tensor([1., 3., float("nan")])
        ev = normalized_evidence(gap, torch.tensor([True, True, False]), 3.)
        assert_close(ev, torch.tensor([-1., 1., 0.]))
        a = torch.tensor([1., 1., -1., -1., 1., 0.])
        e = torch.tensor([3., -3., 3., -3., 0., 3.])
        out, w = harmonious_credit(a, e)
        assert_close(w, torch.tensor([1.1, .7, .7, 1., 1., 1.]))
        assert_close(out.sign(), a.sign())
        boundary, _ = harmonious_credit(torch.tensor(1.), torch.tensor(-3.), suppress=1)
        self.assertEqual(boundary.item(), 0)
        self.assertAlmostEqual(suppression_at(.35), .15)
        self.assertEqual(suppression_at(.7), 0)

    def test_opsd_kl_and_frozen_teacher(self):
        s = torch.tensor([[[2., 1.]]], requires_grad=True)
        t = torch.tensor([[[1., 2.]]], requires_grad=True)
        loss = opsd_loss(s, t, torch.tensor([[True]]))
        p = s.softmax(-1)
        assert_close(loss, (p * (p.log() - t.log_softmax(-1))).sum())
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertIsNone(t.grad)

    def run_cross_case(self, device):
        model = nn.Linear(1, 1, bias=False, device=device, dtype=torch.float64)
        with torch.no_grad():
            model.weight.zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        x = torch.tensor([[[1.], [2.]]], device=device, dtype=torch.float64)
        rewards = torch.tensor([[0., 1.]], device=device, dtype=torch.float64)
        scores = torch.zeros((1, 2, 1), device=device, dtype=torch.float64)
        valid = torch.ones_like(scores, dtype=torch.bool)
        seen = []

        def scorer(net, selected, privileged):
            seen.append((net is model, selected.cpu().tolist(), privileged))
            return net(x[selected])

        output = lead_loss(model, optimizer, scorer, rewards, scores, valid,
                           step=10, rate=.1, warmup_steps=10)
        self.assertEqual(seen, [
            (False, [[True, False]], False), (False, [[False, True]], True),
            (False, [[False, True]], False), (False, [[True, False]], True),
            (True, [[True, True]], False),
        ])
        assert_close(output.gap.flatten().cpu(), torch.tensor([.2, -.2], dtype=torch.float64))
        self.assertEqual(model.weight.item(), 0)
        self.assertFalse(output.weight.requires_grad)
        output.loss.backward()
        self.assertIsNotNone(model.weight.grad)
        return output.loss.detach().cpu(), model.weight.grad.cpu()

    def test_cross_scoring_with_outer_gradient(self):
        self.run_cross_case("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_cross_scoring_parity(self):
        assert_close(self.run_cross_case("cuda"), self.run_cross_case("cpu"))
