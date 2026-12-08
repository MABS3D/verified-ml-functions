import math
import unittest

import torch
from torch.testing import assert_close

from Papers.MechanisticLoops.pytorch.loops import (
    TransformerBlock, attention, attention_bound, column_concentration,
    limiting_behavior, logit_lens, mean_row_entropy, mixing_score, phase_cosine,
    sink_rate, sink_score, spectral_radius, trace_loops, update_state,
)


class MechanisticLoopTests(unittest.TestCase):
    def test_distinct_phase_fixed_points_and_shared_layers(self):
        x = torch.tensor([[[2.]]])
        a = lambda p: p + 3
        b = lambda p: p - 3
        states = trace_loops((a, b), x, 4)
        assert_close(states[:, 0], (x + 3).expand_as(states[:, 0]))
        assert_close(states[:, 1], x.expand_as(states[:, 1]))
        assert_close(trace_loops((b, a), x + 3, 4)[:, -1], (x + 3).expand_as(states[:, 0]))
        assert_close(phase_cosine(states), torch.ones_like(states[..., 0]))

    def test_attention_equation_and_bound(self):
        x = torch.tensor([[1., 0.], [1., 2.], [0., 1.]], dtype=torch.float64)
        wq = torch.tensor([[1., 0.], [1., 1.]], dtype=x.dtype)
        wk = torch.tensor([[0., 1.], [1., 1.]], dtype=x.dtype)
        wv = torch.eye(2, dtype=x.dtype)
        y = x + .01
        value, pattern = attention(x, wq, wk, wv)
        expected = ((x @ (wq @ wk.mT) @ x.mT) / math.sqrt(2)).masked_fill(
            ~torch.ones(3, 3, dtype=torch.bool).tril(), -torch.inf).softmax(-1)
        assert_close(pattern, expected)
        assert_close(value, expected @ x)
        other = attention(y, wq, wk, wv)[1]
        self.assertLessEqual(torch.linalg.matrix_norm(pattern - other), attention_bound(x, y, wq, wk))

    def check_metrics(self, device):
        causal = torch.ones((4, 4), dtype=torch.float64, device=device).tril()
        uniform = causal / causal.sum(-1, keepdim=True)
        identity = torch.eye(4, dtype=causal.dtype, device=device)
        sink = torch.zeros_like(identity)
        sink[:, 0] = 1
        assert_close(mixing_score(uniform), causal.new_tensor(1))
        assert_close(mixing_score(identity), causal.new_tensor(0))
        assert_close(sink_score(sink), causal.new_tensor(1))
        assert_close(sink_rate(torch.stack((identity, sink))), causal.new_tensor(.5))
        assert_close(column_concentration(sink), causal.new_tensor(1))
        assert_close(column_concentration(identity), causal.new_tensor(0))
        assert_close(mean_row_entropy(uniform), torch.arange(1, 5, device=device, dtype=causal.dtype).log().mean())

    def test_entropy_and_sink_metrics(self):
        self.check_metrics("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_metrics(self):
        self.check_metrics("cuda")

    def test_four_norm_block_injection_and_logit_lens(self):
        identity = torch.nn.Identity()
        block = TransformerBlock(lambda x: x, lambda x: 2 * x, norms=[identity] * 4)
        x = torch.ones(1, 2, 1)
        out = trace_loops((block,), x, 2, embedding=x, injection=lambda z: z.sum(-1, keepdim=True))
        assert_close(out[0, 0], 12 * x)
        assert_close(out[1, 0], 78 * x)
        assert_close(logit_lens(out, identity, lambda z: 2 * z), 2 * out)

    def test_linearized_dynamics_can_differ_from_full_dynamics(self):
        matrix = torch.diag(torch.tensor([.25, .75]))
        assert_close(spectral_radius(matrix), torch.tensor(.75))
        state = torch.ones(2)
        out = update_state(state, state, torch.zeros_like(matrix), torch.zeros_like(matrix), lambda x, _: 2 * x)
        assert_close(out, 2 * state)

    def test_orbit_slider_and_fixed_point_heuristic(self):
        t = torch.arange(128, dtype=torch.float64)
        series = torch.stack((torch.ones_like(t), .7 + .1 * (t * math.tau / 16).sin(),
                              .55 + .001 * t, torch.full_like(t, .7)))
        result = limiting_behavior(series)
        self.assertEqual(result.label.tolist(), [0, 1, 2, 3])
        self.assertAlmostEqual(result.frequency[1].item(), 1 / 16)
