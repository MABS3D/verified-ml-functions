import gzip
import math
import unittest
from importlib.util import find_spec

import torch
from torch.testing import assert_close

from Papers.NCA.pytorch.automata import (
    NCARule, compression_ratio, grid_tokens, rollout, sample_complex_nca,
    token_bytes, tokenize_trajectory, transition_probabilities,
)
from Papers.NCA.pytorch.metrics import (
    above_null_heads, attention_distance_from_qk, controlled_inputs, convergence_speed,
    cosine_warmup, expected_attention_distance, mimetic_targets, normalized_choice_score,
    pass_at_k, prefix_matching_score, relative_frequency, remap_token_ids, sequence_nll,
    validation_perplexity, welch, welch_upper_pvalue,
)


class NeuralCellularAutomataTests(unittest.TestCase):
    def check_toroidal_rollout(self, device):
        rng = torch.Generator(device=device).manual_seed(7)
        rule = NCARule(3, 1, 1, device=device, dtype=torch.float64, generator=rng)
        for weight in rule.parameters():
            weight.zero_()
            self.assertFalse(weight.requires_grad)

        # A previous state 1 at the upper-left neighbor makes output state 2 win.
        rule.kernel[0, 1, 0, 0] = 1
        rule.hidden_weight[0, 0] = 1
        rule.output_weight[2, 0] = 2
        rule.output_bias[0] = 1
        start = torch.tensor([[2, 0, 1], [1, 0, 0]], device=device)
        copied = torch.roll(start == 1, shifts=(1, 1), dims=(0, 1))
        logits = rule(start)
        assert_close(logits[..., 2], 2 * copied.to(logits.dtype))
        probabilities = transition_probabilities(logits)
        assert_close(probabilities.sum(dim=-1), torch.ones_like(logits[..., 0]))

        states = rollout(rule, start, 2, generator=rng)
        assert_close(states, torch.stack((start, 2 * copied.long(), torch.zeros_like(start))))

    def test_toroidal_rollout(self):
        self.check_toroidal_rollout("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_rollout_and_tokenization(self):
        self.check_toroidal_rollout("cuda")
        grid = torch.tensor([[1, 2], [3, 4]], device="cuda")
        assert_close(grid_tokens(grid), torch.tensor([4321], device="cuda"))

    def test_patch_order_delimiters_and_context_cap(self):
        grid = torch.tensor([[1, 2, 5, 6], [3, 4, 7, 8]])
        trajectory = torch.stack((grid, torch.zeros_like(grid)))
        assert_close(grid_tokens(grid), torch.tensor([4321, 8765]))
        assert_close(tokenize_trajectory(trajectory, max_tokens=None),
                     torch.tensor([10000, 4321, 8765, 10001, 10000, 0, 0, 10001]))
        assert_close(tokenize_trajectory(trajectory, max_tokens=5),
                     torch.tensor([10000, 4321, 8765, 10001, 10000]))
        assert_close(tokenize_trajectory(trajectory, delimiters=False), torch.tensor([4321, 8765, 0, 0]))

    def test_algorithm_one_accepts_only_strictly_above_the_ratio(self):
        settings = dict(rows=4, cols=6, steps=4, alphabet=3, max_attempts=1)
        sample = sample_complex_nca(**settings, minimum_ratio=0., generator=torch.Generator().manual_seed(3))
        self.assertIsNotNone(sample)
        self.assertEqual(tuple(sample.trajectory.shape), (5, 4, 6))
        self.assertEqual(sample.tokens.numel(), 5 * 2 * 3)
        raw = token_bytes(sample.tokens)
        self.assertEqual(len(raw), 4 * sample.tokens.numel())
        self.assertEqual(sample.ratio, len(gzip.compress(raw, mtime=0)) / len(raw))
        self.assertIsNone(sample_complex_nca(**settings, minimum_ratio=sample.ratio,
                                             generator=torch.Generator().manual_seed(3)))
        self.assertGreater(compression_ratio(b"x"), 1)


class NeuralCellularAutomataMetricsTests(unittest.TestCase):
    def test_autoregressive_loss_perplexity_and_padding_gradient(self):
        logits = torch.tensor([[math.log(3), 0.], [0., math.log(3)], [0., 0.]],
                              dtype=torch.float64, requires_grad=True)
        targets = torch.tensor([0, 1, -100])
        objective = sequence_nll(logits, targets)
        self.assertAlmostEqual(objective.item(), 2 * math.log(4 / 3))
        self.assertAlmostEqual(validation_perplexity(logits, targets).item(), 4 / 3)
        objective.backward()
        assert_close(logits.grad[-1], torch.zeros(2, dtype=logits.dtype))

    def test_transfer_metrics_and_cosine_schedule(self):
        self.assertEqual(convergence_speed(0, 160, 10, 90), 1.6)
        self.assertAlmostEqual(pass_at_k(4, 2, 2), 5 / 6)
        self.assertEqual(pass_at_k(4, 2, 3), 1.)
        self.assertAlmostEqual(normalized_choice_score(.55, 4), .4)
        self.assertEqual(normalized_choice_score(.2, 4), 0)
        self.assertAlmostEqual(cosine_warmup(1., 5, 10, 100), .5)
        self.assertAlmostEqual(cosine_warmup(1., 10, 10, 100), 1.)
        self.assertAlmostEqual(cosine_warmup(1., 55, 10, 100), .5)
        self.assertEqual(cosine_warmup(1., 100, 10, 100), 0.)
        assert_close(relative_frequency(torch.tensor([0, 1, 1, 3]), 4), torch.tensor([.25, .5, 0., .25]))

    def test_attention_distance_and_head_mean(self):
        q = torch.zeros(4, 2, dtype=torch.float64)
        expected = torch.arange(4, dtype=q.dtype) / 2
        assert_close(attention_distance_from_qk(q, q), expected)
        uniform = torch.ones(4, 4, dtype=q.dtype).tril()
        uniform = uniform / uniform.sum(dim=-1, keepdim=True)
        pair = torch.stack((uniform, torch.eye(4, dtype=q.dtype)))
        assert_close(expected_attention_distance(pair, average_heads=True), expected / 2)

    def test_paired_induction_and_null_percentile(self):
        prefix = torch.tensor([2, 7, 6, 8])
        suffix = torch.tensor([0, 4, 1, 3])
        repeated_input, control_input = controlled_inputs(prefix, suffix)
        assert_close(repeated_input, torch.tensor([2, 7, 6, 8, 2, 7, 6, 8]))
        assert_close(control_input, torch.tensor([2, 7, 6, 8, 0, 4, 1, 3]))

        repeated = torch.zeros((2, 2, 8, 8), dtype=torch.float64)
        control = torch.zeros_like(repeated)
        repeated[:, 0, [4, 5, 6], [1, 2, 3]] = .6
        control[:, 0, [4, 5, 6], [1, 2, 3]] = .2
        control[:, 1, [4, 5, 6], [1, 2, 3]] = .1
        repeated[:, :, 7, 4] = 1.
        scores = prefix_matching_score(repeated, control)
        assert_close(scores, repeated.new_tensor([.4, -.1]))
        assert_close(above_null_heads(repeated.new_tensor([0, .3]), scores), torch.tensor([True, False]))

    def test_welch_statistic(self):
        statistic = welch([4, 5, 6, 7], [1, 2, 3, 4])
        self.assertAlmostEqual(statistic.t.item(), 3 / math.sqrt(5 / 6))
        self.assertAlmostEqual(statistic.degrees_of_freedom.item(), 6.)

    @unittest.skipUnless(find_spec("scipy"), "SciPy is optional for the Student-t tail")
    def test_welch_upper_tail(self):
        from scipy.stats import ttest_ind

        a = [4, 5, 6, 7]
        b = [1, 2, 3, 4]
        want = ttest_ind(a, b, equal_var=False, alternative="greater").pvalue
        self.assertAlmostEqual(welch_upper_pvalue(welch(a, b)).item(), float(want))

    def test_per_sequence_relabeling_and_mimetic_product_targets(self):
        assert_close(remap_token_ids(torch.tensor([10, 2, 10, 9, 2])), torch.tensor([0, 1, 0, 2, 1]))
        z = torch.tensor([[1., 2.], [3., 4.]])
        qk, vo = mimetic_targets(z, z, alpha_qk=.5, beta_qk=.2, alpha_vo=.2, beta_vo=.5)
        assert_close(qk, .5 * z + .2 * torch.eye(2))
        assert_close(vo, .2 * z - .5 * torch.eye(2))
