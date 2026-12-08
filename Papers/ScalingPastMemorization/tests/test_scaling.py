import unittest

import torch

from Papers.ScalingPastMemorization.pytorch.scaling import (
    auroc, before_after, centered_log_ratio, cluster_covariance, compute_equivalent_tokens,
    expected_accuracy, least_significant_mask, membership_probability, offset_doublings,
    power_law, probability_gain, staggered_prediction, target_probabilities,
)


class ScalingPastMemorizationTest(unittest.TestCase):
    def test_next_token_alignment_and_numeric_tail_mask(self):
        logits = torch.tensor([[0.0, 0.0], [0.0, 1.0], [10.0, -10.0]], dtype=torch.float64)
        tokens = torch.tensor([0, 1, 0])
        p = target_probabilities(logits, tokens)
        torch.testing.assert_close(p, torch.stack((logits.new_tensor(0.5), logits[1].softmax(0)[0])))
        mask = least_significant_mask(2, [[0, 1], []])
        torch.testing.assert_close(expected_accuracy(p, mask), 100 * p[1])
        torch.testing.assert_close(expected_accuracy(p), 50 * p.sum())

    def test_paired_baseline_is_centered_separately_at_each_checkpoint(self):
        control = torch.zeros(3, 2, dtype=torch.float64)
        treatment = control.new_tensor([[1, 1], [3, 7], [5, 15]])
        zero = torch.tensor([[True, False], [True, True], [False, True]])
        corrected = probability_gain(treatment, control, zero)
        torch.testing.assert_close(corrected, control.new_tensor([[-1, -10], [1, -4], [3, 4]]))
        torch.testing.assert_close((corrected * zero).sum(0), control.new_zeros(2))

    def test_auroc_ties_and_power_law_odds(self):
        positive = torch.tensor([1.0, 2.0], dtype=torch.float64)
        torch.testing.assert_close(auroc(positive, positive.new_tensor([1, 3])),
                                   positive.new_tensor(0.375))
        exponents = dict(alpha=0.25, delta=-0.16, beta=0.46, gamma=-0.18)
        odds = power_law(2.0, 8.0, 500.0, 4.0, 50.0, **exponents)
        p = membership_probability(0.6931471805599453, 8.0, 500.0, 4.0, 50.0, **exponents)
        self.assertAlmostEqual(p / (1 - p), odds)
        self.assertAlmostEqual(offset_doublings(-2.0, 0.5), 4.0)
        self.assertAlmostEqual(compute_equivalent_tokens(3e25, 100e9) / 100e9, 500.0)

    def test_fixed_effects_centering_and_before_after(self):
        tokens = torch.tensor([10.0, 40.0, 200.0], dtype=torch.float64)
        switching = torch.tensor([True, True, False])
        w = tokens.new_tensor([1, 3, 5])
        center = centered_log_ratio(tokens, tokens.new_full((3,), 2), switching, w)
        torch.testing.assert_close((center[switching] * w[switching]).sum(), tokens.new_zeros(()))
        post = torch.tensor([False, True, True])
        fit = staggered_prediction(tokens.new_tensor([5, 7, 7]), 1, switching, post, -2)
        torch.testing.assert_close(fit, tokens.new_tensor([6, 6, 8]))
        torch.testing.assert_close(before_after(fit[0:2], post[0:2]), tokens.new_zeros(()))

    def test_cluster_sandwich_inclusion_exclusion(self):
        design = torch.ones(4, 1, dtype=torch.float64)
        residual = design.new_tensor([-1, -1, 1, 1])
        checkpoint = torch.tensor([0, 0, 1, 1])
        firm = torch.tensor([0, 1, 0, 1])
        torch.testing.assert_close(cluster_covariance(design, residual, checkpoint),
                                   design.new_tensor([[0.5]]))
        torch.testing.assert_close(cluster_covariance(design, residual, checkpoint, firm),
                                   design.new_tensor([[0.25]]))
