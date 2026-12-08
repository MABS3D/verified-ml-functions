import unittest

import torch

from Papers.LongCoTSFT.pytorch.long_cot import (
    first_accuracy_crossing, generation_metrics, response_loss, response_token_accuracy,
    training_grid, update_budget, validation_entropy,
)


class LongCoTSFTTest(unittest.TestCase):
    def test_equal_budgets_and_grid(self):
        self.assertEqual(update_budget(1, 51200), update_budget(128, 400))
        grid = training_grid()
        self.assertEqual(len(grid), 45)
        self.assertIn((256, 200), grid)
        self.assertNotIn((256, 400), grid)

    def test_response_only_loss_and_accuracy(self):
        logits = torch.tensor([[[3.0, 0.0], [0.0, 2.0], [0.0, 2.0]]], dtype=torch.float64)
        targets = torch.tensor([[-100, 1, 0]])
        scored = torch.tensor([[False, True, True]])
        expected = -logits.log_softmax(-1)[0, 1, 1] - logits.log_softmax(-1)[0, 2, 0]
        torch.testing.assert_close(response_loss(logits, targets, scored), expected)
        torch.testing.assert_close(response_loss(logits, targets, scored, reduction="mean"), expected / 2)
        torch.testing.assert_close(response_token_accuracy(logits, targets, scored), torch.tensor(0.5))
        torch.testing.assert_close(validation_entropy(logits, scored), validation_entropy(logits[:, 1:]))

    def test_pass_accuracy_and_termination_have_different_denominators(self):
        correct = torch.tensor([[True, False], [False, False]])
        ended = torch.tensor([[True, True], [False, True]])
        report = generation_metrics(correct, ended)
        torch.testing.assert_close(report["accuracy_at_n"], torch.tensor(0.25))
        torch.testing.assert_close(report["pass_at_n"], torch.tensor(0.5))
        torch.testing.assert_close(report["termination"], torch.tensor(0.75))
        torch.testing.assert_close(report["accuracy_given_termination"], torch.tensor(1 / 3))
        self.assertEqual(int(report["terminated_wrong"]), 2)
        self.assertIsNone(generation_metrics(correct, torch.zeros_like(ended))["accuracy_given_termination"])

    def test_first_threshold_crossing(self):
        self.assertEqual(first_accuracy_crossing(torch.tensor([1, 2, 4, 8]),
                                                torch.tensor([0.3, 0.7, 0.98, 1.0]), 0.95), 4)
