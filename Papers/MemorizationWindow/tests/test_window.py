import unittest

import torch

from Papers.MemorizationWindow.pytorch.window import (
    fixed_order_positions, generalization_window, observed_memorization,
    observed_retention_window, rollback_gap, safe_reuse, sample_nll,
)


class MemorizationWindowTest(unittest.TestCase):
    def test_persistence_differs_from_last_crossing(self):
        lags = torch.tensor([1, 2, 3])
        gaps = torch.tensor([0.3, 0.02, 0.4])
        self.assertTrue(observed_memorization(lags, gaps, 0.1, 1))
        self.assertFalse(observed_memorization(lags, gaps, 0.1, 3))
        self.assertEqual(observed_retention_window(lags, gaps, 0.1), 3)
        self.assertIsNone(observed_retention_window(lags, gaps, 0.5))

    def test_argmax_and_reuse_conditions(self):
        lags = torch.tensor([0, 100, 200, 300, 400])
        accuracy = torch.tensor([100.0, 3.0, 5.0, 5.0, 10.0])
        self.assertEqual(generalization_window(lags, accuracy, 300), 200)
        self.assertTrue(safe_reuse(200, 240, 200, 10, 10, low_fraction=0.1))
        self.assertFalse(safe_reuse(200, 240, 200, 10, 10, low_fraction=0.0))
        positions = fixed_order_positions(240, 17, 4)
        torch.testing.assert_close(torch.diff(positions), torch.full((3,), 240))

    def test_masked_nll_and_rollback(self):
        logits = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [9.0, -9.0]]])
        targets = torch.tensor([[1, 0, -100]])
        mask = torch.tensor([[True, True, False]])
        loss = sample_nll(logits, targets, mask)
        expected = -logits.log_softmax(-1)[0, 0, 1]
        torch.testing.assert_close(loss, expected[None])
        torch.testing.assert_close(rollback_gap(torch.tensor([2.0, 4.0]), torch.tensor([2.5])),
                                   torch.tensor([0.5]))
