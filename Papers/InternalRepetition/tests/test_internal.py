import unittest

import torch

from Papers.InternalRepetition.pytorch.internal import (
    conditional_risks, document_pools, duplicate_covariance, equivalent_metrics, gaussian_loss,
    no_repetition_loss, ols_alias, repeated_grams, target_pools, training_budget,
)


class InternalRepetitionTest(unittest.TestCase):
    def test_compute_round_trip_and_pool_budgets(self):
        tokens, compute = training_budget(34e6, 1.0)
        self.assertEqual(tokens, 680e6)
        self.assertEqual(compute, 120 * (34e6) ** 2)
        pool, fresh = target_pools(tokens, 0.1, 4)
        self.assertEqual(4 * pool + fresh, tokens)
        values = torch.tensor([1e16, 1e17, 1e18, 1e20], dtype=torch.float64)
        recovered, gain, loss = equivalent_metrics(no_repetition_loss(values), values)
        torch.testing.assert_close(recovered, values)
        torch.testing.assert_close(gain, torch.ones_like(values))
        torch.testing.assert_close(loss, torch.zeros_like(values))

    def test_gaussian_peak_and_whole_document_boundaries(self):
        center = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        curve = gaussian_loss(center, base=2.0, amplitude=0.5, center=2.0, width=0.7)
        self.assertEqual(int(curve.argmax()), 1)
        repeated, fresh = document_pools([3, 5, 4, 0, 6, 2], 4, 10)
        self.assertEqual(list(repeated), [0, 1])
        self.assertEqual(list(fresh), [2, 3, 4])
        with self.assertRaises(ValueError):
            document_pools([1, 2], 3, 2)

    def test_block_covariance_risks_equal_expanded_matrix_algebra(self):
        unique = torch.tensor([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]], dtype=torch.float64)
        repeated = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=unique.dtype)
        copies = 3
        x = torch.cat((unique, repeated.repeat_interleave(copies, dim=0)))
        cov = duplicate_covariance(len(unique), len(repeated), copies, dtype=x.dtype)
        gram, noise_gram = repeated_grams(unique, repeated, copies)
        torch.testing.assert_close(gram, x.mT @ x)
        torch.testing.assert_close(noise_gram, x.mT @ cov @ x)
        inverse = torch.linalg.inv(gram)
        hat = x @ inverse @ x.mT
        energy = 0.7
        train, test = conditional_risks(unique, repeated, copies, energy)
        torch.testing.assert_close(train, energy * torch.trace((torch.eye(len(x)) - hat) @ cov) / len(x))
        torch.testing.assert_close(test, energy * (1 + torch.trace(inverse @ x.mT @ cov @ x @ inverse)))

    def test_aliasing_matches_ols_on_actual_duplicate_rows(self):
        unique = torch.eye(2, dtype=torch.float64)
        repeated = torch.tensor([[2.0, -1.0]], dtype=unique.dtype)
        z_u, z_d = unique.new_tensor([0.2, 0.4]), unique.new_tensor([1.0])
        x = torch.cat((unique, repeated.repeat(4, 1)))
        z = torch.cat((z_u, z_d.repeat(4)))
        torch.testing.assert_close(ols_alias(unique, repeated, 4, z_u, z_d),
                                   torch.linalg.lstsq(x, z).solution)
