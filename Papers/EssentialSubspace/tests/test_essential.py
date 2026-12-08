import unittest

import torch

from Papers.EssentialSubspace.pytorch.essential import (
    activation_shifts, esd_error_terms, factorize, finalize_layers, merge_layer,
    polar_factor, retained_energy, svd_expected_error,
)


class EssentialSubspaceTest(unittest.TestCase):
    def test_centered_pca_error_has_mean_correction(self):
        update = torch.eye(2, dtype=torch.float64)
        proxy = torch.tensor([[-2.0, 3.0], [2.0, 3.0]], dtype=update.dtype)
        basis, coords, values = factorize(update, proxy, 2)
        torch.testing.assert_close(basis @ coords, update)
        approx = basis[:, :1] @ coords[:1]
        discarded = basis[:, 1:]
        error = activation_shifts(proxy, update - approx).square().sum(-1).mean()
        variance, squared_mean = esd_error_terms(proxy, update, discarded)
        torch.testing.assert_close(variance, values[1])
        torch.testing.assert_close(squared_mean, torch.tensor(9.0, dtype=update.dtype))
        torch.testing.assert_close(error, variance + squared_mean)

    def test_svd_error_agrees_with_direct_functional_error(self):
        update = torch.diag(torch.tensor([3.0, 2.0], dtype=torch.float64))
        proxy = torch.tensor([[2.0, 3.0], [-4.0, 5.0]], dtype=update.dtype)
        _, singular, right = torch.linalg.svd(update)
        approximation = torch.diag(torch.tensor([3.0, 0.0], dtype=update.dtype))
        expected = activation_shifts(proxy, update - approximation).square().sum(-1).mean()
        torch.testing.assert_close(svd_expected_error(proxy, singular[1:], right[1:]), expected)
        torch.testing.assert_close(retained_energy(singular, 1, singular_values=True),
                                   torch.tensor(9 / 13, dtype=update.dtype))

    def test_whitening_polar_and_layer_grouping(self):
        matrix = torch.tensor([[2.0, 1.0], [0.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
        eigen, basis = torch.linalg.eigh(matrix.mT @ matrix)
        inv_root = (basis * eigen.rsqrt()) @ basis.mT
        torch.testing.assert_close(polar_factor(matrix), matrix @ inv_root)
        identity = torch.eye(2, dtype=matrix.dtype)
        base = {key: torch.zeros_like(identity) for key in ("first", "second", "other")}
        merged = finalize_layers(
            base, {"first": identity, "second": 3 * identity, "other": 8 * identity},
            {"first": "attention", "second": "attention", "other": "MLP"}, 2,
        )
        torch.testing.assert_close(merged["first"], 0.5 * identity)
        torch.testing.assert_close(merged["second"], 13.5 * identity)
        torch.testing.assert_close(merged["other"], 16 * identity)

    def test_merged_layer_respects_shapes_and_empty_signal(self):
        proxy = torch.tensor([[1.0, 2.0], [-1.0, -2.0], [4.0, 0.0]])
        update = torch.eye(2)
        merged = merge_layer([update, 2 * update], [proxy, proxy])
        self.assertEqual(merged.shape, update.shape)
        self.assertTrue(torch.isfinite(merged).all().item())
        torch.testing.assert_close(merge_layer([update * 0], [proxy]), update * 0)
