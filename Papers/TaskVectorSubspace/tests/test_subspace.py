import unittest

import torch

from Papers.TaskVectorSubspace.pytorch.subspace import (
    coefficient_gradient, jensen_shannon, l2_sp, layer_wise, project_update,
    pseudo_label_loss, sample_candidates, task_wise,
)


class TaskVectorSubspaceTest(unittest.TestCase):
    def test_subspace_gradient_matches_autograd(self):
        base = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
        vectors = torch.tensor([[1.0, 0.0, 3.0], [2.0, 1.0, -1.0]], dtype=base.dtype)
        coefficients = torch.tensor([0.25, 0.5], dtype=base.dtype, requires_grad=True)
        weight = task_wise(base, vectors, coefficients)
        loss = weight.square().sum()
        (gradient,) = torch.autograd.grad(loss, coefficients)
        torch.testing.assert_close(gradient, coefficient_gradient(vectors, 2 * weight))
        actual = layer_wise({"layer": base}, {"layer": vectors}, {"layer": coefficients})
        torch.testing.assert_close(actual["layer"], weight)

    def test_rank_deficient_projection_and_s_randopt_intervals(self):
        vectors = torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.float64)
        displacement = torch.tensor([3.0, -2.0], dtype=vectors.dtype)
        parallel, normal = project_update(vectors, displacement)
        torch.testing.assert_close(parallel + normal, displacement)
        torch.testing.assert_close(vectors @ normal, torch.zeros(2, dtype=vectors.dtype))
        candidates = sample_candidates(
            displacement * 0, vectors, normal, alpha=0.1, beta=0.01, count=64,
            generator=torch.Generator().manual_seed(7),
        )
        self.assertTrue((candidates[:, 0].abs() <= 0.3).all().item())
        self.assertTrue(((candidates[:, 1] >= -0.02) & (candidates[:, 1] <= 0)).all().item())

    def test_pseudo_labels_and_regularized_loss(self):
        logits = torch.tensor([[1.0, -2.0], [-1.0, 2.0]], dtype=torch.float64)
        torch.testing.assert_close(pseudo_label_loss(logits, logits, hard=True),
                                   torch.nn.functional.cross_entropy(logits, logits.argmax(-1)))
        torch.testing.assert_close(jensen_shannon(logits.softmax(-1), logits.softmax(-1)),
                                   torch.zeros(2, dtype=logits.dtype))
        torch.testing.assert_close(l2_sp(logits, logits), logits.new_zeros(()))
