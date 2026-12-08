import unittest

import torch

from Papers.HeterogeneousMerge.pytorch.heterogeneous import (
    expand_tensor, interpolate, layer_norm, select_checkpoint, slot_indices,
    swiglu_mlp, truncate_prefix,
)


class HeterogeneousMergeTest(unittest.TestCase):
    def test_scatter_and_prefix_cover_different_coordinates(self):
        source = torch.arange(1, 7, dtype=torch.float64).reshape(2, 3)
        expanded = expand_tensor(source, (5, 6), scale=2)
        rows, cols = slot_indices(2, 5), slot_indices(3, 6)
        torch.testing.assert_close(expanded[rows[:, None], cols], 2 * source)
        self.assertEqual(expanded.count_nonzero().item(), source.numel())
        torch.testing.assert_close(truncate_prefix(expanded, (2, 3)), expanded[:2, :3])
        torch.testing.assert_close(
            truncate_prefix(torch.ones(1), (2,), fallback=torch.zeros(2)),
            torch.tensor([1.0, 0.0]),
        )

    def test_whole_heads_and_neutral_scales(self):
        torch.testing.assert_close(slot_indices(4, 8, group_width=2), torch.tensor([0, 1, 4, 5]))
        torch.testing.assert_close(
            expand_tensor(torch.tensor([2.0, 4.0]), (4,), scale=0.5, fill=1.0),
            torch.tensor([1.0, 1.0, 2.0, 1.0]),
        )

    def test_grid_minimizer_and_anchored_form(self):
        small, truncated = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])
        def build(ratio):
            return interpolate(small, truncated, ratio)
        ratio, checkpoint = select_checkpoint(build, lambda w: (w[0] - 1.04).abs(), (0.01, 0.02, 0.03))
        self.assertEqual(ratio, 0.02)
        torch.testing.assert_close(checkpoint, small + ratio * (truncated - small))

    def test_normalization_and_zero_branch(self):
        x = torch.tensor([[2.0, 4.0]])
        y = layer_norm(x, torch.ones(2), torch.zeros(2), 0.0)
        torch.testing.assert_close(y, torch.tensor([[-1.0, 1.0]]))
        torch.testing.assert_close(swiglu_mlp(x, torch.eye(2), torch.eye(2), torch.zeros(2, 2)),
                                   torch.zeros_like(x))
