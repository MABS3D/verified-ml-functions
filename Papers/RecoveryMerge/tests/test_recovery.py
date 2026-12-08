import unittest

import torch

from Papers.RecoveryMerge.pytorch.recovery import (
    ace_reconstruct, ace_system, da_stat, df_stat, fisher_merge, iso_cts_merge, normal_system,
    paired_bootstrap_gain, quadratic_objective, reconstruct, recovery_score, recovery_weights,
    ties_merge, tsv_merge,
)


class RecoveryMergeTest(unittest.TestCase):
    def test_binary_and_continuous_recovery_scores(self):
        expert = torch.tensor([[True, True, True, False], [True, False, False, False]])
        reference = torch.tensor([[False, False, True, True], [True, True, False, False]])
        score = recovery_score(expert, reference)
        torch.testing.assert_close(score, torch.tensor([0.5, 0.25]))
        torch.testing.assert_close(recovery_score(expert.float(), reference.float()), score)
        weights = recovery_weights(score, 1.0)
        torch.testing.assert_close(weights, torch.tensor([4 / 3, 2 / 3]))
        torch.testing.assert_close(recovery_weights(score, 0.0), torch.ones(2))

    def test_disjoint_mean_and_fisher_denominators(self):
        entries = torch.tensor([[2.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
        q = entries.new_tensor([0.1, 1.9])
        torch.testing.assert_close(ties_merge(entries, q, mean=True), entries[0])
        q = entries.new_tensor([0.5, 1.5])
        experts = entries.new_tensor([[1.0, 3.0], [5.0, 7.0]])
        fisher = torch.ones_like(experts)
        torch.testing.assert_close(fisher_merge(experts, fisher, q, normalize=True),
                                   entries.new_tensor([4.0, 6.0]))

    def test_ridge_system_and_data_statistics(self):
        targets = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], dtype=torch.float64)
        q = targets.new_tensor([0.5, 1.5])
        statistics = df_stat(targets) + da_stat(targets)
        anchor = torch.zeros_like(targets[0])
        solved = reconstruct(targets, statistics, q, anchor, ridge=0.3)
        system, rhs = normal_system(targets, statistics, q, anchor, ridge=0.3)
        torch.testing.assert_close(solved @ system, rhs)
        better = quadratic_objective(solved, targets, statistics, q, anchor, 0.3)
        worse = quadratic_objective(solved + 0.1, targets, statistics, q, anchor, 0.3)
        self.assertLess(float(better), float(worse))

    def test_spectral_and_corrected_solver(self):
        update = torch.tensor([[3.0, 1.0], [0.0, 2.0]], dtype=torch.float64)
        torch.testing.assert_close(tsv_merge(update[None], [1.0]), update)
        vectors = torch.stack([update, 2 * update])
        torch.testing.assert_close(iso_cts_merge(vectors, [0.3, 1.7], 1.0),
                                   iso_cts_merge(vectors, [1.0, 1.0], 1.0))
        system, rhs, direction = ace_system(vectors, [1.0, 1.0], 0.1, False)
        self.assertIsNone(direction)
        torch.testing.assert_close(ace_reconstruct(vectors, [1.0, 1.0], 0.1, False, 1) @ system, rhs)

    def test_paired_resampling_recomputes_tail(self):
        expert = [torch.ones(2, dtype=torch.float64)] * 5
        native = [torch.tensor([0.0, 0.5], dtype=torch.float64)] + [torch.ones(2, dtype=torch.float64)] * 4
        indices = [torch.tensor([0, 0])] * 5
        mean, tail = paired_bootstrap_gain(expert, native, expert, indices)
        torch.testing.assert_close(mean, mean.new_tensor(20))
        torch.testing.assert_close(tail, tail.new_tensor(100))
