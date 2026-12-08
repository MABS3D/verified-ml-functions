import itertools
import math
import unittest

import torch
from torch.testing import assert_close

from Papers.HRMerge.pytorch.diagnostics import (
    bernstein_penalty, bottom_quartile, confidence_log, discordant_counts,
    empirical_disagreement, exact_two_sided_binomial, paired_difference,
    recoverability, recovery_to_damage, spearman, spearman_permutation_p,
    stratified_interval, transfer_slack,
)
from Papers.HRMerge.pytorch.merge import (
    VALIDATION_MARGIN, calibrate_temperature, effective_strength, fixed_merge,
    fixed_round_two_direction, headroom, headroom_weights, hr_merge, isotropize_direction, lora_update,
    normalized_accuracy, patched_model, task_arithmetic, task_vectors, top_residual_mask,
)


class HRMergeTests(unittest.TestCase):
    def test_headroom_clamp_and_uniform_fallback(self):
        expert = torch.tensor([.8, .8, .8], dtype=torch.float64)
        actual = torch.tensor([.4, .8, .9], dtype=expert.dtype)
        assert_close(headroom(expert, actual), expert.new_tensor([.5, 0., 0.]))
        assert_close(headroom_weights(expert, 1.4), torch.ones_like(expert))
        assert_close(normalized_accuracy(expert, actual), (actual / expert).mean())

    def test_population_std_matches_the_published_qnli_weight(self):
        gaps = torch.tensor([.078, .061, .069, .160, .031, .022], dtype=torch.float64)
        weights = headroom_weights(gaps, 1.4)
        self.assertAlmostEqual(weights[3].item(), 3.07, places=2)
        assert_close(weights.sum(), gaps.new_tensor(6.))
        self.assertEqual(weights.argmax().item(), 3)

    def check_operator_and_selection(self, device):
        backbone = torch.zeros(2, dtype=torch.float64, device=device)
        experts = backbone.new_tensor([[2., 0.], [0., 2.]])
        deltas = task_vectors(backbone, experts)
        expected_base = backbone.new_ones(2)
        expected_gaps = backbone.new_tensor([.6, .1])
        weights = headroom_weights(expected_gaps, 1.4)

        calls = []

        def remerge(weighted_residuals):
            calls.append(weighted_residuals.clone())
            return weighted_residuals.amax(dim=0)

        def validate(model):
            u = model[0] - 1
            return torch.stack((.4 + .25 * u, .9 - .05 * u))

        result = hr_merge(backbone, deltas, task_arithmetic, base_scale=.5, validate=validate,
                          expert_validation=[1., 1.], strengths=(0., .5, 1.),
                          refinement_merge=remerge)
        self.assertEqual(len(calls), 1)
        expected_residuals = (deltas - expected_base) * weights[:, None]
        assert_close(calls[0], expected_residuals)
        assert_close(result.base, expected_base)
        assert_close(result.direction, expected_residuals.amax(dim=0))
        assert_close(result.model, expected_base + result.direction)
        assert_close(result.gaps, expected_gaps)
        self.assertEqual(result.strength, 1.)
        self.assertGreater(result.validation_score, result.base_score)
        self.assertEqual(len(result.evaluations), 3)

    def test_remerge_and_selection(self):
        self.check_operator_and_selection("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_remerge_and_selection(self):
        self.check_operator_and_selection("cuda")

    def test_zero_on_ties_patience_and_margin(self):
        backbone = torch.zeros(1, dtype=torch.float64)
        vectors = backbone.new_tensor([[2.], [0.]])

        def validate(model):
            return [.8, .8]

        result = hr_merge(backbone, vectors, task_arithmetic, base_scale=0., validate=validate,
                          expert_validation=[1., 1.], strengths=(0., .1, .2, .3, .4), patience=3)
        self.assertEqual(result.strength, 0.)
        self.assertIs(result.model, result.base)
        self.assertEqual(tuple(a for a, _ in result.evaluations), (0., .1, .2, .3))
        result = hr_merge(backbone, vectors, task_arithmetic, base_scale=0.,
                          validate=lambda x: [.8 + .0001 * x.item(), .8],
                          expert_validation=[1., 1.], strengths=(1.,), margin=VALIDATION_MARGIN)
        self.assertEqual(result.strength, 0.)
        self.assertGreater(result.evaluations[-1][1], result.base_score)

    def test_construction_split_and_cached_selection_baseline(self):
        base = torch.zeros(1, dtype=torch.float64)
        evaluations = []

        def selection(model):
            evaluations.append(model.item())
            return [.9, .65]

        result = hr_merge(base, base.new_tensor([[1.], [1.]]), task_arithmetic, base_scale=0.,
                          validate=selection, expert_validation=[1., 1.], strengths=(.1,),
                          base_validation=[.9, .65], construction_validate=lambda x: [.2, .9])
        assert_close(result.gaps, base.new_tensor([.8, .1]))
        self.assertEqual(len(evaluations), 1)
        self.assertEqual(result.strength, 0.)

    def test_temperature_calibration_and_top_coordinates(self):
        cells = [(1., lambda c, a: 1.0001),
                 (1., lambda c, a: 1. + a * (.02 - abs(c - .3) / 10))]
        self.assertEqual(calibrate_temperature(cells, (.1, .3, .5), (0., 1.)), .3)
        self.assertIsNone(calibrate_temperature(cells[:1], (.1,), (1.,)))
        residual = torch.tensor([3., -3., 2., 1.])
        assert_close(top_residual_mask(residual, 25), torch.tensor([True, False, False, False]))
        assert_close(patched_model(torch.ones_like(residual), residual, 50),
                     torch.tensor([4., -2., 1., 1.]))

    def test_fixed_coefficient_second_round(self):
        residuals = torch.tensor([[2., -1.], [0., 3.], [-1., 1.]], dtype=torch.float64)
        weights = residuals.new_tensor([1.2, .8, 1.])
        coefficients = residuals.new_tensor([.5, .25, 1.])
        combined = weights * coefficients
        first = fixed_merge(residuals, combined)
        first_strength, second_strength = .2, .3
        direct_second = fixed_merge(residuals - first_strength * first, combined)
        closed_second = fixed_round_two_direction(residuals, weights, coefficients, first_strength)
        assert_close(direct_second, closed_second)
        assert_close(first_strength * first + second_strength * closed_second,
                     effective_strength(first_strength, second_strength, combined.sum()) * first)
        assert_close(lora_update(residuals[:, :1], residuals[:1], .5),
                     .5 * residuals[:, :1] * residuals[:1])

    def test_isotropize_direction(self):
        direction = torch.diag(torch.tensor([3., 1.], dtype=torch.float64))
        assert_close(isotropize_direction(direction), 2 * torch.eye(2, dtype=direction.dtype))


class HRMergeDiagnosticsTests(unittest.TestCase):
    def test_prediction_disagreement_and_paired_variance(self):
        base = torch.tensor([0, 1, 2, 4])
        candidate = torch.tensor([1, 1, 0, 3])
        labels = torch.tensor([1, 1, 2, 0])
        paired = paired_difference(base, candidate, labels)
        rate = empirical_disagreement(base, candidate).item()
        assert_close(paired, torch.tensor([1., 0., -1., 0.], dtype=torch.float64))
        self.assertEqual(rate, .75)
        self.assertEqual(discordant_counts(base == labels, candidate == labels), (1, 1))
        self.assertLessEqual(paired.var(unbiased=True).item(), len(paired) * rate / (len(paired) - 1))
        log_factor = confidence_log(18900, .05)
        self.assertLessEqual(bernstein_penalty(4, paired.var(unbiased=True).item(), log_factor),
                             transfer_slack(4, rate, log_factor))

    def test_exact_p_values_and_task_summaries(self):
        self.assertEqual(exact_two_sided_binomial(9, 0), 1 / 256)
        self.assertEqual(exact_two_sided_binomial(0, 0), 1.)
        self.assertEqual(exact_two_sided_binomial(3, 1), .625)
        self.assertAlmostEqual(recoverability(1., .8, .95), .75)
        matrix = torch.tensor([[1., -2., -1.], [-2., 4., -2.], [-1., -1., 2.]])
        assert_close(recovery_to_damage(matrix), torch.tensor([2 / 3, 2., 2.]))
        assert_close(bottom_quartile(torch.tensor([.8, .4, .9, .3, 1.])), torch.tensor(.35))
        x = torch.tensor([1., 1., 2.])
        y = torch.tensor([2., 2., 1.])
        self.assertEqual(spearman(x, y).item(), -1.)
        self.assertAlmostEqual(spearman_permutation_p(x, y, itertools.permutations(range(3))), 1 / 3)

    def test_task_stratified_interval(self):
        a = [1., -1.]
        b = [0., 1., 0., 1.]
        center, low, high = stratified_interval((a, b), [1., .5], critical_value=1.)
        self.assertAlmostEqual(center.item(), .5)
        se = math.sqrt(1 + 1 / 3) / 2
        self.assertAlmostEqual(low.item(), .5 - se)
        self.assertAlmostEqual(high.item(), .5 + se)
