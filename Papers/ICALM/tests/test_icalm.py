import math

import torch

from Papers.ICALM.pytorch.icalm import (
    binomial_pvalue, bonferroni_threshold, brier_score, calibration_counts, clopper_pearson_upper,
    coverage_matched_mask, cumulative_far, deployment_mask, eventual_candidate, expected_calibration_error,
    geometric_answer_probability, multistart_threshold, selective_metrics, total_reward,
)


def test_two_stage_metrics_use_eventual_correctness():
    surfaced = torch.tensor([True, False, True, False])
    first = torch.tensor([True, True, False, False])
    forced = torch.tensor([False, False, True, True])
    confidence = torch.tensor([0.7, 0.0, 0.6, 0.0])
    final, scores = eventual_candidate(surfaced, first, confidence, forced, torch.tensor([0.1, 0.2, 0.3, 0.4]))
    torch.testing.assert_close(final, torch.tensor([True, False, False, True]))
    torch.testing.assert_close(scores, torch.tensor([0.7, 0.2, 0.6, 0.4]))
    assert selective_metrics(surfaced, final) == {
        "coverage": 0.5, "far_answered": 0.5, "far_overall": 0.5, "error_capture": 0.5,
        "correct_retention": 0.5, "informedness": 0,
    }
    torch.testing.assert_close(total_reward(surfaced, final, 1, 2, 0.25), torch.tensor(-0.5))
    torch.testing.assert_close(coverage_matched_mask(surfaced, scores),
                               torch.tensor([True, False, True, False]))
    torch.testing.assert_close(coverage_matched_mask(surfaced, torch.ones_like(scores)),
                               torch.tensor([True, True, False, False]))


def test_calibration_metrics_keep_the_rightmost_endpoint_and_split_at_bin_edges():
    confidence = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    labels = torch.tensor([True, False, True])
    torch.testing.assert_close(brier_score(confidence, labels), confidence.new_tensor(5 / 12))
    torch.testing.assert_close(expected_calibration_error(confidence, labels, bins=2), confidence.new_tensor(0.5))
    log_p = confidence.new_tensor([0.16, 0.25]).log()
    torch.testing.assert_close(geometric_answer_probability(log_p), confidence.new_tensor(0.2))


def test_exact_binomial_tail_used_for_clopper_pearson_inversion():
    upper = clopper_pearson_upper(10, 0, 0.05)
    assert math.isclose(upper, 1 - 0.05 ** (1 / 10), abs_tol=1e-14)
    assert math.isclose(binomial_pvalue(10, 0, upper), 0.05, abs_tol=1e-14)
    assert math.isclose(binomial_pvalue(3, 1, 0.25), 27 / 32, abs_tol=1e-14)
    assert clopper_pearson_upper(3, 3, 0.05) == clopper_pearson_upper(0, 0, 0.05) == 1
    assert binomial_pvalue(0, 0, 0.2) == binomial_pvalue(3, 3, 1) == 1
    assert binomial_pvalue(3, 1, 1) == 0


def test_multistart_stops_at_failure_and_recovers_with_later_start():
    uncertainty = torch.tensor([0.5] * 30 + [0.75] * 20)
    errors = torch.tensor([False] * 30 + [True] * 20)
    grid = (0, 0.5, 0.75)
    size, wrong = calibration_counts(uncertainty, errors, grid)
    torch.testing.assert_close(size, torch.tensor([0, 30, 50]))
    torch.testing.assert_close(wrong, torch.tensor([0, 0, 20]))
    torch.testing.assert_close(cumulative_far(size, wrong), torch.tensor([0.0, 0.0, 0.4]))
    assert bonferroni_threshold(uncertainty, errors, 0.2, grid=grid) == 0.5
    assert multistart_threshold(uncertainty, errors, 0.2, [0], grid=grid) is None
    assert multistart_threshold(uncertainty, errors, 0.2, [0, 1], grid=grid) == 0.5
    torch.testing.assert_close(deployment_mask(1 - uncertainty, 0.5), ~errors)
    assert deployment_mask(torch.tensor([0.9]), 0.1).item()
    assert not deployment_mask(1 - uncertainty, None).any()


def test_cp_and_pvalue_rules_at_unit_target_with_all_errors():
    uncertainty = torch.tensor([0.5])
    errors = torch.tensor([True])
    grid = (0.5, 1)
    assert bonferroni_threshold(uncertainty, errors, 1, grid=grid) == 1
    assert multistart_threshold(uncertainty, errors, 1, [0], grid=grid) is None
