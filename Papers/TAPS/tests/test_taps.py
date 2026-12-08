import math

import torch

from Papers.TAPS.pytorch.taps import (
    accept_by_confidence, accuracy_reward, answer_accuracy, behavioral_decomposition,
    distinguishing_auroc, empirical_aurc,
    p_true, rank_by_confidence, risk_at_matched_coverage, risk_coverage_curve,
    semantic_confidence, truth_rl_reward, vanilla_confidence,
)


def test_transition_counts_and_risk_decomposition():
    before = torch.tensor([False, False, True, True, False, True])
    after = torch.tensor([1, 0, -1, 1, -1, 0])
    result = behavioral_decomposition(before, after)
    assert result == {
        "remaining_errors": 2, "baseline_risk": 0.5, "coverage": 2 / 3, "risk": 0.5,
        "answering_gain": 0, "distinguishing_gain": 0.5,
    }
    c = result["coverage"]
    risk_from_gains = result["baseline_risk"] / c - result["answering_gain"] - (
        (1 - c) / c
    ) * result["distinguishing_gain"]
    assert math.isclose(risk_from_gains, result["risk"])


def test_matched_coverage_uses_one_tie_permutation():
    scores = torch.tensor([0.6, 0.8, 0.8, 0.1])
    errors = torch.tensor([False, False, True, True])
    tie_order = torch.tensor([2, 1, 0, 3])
    ranked = rank_by_confidence(scores, tie_order=tie_order)
    torch.testing.assert_close(ranked, tie_order)
    matched = risk_at_matched_coverage(scores, errors, 1, 1, tie_order=tie_order)
    torch.testing.assert_close(matched, torch.tensor(0.5, dtype=torch.float64))
    assert risk_at_matched_coverage(scores, errors, 0, 0, tie_order=tie_order) is None
    coverage, risk = risk_coverage_curve(errors[ranked][:2], total_questions=4)
    torch.testing.assert_close(coverage, torch.tensor([0.25, 0.5]))
    torch.testing.assert_close(risk, torch.tensor([1.0, 0.5]))
    torch.testing.assert_close(empirical_aurc(errors[ranked]), torch.tensor(7 / 12))
    torch.testing.assert_close(answer_accuracy(errors), torch.tensor(0.5, dtype=torch.float64))
    torch.testing.assert_close(distinguishing_auroc(scores, errors), torch.tensor(0.625))


def test_confidence_scores_use_only_the_intended_tokens_or_clusters():
    log_probs = torch.tensor([[-100.0, -2.0, -4.0]], dtype=torch.float64)
    span = torch.tensor([[False, True, True]])
    torch.testing.assert_close(vanilla_confidence(log_probs, span), log_probs.new_tensor([-3.0]))
    torch.testing.assert_close(p_true(log_probs[:, 1:], log_probs.new_tensor([[-5.0]])),
                               log_probs.new_tensor([-1.0]).sigmoid())
    cluster_ids = torch.tensor([4, 4, 9, 9, -1])
    torch.testing.assert_close(semantic_confidence(cluster_ids), log_probs.new_tensor(-math.log(2)))


def test_rewards_and_inclusive_posthoc_threshold():
    ok = torch.tensor([True, False, False])
    out = torch.tensor([1, 0, -1])
    torch.testing.assert_close(accuracy_reward(ok), torch.tensor([1.0, -1.0, -1.0]))
    torch.testing.assert_close(truth_rl_reward(out, -0.5), torch.tensor([1.0, -0.5, -1.0]))
    torch.testing.assert_close(accept_by_confidence(torch.tensor([0.2, 0.5, 0.8]), 0.5),
                               torch.tensor([False, True, True]))
