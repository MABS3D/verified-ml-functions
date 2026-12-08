import torch

from Papers.EvidentialRAG.pytorch.evidential_rag import (
    Route, align_claim_evidence, bert_score, calibration_error, cohen_kappa, conflict, evidence_mass,
    evidential_route, exact_match, fuse_pair, refusal_metrics, rouge_l, token_f1,
)


def test_fusion_transfers_conflict_once_and_preserves_mass():
    dtype = torch.float64
    agree = torch.tensor([[20, 0], [20, 0]], dtype=dtype)
    disagree = torch.tensor([[20, 0], [0, 20]], dtype=dtype)
    a, q = evidence_mass(disagree[0])
    b, _ = evidence_mass(disagree[1])
    assert q.sum() == 1
    fused = fuse_pair(a, b, 0.6)
    torch.testing.assert_close(fused.ignorance, a.ignorance * b.ignorance + 0.6 * conflict(a, b))
    torch.testing.assert_close(fused.singleton.sum() + fused.ignorance, fused.ignorance.new_tensor(1))
    assert evidential_route(agree).route == Route.DIRECT
    assert evidential_route(disagree).route == Route.CONFLICT_AWARE
    assert evidential_route(torch.zeros_like(disagree)).route == Route.ABSTAIN


def test_alignment_and_metrics_use_their_own_denominators():
    claims, weights = align_claim_evidence(([("New York", 3), ("NEW YORK!", 1)], [("Boston", 5)]))
    assert claims == ("new york", "boston")
    torch.testing.assert_close(weights, weights.new_tensor([[4., 0.], [0., 5.]]))
    assert exact_match(" A. ", "a") == 1
    assert token_f1("b b", "b b c") == 0.8
    assert rouge_l("a c", "c a") == 0.5
    p, r, score = bert_score(torch.eye(2), torch.eye(2).flip(0))
    assert p == r == score == 1
    refused = torch.tensor([True, True, False])
    warranted = torch.tensor([True, False, False])
    assert refusal_metrics(refused, warranted) == (0.5, 1.0, 2 / 3)
    assert cohen_kappa(refused.long(), refused.long()) == 1
    mass = evidential_route(weights[:, None, :]).mass
    assert 0 < calibration_error(mass, warranted[:2]) < 1
