import math
import torch

from Papers.CausalInvariantMasking.pytorch.masking import (
    adaptive_resolution, cumulant_statistics, embedding_drift, energy_diagnostics, semantic_divergence,
    semantic_law, sequence_statistics, spherical_mean_drift, union_roi, vmf_constants, vmf_log_density,
)


def test_semantic_clusters_and_exact_energy_jensen_gap():
    p = torch.tensor([0.3, 0.1, 0.6], dtype=torch.float64)
    clusters = torch.tensor([0, 0, 1])
    torch.testing.assert_close(semantic_law(p, clusters, 2), p.new_tensor([0.4, 0.6]))
    causal, shift = p.log(), p.new_tensor([0.002, -0.003, 0.004])
    ratio, gap, quadratic = energy_diagnostics(causal, shift, torch.zeros_like(shift))
    q, original = (-causal).softmax(-1), (-causal-shift).softmax(-1)
    torch.testing.assert_close(ratio, q.log()-original.log())
    torch.testing.assert_close(gap, semantic_divergence(original, q))
    assert (gap-quadratic).abs() <= 4/3 * shift.abs().max().pow(3)
    assert semantic_divergence(p.new_tensor([1, 0]), p.new_tensor([0, 1])).isposinf()


def test_masked_embedding_sums_tokens_before_averaging_sequences():
    laws = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]]])
    observed = torch.tensor([[1, 1], [1, -100]])
    valid = observed != -100
    torch.testing.assert_close(embedding_drift(laws, torch.eye(2), observed, valid), torch.tensor(1.5))
    image = torch.arange(100).reshape(10, 10)
    crop = union_roi(image, torch.tensor([[1, 3, 3, 5], [2, 4, 5, 6], [0, 0, 10, 10]]))
    torch.testing.assert_close(crop, image[3:6, 1:5])


def test_vmf_quadrature_matches_closed_form_in_dimension_three():
    kappa = torch.tensor(2.0, dtype=torch.float64)
    log_c, a = vmf_constants(3, kappa)
    torch.testing.assert_close(a, 1 / kappa.tanh() - 1 / kappa)
    torch.testing.assert_close(log_c, (kappa / (4 * math.pi * kappa.sinh())).log())


def test_masked_sequence_perplexity_tilt_derivatives_and_resolution():
    probability = torch.tensor([[0.5, 0.5], [0.75, 0.25], [0.0, 1.0]], dtype=torch.float64)
    log_probability, perplexity = sequence_statistics(probability, torch.tensor([0, 1, -100]),
                                                     torch.tensor([True, True, False]))
    torch.testing.assert_close(log_probability.exp(), probability.new_tensor(0.125))
    torch.testing.assert_close(perplexity, probability.new_tensor(8).sqrt())

    log_law = probability.new_tensor([0.3, 0.7]).log()
    shift = probability.new_tensor([0.4, -0.3])
    time = probability.new_tensor(0.25, requires_grad=True)
    exact = (log_law - time * shift).logsumexp(0)
    for expected in cumulant_statistics(log_law, shift, time):
        torch.testing.assert_close(expected, exact)
        exact, = torch.autograd.grad(exact, time, create_graph=True)

    unit = torch.eye(3, dtype=probability.dtype)
    torch.testing.assert_close(vmf_log_density(unit[0], unit[0], 2.) - vmf_log_density(unit[0], unit[1], 2.),
                               probability.new_tensor(2))
    torch.testing.assert_close(spherical_mean_drift(unit[0], unit[1], 0.7), probability.new_tensor(1))
    assert adaptive_resolution(shift, 128, 256, cutoff=0).tolist() == [256, 128]
