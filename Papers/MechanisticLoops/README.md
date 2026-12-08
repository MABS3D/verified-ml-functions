# A Mechanistic Analysis of Looped Reasoning Language Models

Hugh Blayney et al., NeurIPS 2026. The equations and proposition numbering follow the supplied OpenReview PDF with SHA-256 `ce4e95b6553d928a6e8b7aff66b05ae2e2ce425e01d4c08c7482ae72f16dc9a7`. [OpenReview PDF](https://openreview.net/pdf?id=IZqME3ZTLU) · [arXiv bibliographic reference](https://arxiv.org/abs/2604.11791v2).

## What Lean checks

| Paper | Formalization in [MechanisticLoops.lean](Lean/MechanisticLoops.lean) |
| --- | --- |
| (1)–(2), attention and the four normalization slots | `attention` with preprojected queries, keys and values, and `block` |
| (3), normalized causal mixing | `entropy` and `mixing` |
| (4), input injection and residual dynamics | `cycle`, `run` and `dynamics` |
| Proposition 3.1, (5)–(9) | `rotated_fixed` transports a fixed point to the phase at any cut in the block |
| Proposition 3.2, (10)–(12) | `bilinear_bound` and `attention_bound` prove the estimate given the softmax Lipschitz bound and transpose norm identities |
| Proposition 3.3 | `eventually_stable` and `stable_edge` prove stability of the linear spectral criterion given an eventual upper edge or a limiting edge strictly below one |
| (13)–(16), sink and entropy metrics | `sinkScore`, `sinkRate`, `meanRowEntropy`, `columnConcentration` and `sinkScore_sum` |
| Appendix D, Algorithm 1 | `linearSlope`, `detrend`, `hann`, `spectralMagnitude` and `classify` given the dominant non-DC bin |

Proposition 3.1 assumes a fixed point of the complete cycle. Proposition 3.3 uses a random-matrix spectral edge estimate as an external hypothesis. The strict limiting gap matters, and stability of the linear summand leaves the full nonlinear recurrence dependent on the residual.

## PyTorch

[The reference](pytorch/loops.py) exposes causal attention, repeated states with optional input injection, per-phase cosine similarities, mixing and sink diagnostics, logit-lens projections, spectral radii, and the Hann/RFFT classifier. The [tests](tests/test_mechanistic_loops.py) use synthetic trajectories, including a two-phase cycle, uniform causal attention, and injected orbit and slider examples. Reported checkpoint and benchmark results are measurements from the paper.

Run these commands from the repository root.

```sh
lake --wfail build +Papers.MechanisticLoops.Proofs
python -m pytest -q Papers/MechanisticLoops/tests
```
