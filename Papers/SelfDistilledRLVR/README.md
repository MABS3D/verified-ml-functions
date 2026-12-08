# Self-Distilled RLVR

Assigning credit to individual tokens. [Paper on arXiv, version 2](https://arxiv.org/abs/2604.03128v2).

## What Lean proves

- [RLSDTheory](Lean/RLSDTheory.lean) covers the fixed-prefix KL decomposition, Bayes-marginal optimality, mean-zero deviation, expansion of the score covariance, teacher-drift identity and telescoping evidence ratios.
- [RLSDObjective](Lean/RLSDObjective.lean) defines the group advantage, annealed evidence mixing, the asymmetric proximal objective, and the score-weighted update. It proves preservation of the positive, zero and negative credit signs, and bounds the mixed multiplier by (1pmlambdaepsilon_w).
- The paper's Eq. (16) contains only detached weights and rollout advantages. Its derivative at a fixed rollout is zero. The executable training loss uses the live new-policy ratio from Eq. (2), as described in §4.2, with the mixed token credit from Algorithm 1. The score surrogate gives the gradient in Eq. (17)/(38) with fixed credits.
- [The aggregate counterexample](Lean/RLSDObjective.lean) uses two independent score directions. All token-credit signs stay fixed, and changing one magnitude changes the direction of their sum. This limits the parameter-space interpretation of Theorem 5. The zero-score lemma and a nonzero-score PyTorch example also show why positive teacher mutual information alone is insufficient to imply positive gradient-deviation variance in Proposition 1.

The verified identities are for fixed prefixes or fixed batches of sampled trajectories. The feedback-loop, trilemma and training-stability claims in Appendix A.4 would require additional hypotheses about the model and optimizer.

## What the tests check

[The PyTorch objective](pytorch/objective.py) uses the population standard deviation and zero advantage when the group rewards tie. It includes the reported mixing schedule and the frozen teacher refresh every ten training steps. [The tests](tests/test_objective.py) cover masked asymmetric clipping, stop-gradient boundaries and the two gradient counterexamples using synthetic distributions and logits.

## Run this paper

Run these commands from the [repository root](../../README.md).

```sh
lake --wfail build +Papers.SelfDistilledRLVR.Proofs
python -m pytest -q Papers/SelfDistilledRLVR/tests
```
