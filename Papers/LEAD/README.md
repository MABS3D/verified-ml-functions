# Lookahead Self-Distillation for RLVR

Zepeng Zhai and Meilin Chen. *Teach Me After You Learn It: Lookahead Self-Distillation for RLVR*. [arXiv v1](https://arxiv.org/abs/2610.18256v1) · [HTML](https://arxiv.org/html/2610.18256v1).

## What Lean checks

| Paper | Formalization in [LEAD.lean](Lean/LEAD.lean) |
| --- | --- |
| (1)–(3), GRPO and OPSD | `groupAdvantage`, `grpoObjective`, `opsd` |
| (4)–(5), Proposition 1 and Appendix C | `increment`, `rolloutScore`, `direction`, `first_order`, `first_order_remainder` |
| (6), virtual update | `virtualUpdate`, `virtualAdamW`, `virtual_keeps_state` |
| (7)–(8), cross scoring and batch normalization | `crossGap`, `opposite_ne`, `batchMean`, `batchSD`, `normalize` |
| (9)–(11), harmonious modulation | `modulate`, `weight`, `weight_bounds`, `sign_preserved` |

Proposition 1 is proved for a differentiable privileged log-probability along a first-order policy-gradient step. The derivative splits into the scored rollout's own component and the component from the remaining rollouts. The little-o result follows at step size zero.

The weight bound in Eq. (11) gives strict sign preservation when suppression is below one and the evidence lies within the clip. At suppression equal to one, `boundary_can_zero_credit` constructs a zero weight for a disagreeing token. Batch centering can move a positive raw gap below zero, as recorded by `centering_can_change_sign`. The modulation uses the sign of the centered, clipped evidence.

## PyTorch

[The reference](pytorch/lead.py) accepts rollouts, binary rewards, old log-probabilities, a token mask and a caller-supplied scorer. Each question contributes equal numbers of rollouts to two disjoint halves. GRPO uses full-group reward advantages with population SD and zero advantage when rewards tie. Evidence normalization uses scored tokens across the batch. During warmup the teachers use unchanged parameter copies with privileged context. The virtual steps use a local copy of the model and optimizer, including accumulated statistics. By default the reference uses the reported inner rate, warmup, current virtual Adam first-moment coefficient, clip and suppression schedule.

The caller supplies aligned sampled token log-probabilities for both contexts and applies the outer optimizer step. Full model and optimizer copies make the state isolation explicit in this numerical reference. [Tests](tests/test_lead.py) compare the virtual step with a copied AdamW step, check cross-half isolation, and exercise the directional derivative, modulation, masked normalization, and CPU/CUDA outer gradients. Inputs and models are synthetic.

Run these commands from the repository root.

```sh
lake --wfail build +Papers.LEAD.Proofs
python -m pytest -q Papers/LEAD/tests
```
