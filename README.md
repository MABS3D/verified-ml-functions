# Verified ML functions

[![Verification](https://github.com/MABS3D/verified-ml-functions/actions/workflows/verify.yml/badge.svg)](https://github.com/MABS3D/verified-ml-functions/actions/workflows/verify.yml)

This is a collection of small machine learning calculations from 88 papers. Each paper has a folder with the equations we wrote in Lean, the code you can run in PyTorch, and the tests we used to check it. You can try the examples on a CPU without downloading weights or training data.

Start with [Gated Attention](Papers/GatedAttention/README.md). If the input to a sigmoid gate is zero, the gate is one half. Multiplying by that gate must halve the value passing through it. Here is how we checked that idea in two settings.

- In [Lean](Papers/GatedAttention/Lean/GatedAttention.lean), `zero_gate` proves this for every real vector of the stated size.
- In the [PyTorch test](Papers/GatedAttention/tests/test_gated_attention.py), we set the gate weights to zero and compare the output with half the output of the same attention layer without a gate. Another test writes out all four heads and compares both the output and the gradients.

Lean checks each proof against the definitions and assumptions in its file. A definition on its own does not prove a property. A passing PyTorch test establishes what happened on the inputs and devices it exercised. **We have no general proof that PyTorch implements every Lean definition exactly.** We also make no claim about model accuracy, training speed or the best training settings. Six entries link to a [separate note on counterexamples](https://github.com/MABS3D/ml-paper-counterexamples-lean).

## Run one example

Use Python 3.10 or later in a fresh virtual environment. For a CPU installation on Linux or Windows, run the following from the root of this checkout. If you already have PyTorch 2.6 or later for your GPU, you can skip the first command.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
python -m pytest -q Papers/GatedAttention/tests
```

For the proofs, install [Elan](https://github.com/leanprover/elan). The checkout selects the Lean compiler and pins the Mathlib revision. The first command below downloads compiled Mathlib dependencies.

```sh
python tools/fetch_mathlib_cache.py
lake --wfail build +Papers.GatedAttention.Proofs
```

## Run all checks

The [verification record](VERIFICATION.md) gives the measured results and hardware for the first release.

```sh
python tools/check_catalog.py
python -m pytest -q -ra
lake --wfail build Papers
lake env lean tools/Audit.lean
```

The [verification workflow](.github/workflows/verify.yml) runs the CPU tests and builds the local Lean files from source. The [axiom audit](tools/Audit.lean) inspects every local declaration, including its dependencies. It rejects proof placeholders and local axioms. The only foundational axioms it allows are `propext`, `Classical.choice` and `Quot.sound`. GPU cases run only when suitable hardware is available. The Engram mixed-precision test needs native BF16 on an Ampere or newer CUDA GPU.

## Find a paper

Each link opens a short guide with examples of what was proved, concrete tests and a link to the paper version we read. Some entries also contain NumPy or scalar Python calculations for comparison. The [catalog](catalog.json) lists the source and test files for each paper and the SHA-256 hashes of the paper copies we used. Code used by more than one paper is kept in one place.

### Memory, attention and optimization

| Paper | A calculation you can inspect |
| --- | --- |
| [Engram](Papers/Engram/README.md) | Looking up past tokens |
| [Multi-Head Attention Residuals](Papers/MHAR/README.md) | Mixing earlier layers by head |
| [Attention Residuals](Papers/AttentionResiduals/README.md) | Combining two attention passes |
| [DeepCrossAttention](Papers/DeepCrossAttention/README.md) | Mixing the inputs to attention |
| [Hyperloop Transformers](Papers/Hyperloop/README.md) | Mixing streams between loops |
| [Manifold-Constrained Hyper-Connections](Papers/MHC/README.md) | Normalizing a stream-mixing matrix |
| [Expanded Hyper-Connections](Papers/ExpandedHyperConnections/README.md) | Routing through selected streams |
| [Ouro](Papers/Ouro/README.md) | Deciding at which step to exit |
| [Huginn](Papers/Huginn/README.md) | Repeating a shared block |
| [Gated Attention](Papers/GatedAttention/README.md) | Applying a gate to attention |
| [Peri-LN](Papers/PeriLN/README.md) | Normalizing a residual branch |
| [CompleteP](Papers/CompleteP/README.md) | Scaling weights and updates |
| [ResFormer](Papers/ResFormer/README.md) | Reusing the first layer's values |
| [Hybrid RoPE / NoPE](Papers/HybridRoPE/README.md) | Combining local and global attention |
| [MuToR](Papers/MuToR/README.md) | Inserting register tokens |
| [NorMuon](Papers/NorMuon/README.md) | Scaling an optimizer update |

### Inference and latent reasoning

| Paper | A calculation you can inspect |
| --- | --- |
| [DeepLook](Papers/DeepLook/README.md) | Scoring and pruning candidate answers |
| [Coconut](Papers/Coconut/README.md) | Feeding a hidden state back as input |
| [CODI](Papers/CODI/README.md) | Matching teacher and student states |
| [Soft Thinking](Papers/SoftThinking/README.md) | Averaging candidate token embeddings |
| [LOTUS](Papers/LOTUS/README.md) | Refining a state with a fixed input |
| [Generative Recursive Reasoning](Papers/GRAM/README.md) | Factoring the trajectory KL into conditional KL terms |
| [Arithmetic Residual Blocks](Papers/ARB/README.md) | Recovering exact quotients with the Chinese remainder theorem |
| [Selective Latent Thinking](Papers/SelectiveLatentThinking/README.md) | Accepting a draft prefix |
| [ALAR](Papers/ALAR/README.md) | Scoring latent and visible actions |
| [Latent Thoughts Tuning](Papers/LatentThoughtsTuning/README.md) | Mixing a predicted embedding with context |
| [HRPO](Papers/HRPO/README.md) | Switching between a token and a latent state |

### Data and pretraining

| Paper | A calculation you can inspect |
| --- | --- |
| [Dataset Decomposition](Papers/DatasetDecomposition/README.md) | Packing documents without losing tokens |
| [MiniCPM / WSD](Papers/MiniCPM/README.md) | A warmup, stable and decay schedule |
| [Anytime Pretraining](Papers/AnytimePretraining/README.md) | Averaging training iterates |
| [Stacking Your Transformers](Papers/Stacking/README.md) | Copying and widening layers |
| [A Bitter Lesson for Data Filtering](Papers/DataFiltering/README.md) | Comparing observed filtering runs |
| [Synthetic Persona Pretraining](Papers/SyntheticPersona/README.md) | Scoring rotated answer choices |
| [Understanding Reasoning from Pretraining to Post-Training](Papers/ReasoningScaling/README.md) | Reading a fitted reward curve |
| [Internal Data Repetition](Papers/InternalRepetition/README.md) | Converting repetition damage to compute and deriving the repeated-sample OLS risks |
| [Train Smarter, Not Longer](Papers/MemorizationWindow/README.md) | Measuring retention and generalization windows for repeated data |

### Distillation, evaluation and learning from feedback

| Paper | A calculation you can inspect |
| --- | --- |
| [ALM](Papers/ALM/README.md) | Aligning chunks across tokenizers |
| [Quagmires in SFT–RL](Papers/Quagmires/README.md) | Evaluating checkpoints on held-out examples |
| [REOPOLD](Papers/REOPOLD/README.md) | Selecting token-level distillation credit |
| [OPD²](Papers/OPD2/README.md) | Combining two distillation signals |
| [DAPO](Papers/DAPO/README.md) | Clipping policy updates and weighting tokens |
| [Self-Distilled RLVR](Papers/SelfDistilledRLVR/README.md) | Assigning credit to individual tokens |
| [Mechanistic Analysis of Looped LMs](Papers/MechanisticLoops/README.md) | Transporting fixed points around a tied cycle |
| [Training Language Models via Neural Cellular Automata](Papers/NCA/README.md) | Base-n patch tokens from toroidal automata and gzip-filtered rollouts |
| [LEAD](Papers/LEAD/README.md) | Scoring rollouts with a teacher updated on the other half |
| [Long-CoT SFT with Repeated Data](Papers/LongCoTSFT/README.md) | Matching update budgets and measuring termination-conditioned reasoning accuracy |
| [Scaling Past Memorization](Papers/ScalingPastMemorization/README.md) | Measuring probability gains and scale interactions around knowledge cutoffs |

### Weight merging, repeated data and abstention

| Paper | A calculation you can inspect |
| --- | --- |
| [Long-to-Short](Papers/LongToShort/README.md) | Merging weights using curvature |
| [HR-Merge](Papers/HRMerge/README.md) | Refining a model merge with headroom-weighted residuals |
| [RaTW and ReForge++](Papers/RecoveryMerge/README.md) | Reweighting expert updates by observed recovery opportunities |
| [Task-Vector Subspace and S-RandOpt](Papers/TaskVectorSubspace/README.md) | Measuring and sampling updates outside the task-vector subspace |
| [Heterogeneous LLM Merging](Papers/HeterogeneousMerge/README.md) | Expanding and truncating checkpoints before interpolation |
| [Essential Subspace Merging](Papers/EssentialSubspace/README.md) | Using activation shifts and polar factors to merge task matrices |
| [MIR and SoftQ](Papers/MIR/README.md) | Masking context and counting repeated data |
| [Larger Datasets Can Be Repeated More](Papers/MultiEpochSGD/README.md) | Reusing examples across SGD epochs |
| [AgentAbstain](Papers/AgentAbstain/README.md) | Counting success on paired tasks |
| [TAPS](Papers/TAPS/README.md) | Isolating error corrections and rejections at matched coverage |
| [SABER](Papers/SABER/README.md) | Routing between parametric and contextual answers with two reliability probes |
| [I-CALM](Papers/ICALM/README.md) | Selecting an uncertainty threshold with a finite-sample error guarantee |
| [TwistedMerge](Papers/TwistedMerge/README.md) | Testing whether alignment residuals support a certified central obstruction |
| [MARVEL](Papers/MARVEL/README.md) | Routing between task and abstention LoRA experts |

### Epistemic uncertainty and decision quality

| Paper | A calculation you can inspect |
| --- | --- |
| [Quantifying Epistemic Uncertainty in Diffusion Models](Papers/FLARE/README.md) | Propagating Fisher–Laplace uncertainty along fixed-noise diffusion trajectories |
| [Efficient Epistemic Uncertainty Estimation for Large Language Models via Knowledge Distillation](Papers/EpistemicDistillation/README.md) | Splitting draft disagreement from bias and fitting the stochastic teacher mean |
| [Revealing Epistemic Uncertainty in MLLMs via Causal-Invariant Masking](Papers/CausalInvariantMasking/README.md) | Measuring semantic KL and expected embedding drift after causal masking |
| [Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective](Papers/FrequentistEnsembles/README.md) | Separating seed and data variation and evaluating the Fisher approximation |
| [Epistemic Uncertainty Is Not the Reducible Kind](Papers/EpistemicReducibility/README.md) | Measuring observation value, noisy probe floors and Gaussian screening |
| [Evaluating Epistemic Uncertainty: Beyond OOD Detection and Active Learning](Papers/EpistemicEvaluation/README.md) | Computing selective risk, regret, Pareto gap and acquisition criteria |
| [Interpretable attribution of decision-relevant uncertainty in AI](Papers/DecisionUncertainty/README.md) | Fitting sparse polynomial chaos and attributing decision value with Sobol or Shapley effects |
| [Uncertainty as Feature Gaps: Epistemic Uncertainty Quantification of LLMs in Contextual Question-Answering](Papers/FeatureGaps/README.md) | Measuring contextual uncertainty from contrastive feature directions and hidden-state gaps |
| [EvidentialRAG: Quantifying and Mitigating Information Conflict in Multi-Source Retrieval-Augmented Generation via Evidential Deep Learning](Papers/EvidentialRAG/README.md) | Fusing evidence in retrieval order, routing by ignorance, and evaluating refusals |
| [Recurloop Transformer: Superposition Across Depth and Tokens](Papers/Recurloop/README.md) | Token-shifted feedback, truncated recurrent passes and matched compute |
| [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](Papers/NGramPLE/README.md) | Packed lookup, contextual write, table updates and scaling fits |
| [Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models](Papers/FinalLoopMixtures/README.md) | Final branches, responsibility gradients and local loss approximations |
| [TensorLean: Formal Verification of Production GPU Kernels](Papers/TensorLean/README.md) | Synchronization, finite traces, ranking and floating-point bounds |
| [Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models](Papers/ShallowTraining/README.md) | Depth substitution, expected reward and transfer ratios |
| [When Momentum Becomes Stale: Avoidable Forgetting in Muon at Language Model Data Switches](Papers/StaleMuon/README.md) | Inherited momentum, spectral doses and exposure |
| [LoopMax: Aggressive Speculative Decoding for Looped Transformers](Papers/LoopMax/README.md) | Draft blocks, rejection correction and verification cost |
| [TapeSAC: Automated, Pareto-Optimal Fine-Grained Memory Management for Large Model Training](Papers/TapeSAC/README.md) | Replay closure, budget constraints and exact small-trace planning |

### Symbolic generalization, memory and loop dynamics

| Paper | Calculations |
| --- | --- |
| [When Do Two Hops Suffice? Learning Reusable Composition in Looped Transformers](Papers/WaitCS/README.md) | Shallow execution alignment, clean and denoising waiting-state consistency |
| [Emergent Symbols or Reasoning Shortcuts?](Papers/SymbolShortcuts/README.md) | Shortcut counts, pinning probabilities, semantic losses and role interventions |
| [What drives the emergence of symbolic mechanisms in large language models?](Papers/SymbolicMechanisms/README.md) | Role vectors, binding tasks, mediation and attention controls |
| [Cross-Loop Query Handoff: How Later Loops Redirect Two-Hop Retrieval in the Ouro Looped Language Models](Papers/QueryHandoff/README.md) | Post-RoPE transfers, composition gain and conditional rescue |
| [Tensorizing Engram: Sharing Latents Across N-Gram Embeddings is Beneficial in LLMs](Papers/TensorizedEngram/README.md) | CP factor sharing, order absorption, gated memory and causal convolution |
| [Names Don't Matter: Symbol-Invariant Transformer for Open-Vocabulary Learning](Papers/SymbolInvariant/README.md) | Stream-equivariant embeddings, aggregation and open-vocabulary prediction |
| [MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design](Papers/MixLoop/README.md) | Depth-specific LoRA, mixed batches and low-rank risk bounds |
| [Rectifying Latent Dynamics inside Looped Transformers](Papers/LatentRectification/README.md) | Depth control, rectified residuals and per-token clipping |
| [FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates](Papers/FlashLoop/README.md) | Nested sparse attention, active tokens and INT4 cache reconstruction |
| [Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?](Papers/JacobianLens/README.md) | Per-loop Jacobian maps, causal edits and cancellation diagnostics |

## What is included

These are independent implementations of selected equations. A few tests use random hidden states or a [small causal model](testing/tiny_causal_model.py) so that they can exercise routing, latent feedback and weight merging in isolation. The collection contains no training pipeline or model checkpoints.

The [MIT license](LICENSE) covers the original code and documentation here. The cited papers and external libraries keep their own terms.
