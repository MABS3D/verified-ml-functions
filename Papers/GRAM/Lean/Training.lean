import Papers.GRAM.Lean.Gaussian
import Mathlib.Analysis.Calculus.FDeriv.Const

/-! Equation (14), Algorithm 1 and Appendices A.2–A.4, B.2, D.8 and D.9. -/

open MeasureTheory
open scoped BigOperators

namespace Gram

noncomputable def crossEntropy {V : Type*} [Fintype V] (logits : V → ℝ) (target : V) : ℝ :=
  Real.log (∑ j, Real.exp (logits j)) - logits target

theorem crossEntropy_eq_neg_log {V : Type*} [Fintype V] (logits : V → ℝ) (target : V) :
    crossEntropy logits target = -Real.log (softmax logits target) := by
  have h : 0 < ∑ j, Real.exp (logits j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (logits j)) ⟨target, Finset.mem_univ _⟩
  rw [crossEntropy, softmax, Real.log_div (Real.exp_pos _).ne' h.ne', Real.log_exp]
  ring

noncomputable def seqCrossEntropy {V : Type*} [Fintype V] {n : ℕ}
    (logits : Fin n → V → ℝ) (target : Fin n → V) (scored : Finset (Fin n)) : ℝ :=
  (∑ i ∈ scored, crossEntropy (logits i) (target i)) / scored.card

/-- The decoder emits independent categorical token probabilities given the final state. -/
noncomputable def sequenceLikelihood {V : Type*} [Fintype V] {n : ℕ}
    (logits : Fin n → V → ℝ) (target : Fin n → V) (scored : Finset (Fin n)) : ℝ :=
  ∏ i ∈ scored, softmax (logits i) (target i)

theorem sequence_log_likelihood {V : Type*} [Fintype V] {n : ℕ}
    (logits : Fin n → V → ℝ) (target : Fin n → V) (scored : Finset (Fin n)) :
    Real.log (sequenceLikelihood logits target scored) =
      -(∑ i ∈ scored, crossEntropy (logits i) (target i)) := by
  rw [sequenceLikelihood, Real.log_prod (fun i _ => (softmax_pos (logits i) (target i)).ne')]
  simp [crossEntropy_eq_neg_log, Finset.sum_neg_distrib]

noncomputable def terminalSurrogate {Ω : Type*} [MeasurableSpace Ω]
    (qFinal : Measure Ω) (emit : Ω → ℝ) (klAtPrefix : ℝ) : ℝ :=
  (∫ x, Real.log (emit x) ∂qFinal) - klAtPrefix

noncomputable def expectedSurrogate {Ω : Type*} [MeasurableSpace Ω] {P : Type*}
    [MeasurableSpace P] (prefixLaw : Measure P)
    (qFinal : P → Measure Ω) (emit : P → Ω → ℝ) (kl : P → ℝ) : ℝ :=
  ∫ a, terminalSurrogate (qFinal a) (emit a) (kl a) ∂prefixLaw

noncomputable def meanSurrogate (values : Fin n → ℝ) : ℝ := (∑ i, values i) / n

/-- BCE with logits as used by the single-output ACT training algorithm. -/
noncomputable def haltBCE (logit : ℝ) (correct : Bool) : ℝ :=
  max logit 0 - (if correct then logit else 0) + Real.log (1 + Real.exp (-|logit|))

structure HaltValues where
  halt : ℝ
  continueValue : ℝ

def correctReward (correct : Bool) : ℝ := if correct then 1 else 0

noncomputable def continueTarget (next : HaltValues) : ℝ := max next.halt next.continueValue

/-- The boundary continuation value is explicit since Eq. (15) uses the n+1 target. -/
noncomputable def actLoss (q : Fin n → HaltValues) (correct : Fin n → Bool)
    (next : Fin n → HaltValues) : ℝ :=
  ∑ i, (((q i).halt - correctReward (correct i)) ^ 2 +
    ((q i).continueValue - continueTarget (next i)) ^ 2)

theorem actLoss_nonneg (q : Fin n → HaltValues) (correct : Fin n → Bool)
    (next : Fin n → HaltValues) : 0 ≤ actLoss q correct next :=
  Finset.sum_nonneg fun _ _ => add_nonneg (sq_nonneg _) (sq_nonneg _)

noncomputable def haltSingle (logit : ℝ) : Bool := decide (1 / 2 < sigmoid logit)
noncomputable def haltDouble (q : HaltValues) : Bool := decide (q.continueValue < q.halt)

theorem sigmoid_gt_half_iff (logit : ℝ) : 1 / 2 < sigmoid logit ↔ 0 < logit := by
  have hp : 0 < 1 + Real.exp (-logit) := by positivity
  rw [sigmoid, inv_eq_one_div, div_lt_div_iff₀ (by norm_num) hp, one_mul, one_mul]
  have h : Real.exp (-logit) < 1 ↔ -logit < 0 := by
    rw [← Real.exp_zero, Real.exp_lt_exp]
  constructor
  · intro hx
    have he := h.mp (by linarith)
    linarith
  · intro hx
    have he := h.mpr (by linarith)
    linarith

theorem haltSingle_eq_true (logit : ℝ) : haltSingle logit = true ↔ 0 < logit := by
  rw [haltSingle, decide_eq_true_eq, sigmoid_gt_half_iff]

/-- Run at least one segment when the budget is positive, returning the first
state that satisfies the stopping rule or the last state in the budget. -/
def runUntil {S : Type*} (step : S → S) (halt : S → Bool) : ℕ → S → ℕ × S
  | 0, s => (0, s)
  | n + 1, s =>
    let next := step s
    if halt next then (1, next)
    else let r := runUntil step halt n next; (r.1 + 1, r.2)

theorem runUntil_budget {S : Type*} (step : S → S) (halt : S → Bool) (n : ℕ) (s : S) :
    (runUntil step halt n s).1 ≤ n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [runUntil]
    split
    · omega
    · exact Nat.succ_le_succ (ih (step s))

/-- Equation (16), with the binary reward shared by all scored latent states. -/
noncomputable def lprmLoss (value : Fin t → ℝ) (finalCorrect : Bool) : ℝ :=
  ∑ i, (value i - correctReward finalCorrect) ^ 2

theorem lprmLoss_nonneg (value : Fin t → ℝ) (finalCorrect : Bool) :
    0 ≤ lprmLoss value finalCorrect :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

noncomputable def trainLoss (β ce kl halt : ℝ) : ℝ := ce + β * kl + halt

/-- Evaluate the first T-1 transitions at frozen parameters and expose only the
last transition to differentiation. A new supervision segment gets a new carry. -/
def truncatedSegment {P S : Type*} (transition : P → ℕ → S → S) (prefixDepth : ℕ)
    (snapshot : P) (carry : S) (live : P) : S :=
  transition live prefixDepth (run (transition snapshot) 0 prefixDepth carry)

theorem truncatedSegment_forward {P S : Type*} (transition : P → ℕ → S → S)
    (t : ℕ) (θ : P) (s : S) :
    truncatedSegment transition t θ s θ = run (transition θ) 0 (t + 1) s := by
  simp [truncatedSegment, run]

/-- A zero derivative for the reused prefix with respect to the live parameters. -/
theorem frozen_prefix_derivative {P S : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P]
    [NormedAddCommGroup S] [NormedSpace ℝ S] (transition : P → ℕ → S → S)
    (t : ℕ) (snapshot live : P) (carry : S) :
    HasFDerivAt (fun _ : P => run (transition snapshot) 0 t carry) (0 : P →L[ℝ] S) live :=
  hasFDerivAt_const _ _

structure TrainStep (S : Type*) where
  state : S
  reconstruction : ℝ
  lastKL : ℝ
  haltLogit : ℝ
  correct : Bool

/-- Algorithm 1's supervision loop. `one` returns the state and terms of the
last transition. `optimize` differentiates the supplied local loss and applies AdamW. -/
noncomputable def trainSegments {P S O : Type*} (β : ℝ)
    (one : ℕ → P → S → P → TrainStep S)
    (optimize : (P → ℝ) → P × O → P × O) :
    ℕ → ℕ → P × O → S → (P × O) × S
  | 0, _, parameters, carry => (parameters, carry)
  | remaining + 1, n, parameters, carry =>
    let localResult := one n parameters.1 carry
    let loss := fun θ =>
      let r := localResult θ
      trainLoss β r.reconstruction r.lastKL (haltBCE r.haltLogit r.correct)
    let r := localResult parameters.1
    let updated := optimize loss parameters
    if haltSingle r.haltLogit then (updated, r.state)
    else trainSegments β one optimize remaining (n + 1) updated r.state

/-- KL balancing freezes one side in each summand, as in Appendix B.2. -/
noncomputable def balancedKL {I : Type*} [Fintype I] (α : ℝ)
    (frozenQ frozenP liveQ liveP : Gaussian I) : ℝ :=
  α * gaussianKL frozenQ liveP + (1 - α) * gaussianKL liveQ frozenP

theorem balancedKL_forward {I : Type*} [Fintype I] (α : ℝ) (q p : Gaussian I) :
    balancedKL α q p q p = gaussianKL q p := by
  unfold balancedKL
  ring

noncomputable def ema (decay average parameter : ℝ) : ℝ :=
  decay * average + (1 - decay) * parameter

structure AdamWMoments (I : Type*) where
  first : I → ℝ
  second : I → ℝ
  step : ℕ

noncomputable def adamW {I : Type*} (rate weightDecay β₁ β₂ eps : ℝ)
    (parameters gradient : I → ℝ) (m : AdamWMoments I) :
    (I → ℝ) × AdamWMoments I :=
  let t := m.step + 1
  let first i := β₁ * m.first i + (1 - β₁) * gradient i
  let second i := β₂ * m.second i + (1 - β₂) * (gradient i) ^ 2
  (fun i =>
    (1 - rate * weightDecay) * parameters i -
      rate * (first i / (1 - β₁ ^ t)) / (Real.sqrt (second i / (1 - β₂ ^ t)) + eps),
    ⟨first, second, t⟩)

inductive Guidance
  | residual | stochasticOnly | meanOnly | deterministic | direct
  deriving DecidableEq

/-- §4.4 and D.7 use variants of the same proposal and sampled residual. -/
noncomputable def guide {I : Type*} (variant : Guidance) (proposal : I → ℝ)
    (dist : Gaussian I) (innovation : I → ℝ) : I → ℝ :=
  match variant with
  | .residual => proposal + reparam dist innovation
  | .stochasticOnly => proposal + reparam ⟨0, dist.logVar⟩ innovation
  | .meanOnly => proposal + dist.mean
  | .deterministic => proposal
  | .direct => reparam dist innovation

inductive LowNoise
  | last | every
  deriving DecidableEq

def lowNoiseStep {H L E : Type*} [Add L] (placement : LowNoise) (k : ℕ)
    (block : H → L → E → L) (residual : ℕ → L → L) (h : H) (e : E) (l : L) : L :=
  run (fun i low =>
    let u := block h low e
    if placement = .every ∨ i + 1 = k then u + residual i u else u) 0 k l

noncomputable def meanLowKL (terms : Fin k → ℝ) : ℝ := (∑ i, terms i) / k
def lastLowKL (terms : Fin (k + 1) → ℝ) : ℝ := terms (Fin.last k)

/-! D.9 uses the standard PPO and GAE definitions with the Gaussian innovations as actions. -/

noncomputable def tdError (discount reward value nextValue : ℝ) (done : Bool) : ℝ :=
  reward + (if done then 0 else discount * nextValue) - value

noncomputable def gae (discount traceDecay : ℝ) : List (ℝ × Bool) → List ℝ
  | [] => []
  | (δ, done) :: rest =>
    let later := gae discount traceDecay rest
    (δ + (if done then 0 else discount * traceDecay * later.headD 0)) :: later

noncomputable def ppoRatio (newLogProb oldLogProb : ℝ) : ℝ :=
  Real.exp (newLogProb - oldLogProb)

noncomputable def ppoClipped (clip ratio advantage : ℝ) : ℝ :=
  min (ratio * advantage) (max (1 - clip) (min (1 + clip) ratio) * advantage)

@[simp] theorem ppoRatio_self (logProb : ℝ) : ppoRatio logProb logProb = 1 := by
  simp [ppoRatio]

theorem ppo_clipped_le_unclipped (clip ratio advantage : ℝ) :
    ppoClipped clip ratio advantage ≤ ratio * advantage := min_le_left _ _

end Gram
