import Papers.ARB.Lean.Interface
import Papers.MechanisticLoops.Lean.MechanisticLoops
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Data.Nat.Choose.Basic

/-! The language-modeling objective, transfer metrics, and diagnostics in Appendices B–J. -/

open scoped BigOperators Matrix
open MeasureTheory

namespace NCA
noncomputable section

def tokenPrefix {V : Type*} {n : ℕ} (sequence : Fin n → V) (i : Fin n) : List V :=
  (List.ofFn sequence).take i.val

def causalLoss {V : Type*} {n : ℕ} (prob : List V → V → ℝ) (sequence : Fin n → V) : ℝ :=
  -(∑ i, Real.log (prob (tokenPrefix sequence i) (sequence i)))

def causalLogitLoss {V : Type*} [Fintype V] {n : ℕ}
    (logits : List V → V → ℝ) (sequence : Fin n → V) : ℝ :=
  ∑ i, ArithmeticResidualBlocks.tokenNll (logits (tokenPrefix sequence i)) (sequence i)

theorem causalLoss_softmax {V : Type*} [Fintype V] {n : ℕ}
    (logits : List V → V → ℝ) (sequence : Fin n → V) :
    causalLoss (fun context => Gram.softmax (logits context)) sequence =
      causalLogitLoss logits sequence := by
  rw [causalLoss, causalLogitLoss, ← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have h : 0 < ∑ j, Real.exp (logits (tokenPrefix sequence i) j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨sequence i, Finset.mem_univ _⟩
  rw [Gram.softmax, Real.log_div (Real.exp_pos _).ne' h.ne', Real.log_exp,
    ArithmeticResidualBlocks.tokenNll]
  ring

def validationPerplexity (totalNll : ℝ) (tokenCount : ℕ) : ℝ :=
  ArithmeticResidualBlocks.perplexity (totalNll / tokenCount)

def convergenceSpeed (baselinePPT baselinePT ncaPPT ncaPT : ℕ) : ℝ :=
  ((baselinePPT : ℝ) + baselinePT) / ((ncaPPT : ℝ) + ncaPT)

theorem convergenceSpeed_scratch (scratchPT ncaPPT ncaPT : ℕ) :
    convergenceSpeed 0 scratchPT ncaPPT ncaPT =
      (scratchPT : ℝ) / ((ncaPPT : ℝ) + ncaPT) := by
  simp [convergenceSpeed]

/-- The estimator cited in Section 4.5, with a nonzero denominator when `k ≤ samples`. -/
def passAtK (samples correct k : ℕ) : ℝ :=
  1 - ((samples - correct).choose k : ℝ) / (samples.choose k : ℝ)

theorem passAtK_eq_one_of_lt (samples correct k : ℕ) (h : samples - correct < k) :
    passAtK samples correct k = 1 := by
  simp [passAtK, Nat.choose_eq_zero_of_lt h]

theorem passAtK_mem (samples correct k : ℕ) (h : k ≤ samples) :
    passAtK samples correct k ∈ Set.Icc (0 : ℝ) 1 := by
  have hd : (0 : ℝ) < samples.choose k := by exact_mod_cast Nat.choose_pos h
  have hle : ((samples - correct).choose k : ℝ) ≤ samples.choose k := by
    exact_mod_cast Nat.choose_le_choose k (Nat.sub_le samples correct)
  exact ⟨sub_nonneg.mpr ((div_le_iff₀ hd).mpr (by simpa only [one_mul] using hle)),
    sub_le_self _ (div_nonneg (by positivity) hd.le)⟩

/-- Normalize a task's mean score against uniform guessing and clamp at zero. -/
def normalizedChoiceScore (accuracy : ℝ) (choices : ℕ) : ℝ :=
  if 1 < choices then
    let chance := (1 : ℝ) / choices
    max 0 ((accuracy - chance) / (1 - chance))
  else accuracy

def relativeFrequency (tokens : List ℕ) (token : ℕ) : ℝ :=
  (tokens.count token : ℝ) / tokens.length

def computeOptimalBudget (parameters : ℕ) : ℕ := 20 * parameters

/-- Table 1's linear warmup and cosine decay, with a zero final rate. -/
def cosineWarmup (peak : ℝ) (step warmup total : ℕ) : ℝ :=
  if step < warmup then peak * step / warmup
  else if total ≤ step then 0
  else peak * (1 + Real.cos (Real.pi * (step - warmup : ℕ) / (total - warmup : ℕ))) / 2

def sampleVariance {n : ℕ} (runs : Fin n → ℝ) : ℝ :=
  let avg := ArithmeticResidualBlocks.sampleMean runs
  (∑ i, (runs i - avg) ^ 2) / ((n - 1 : ℕ) : ℝ)

structure WelchStatistic where
  t : ℝ
  degreesOfFreedom : ℝ

def welch {n m : ℕ} (candidate : Fin n → ℝ) (baseline : Fin m → ℝ) : WelchStatistic :=
  let v₁ := sampleVariance candidate / n
  let v₂ := sampleVariance baseline / m
  ⟨(ArithmeticResidualBlocks.sampleMean candidate - ArithmeticResidualBlocks.sampleMean baseline) /
    Real.sqrt (v₁ + v₂), (v₁ + v₂) ^ 2 /
    (v₁ ^ 2 / ((n - 1 : ℕ) : ℝ) + v₂ ^ 2 / ((m - 1 : ℕ) : ℝ))⟩

def studentDensity (ν x : ℝ) : ℝ :=
  Real.Gamma ((ν + 1) / 2) / (Real.sqrt (ν * Real.pi) * Real.Gamma (ν / 2)) *
    (1 + x ^ 2 / ν) ^ (-(ν + 1) / 2)

/-- Appendix E's one-tailed test in the direction candidate > baseline. -/
def welchUpperPValue (statistic : WelchStatistic) : ℝ :=
  ∫ x in Set.Ioi statistic.t, studentDensity statistic.degreesOfFreedom x

def expectedAttentionDistance {n : ℕ} (pattern : Fin n → Fin n → ℝ) (query : Fin n) : ℝ :=
  ∑ key ∈ Finset.univ.filter (· ≤ query), ((query.val - key.val : ℕ) : ℝ) * pattern query key

theorem expectedAttentionDistance_bounds {n : ℕ} (pattern : Fin n → Fin n → ℝ) (query : Fin n)
    (hp : ∀ key, 0 ≤ pattern query key)
    (hs : ∑ key ∈ Finset.univ.filter (· ≤ query), pattern query key = 1) :
    expectedAttentionDistance pattern query ∈ Set.Icc (0 : ℝ) query.val := by
  constructor
  · exact Finset.sum_nonneg fun key _ => mul_nonneg (by positivity) (hp key)
  · calc
      expectedAttentionDistance pattern query ≤
          ∑ key ∈ Finset.univ.filter (· ≤ query), (query.val : ℝ) * pattern query key := by
        apply Finset.sum_le_sum
        intro key _
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.sub_le query.val key.val) (hp key)
      _ = query.val := by rw [← Finset.mul_sum, hs, mul_one]

def attentionDistanceFromQK {n d : ℕ} (q k : Fin n → Fin d → ℝ) (query : Fin n) : ℝ :=
  expectedAttentionDistance
    (Recurrent.MechanisticLoops.causalSoftmax (Matrix.of fun i j => dotProduct (q i) (k j))) query

def headMeanAttentionDistance {heads n : ℕ}
    (patterns : Fin heads → Fin n → Fin n → ℝ) (query : Fin n) : ℝ :=
  (∑ h, expectedAttentionDistance (patterns h) query) / heads

def controlledInputs {V : Type*} {length : ℕ} (x y : Fin length → V) : List V × List V :=
  let pre := List.ofFn x
  (pre ++ pre, pre ++ List.ofFn y)

def inductionQuery {length : ℕ} (q : Fin (length - 1)) : Fin (2 * length) :=
  ⟨length + q.val, by have := q.isLt; omega⟩

def inductionTarget {length : ℕ} (q : Fin (length - 1)) : Fin (2 * length) :=
  ⟨q.val + 1, by have := q.isLt; omega⟩

theorem inductionTarget_formula {length : ℕ} (q : Fin (length - 1)) :
    (inductionTarget q).val = (inductionQuery q).val - length + 1 := by
  simp [inductionTarget, inductionQuery]

/-- Appendix H's score for one head on a batch of paired attention matrices. -/
def prefixMatchingScore {samples length : ℕ}
    (repeated control : Fin samples → Fin (2 * length) → Fin (2 * length) → ℝ) : ℝ :=
  (∑ s, ∑ q : Fin (length - 1),
    (repeated s (inductionQuery q) (inductionTarget q) -
      control s (inductionQuery q) (inductionTarget q))) /
    ((samples : ℝ) * ((length - 1 : ℕ) : ℝ))

theorem prefixMatchingScore_self {samples length : ℕ}
    (patterns : Fin samples → Fin (2 * length) → Fin (2 * length) → ℝ) :
    prefixMatchingScore (length := length) patterns patterns = 0 := by
  simp [prefixMatchingScore]

/-- Linear interpolation between the two adjacent null order statistics. -/
def empiricalQuantile (samples : List ℝ) (p : ℝ) : Option ℝ := do
  let sorted := samples.mergeSort (fun a b => decide (a ≤ b))
  let rank := ((sorted.length - 1 : ℕ) : ℝ) * p
  let i := Nat.floor rank
  let low ← sorted[i]?
  let high := sorted[i + 1]?.getD low
  return low + (rank - i) * (high - low)

def aboveNullHeads {heads : ℕ} (nullScores : List ℝ) (scores : Fin heads → ℝ) : Option ℕ :=
  (empiricalQuantile nullScores (99 / 100)).map fun cutoff =>
    (Finset.univ.filter fun h => cutoff < scores h).card

/-- Appendix I's per-sequence relabeling by first occurrence. -/
def remapTokenIds (tokens : List ℕ) : List ℕ :=
  let alphabet := tokens.eraseDups
  tokens.map alphabet.idxOf

def mimeticQK {d : ℕ} (noise : Matrix (Fin d) (Fin d) ℝ) (α β : ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  α • noise + β • 1

def mimeticVO {d : ℕ} (noise : Matrix (Fin d) (Fin d) ℝ) (α β : ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  α • noise - β • 1

theorem mimeticQK_diag {d : ℕ} (noise : Matrix (Fin d) (Fin d) ℝ)
    (α β : ℝ) (i : Fin d) : mimeticQK noise α β i i = α * noise i i + β := by
  simp [mimeticQK, Matrix.smul_apply, smul_eq_mul]

theorem mimeticVO_diag {d : ℕ} (noise : Matrix (Fin d) (Fin d) ℝ)
    (α β : ℝ) (i : Fin d) : mimeticVO noise α β i i = α * noise i i - β := by
  simp [mimeticVO, Matrix.smul_apply, smul_eq_mul]

end
end NCA
