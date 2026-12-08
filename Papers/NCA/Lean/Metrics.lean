import Papers.ARB.Lean.Interface
import Papers.MechanisticLoops.Lean.MechanisticLoops
import Papers.NCA.Lean.Automata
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

/-- First checkpoint reaching the target in a chronologically ordered token-count trace. -/
def tokensToPerplexity (target : ℝ) (trace : List (ℕ × ℝ)) : Option ℕ :=
  (trace.find? fun checkpoint => decide (checkpoint.2 ≤ target)).map Prod.fst

def convergenceSpeedToFinal (baselinePPT ncaPPT : ℕ)
    (baseline nca : List (ℕ × ℝ)) : Option ℝ := do
  let final ← baseline.getLast?
  let baselinePT ← tokensToPerplexity final.2 baseline
  let ncaPT ← tokensToPerplexity final.2 nca
  if ncaPPT + ncaPT = 0 then none
  else some (convergenceSpeed baselinePPT baselinePT ncaPPT ncaPT)

/-- Figure 4(a)'s signed validation-perplexity change in percent. -/
def perplexityChangePercent (candidate baseline : ℝ) : ℝ :=
  100 * (candidate - baseline) / baseline

/-- Figures 3(c) and 4(b) take a reduction in perplexity as positive. -/
def perplexityImprovementPercent (candidate baseline : ℝ) : ℝ :=
  -perplexityChangePercent candidate baseline

/-- Table 4's difference of two pass rates on the percentage-point scale. -/
def percentagePointGain (candidate baseline : ℝ) : ℝ :=
  100 * (candidate - baseline)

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

def meanPassAtK {tasks : ℕ} (samples correct : Fin tasks → ℕ) (k : ℕ) : ℝ :=
  ArithmeticResidualBlocks.sampleMean fun task => passAtK (samples task) (correct task) k

/-- Normalize a task's mean score against uniform guessing and clamp at zero. -/
def normalizedChoiceScore (accuracy : ℝ) (choices : ℕ) : ℝ :=
  if 1 < choices then
    let chance := (1 : ℝ) / choices
    max 0 ((accuracy - chance) / (1 - chance))
  else accuracy

def bigBenchTaskScore {items : ℕ} (samples correct : Fin items → ℕ) (k choices : ℕ) : ℝ :=
  normalizedChoiceScore (meanPassAtK samples correct k) choices

def bigBenchTaskEligible (items : ℕ) : Prop := 100 < items

def reportedGsm8kHumanEvalK : Finset ℕ := {1, 8, 16, 32}
def reportedBigBenchK : Finset ℕ := {1, 2, 4}
def reportedDecodesPerRun : ℕ := 64
def reportedGsm8kTemperature : ℝ := 1 / 5
def reportedHumanEvalBigBenchTemperature : ℝ := 2 / 5
def reportedTopP : ℝ := 19 / 20

def decodingTemperatureSweep : List ℝ := [0, 1 / 5, 2 / 5, 3 / 5, 1]

def bestDecodingTemperature (score : ℝ → ℝ) : Option ℝ :=
  decodingTemperatureSweep.argmax score

theorem bestDecodingTemperature_spec (score : ℝ → ℝ) (temperature : ℝ)
    (h : bestDecodingTemperature score = some temperature) :
    temperature ∈ decodingTemperatureSweep ∧
      ∀ t ∈ decodingTemperatureSweep, score t ≤ score temperature := by
  obtain ⟨hmem, hmax, _⟩ := List.argmax_eq_some_iff.mp h
  exact ⟨hmem, hmax⟩

def relativeFrequency (tokens : List ℕ) (token : ℕ) : ℝ :=
  (tokens.count token : ℝ) / tokens.length

def computeOptimalBudget (parameters : ℕ) : ℕ := 20 * parameters

/-- Table 1's linear warmup and cosine decay, with a zero final rate. -/
def cosineWarmup (peak : ℝ) (step warmup total : ℕ) : ℝ :=
  if step < warmup then peak * step / warmup
  else if total ≤ step then 0
  else peak * (1 + Real.cos (Real.pi * (step - warmup : ℕ) / (total - warmup : ℕ))) / 2

def paperWarmupSteps (total : ℕ) : ℕ := total / 10

def sampleVariance {n : ℕ} (runs : Fin n → ℝ) : ℝ :=
  let avg := ArithmeticResidualBlocks.sampleMean runs
  (∑ i, (runs i - avg) ^ 2) / ((n - 1 : ℕ) : ℝ)

def sampleStd {n : ℕ} (runs : Fin n → ℝ) : ℝ :=
  Real.sqrt (sampleVariance runs)

def oneStdBand {n : ℕ} (runs : Fin n → ℝ) : ℝ × ℝ :=
  let avg := ArithmeticResidualBlocks.sampleMean runs
  let std := sampleStd runs
  (avg - std, avg + std)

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

def welchScorePValue {n m : ℕ} (candidate : Fin n → ℝ) (baseline : Fin m → ℝ) : ℝ :=
  welchUpperPValue (welch candidate baseline)

def welchPerplexityPValue {n m : ℕ} (candidate : Fin n → ℝ) (baseline : Fin m → ℝ) : ℝ :=
  welchUpperPValue (welch baseline candidate)

def paperSignificant (pValue : ℝ) : Prop := pValue < 1 / 20

/-- Table 3 reports N/A when the baseline's mean score is strictly larger. -/
def reportedScorePValue {n m : ℕ} (candidate : Fin n → ℝ) (baseline : Fin m → ℝ) : Option ℝ :=
  if ArithmeticResidualBlocks.sampleMean candidate < ArithmeticResidualBlocks.sampleMean baseline
  then none
  else some (welchScorePValue candidate baseline)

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

def keyAtDistance {n : ℕ} (query : Fin n) (distance : Fin (query.val + 1)) : Fin n :=
  ⟨query.val - distance.val, (Nat.sub_le _ _).trans_lt query.isLt⟩

private theorem sum_keys_by_distance {n : ℕ} (query : Fin n) (f : Fin n → ℝ) :
    (∑ key ∈ Finset.univ.filter (· ≤ query), f key) =
      ∑ distance : Fin (query.val + 1), f (keyAtDistance query distance) := by
  symm
  refine Finset.sum_bij (fun distance _ => keyAtDistance query distance) ?_ ?_ ?_ ?_
  · intro distance _
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.sub_le _ _⟩
  · intro a _ b _ hab
    have h := congrArg Fin.val hab
    have ha := a.isLt
    have hb := b.isLt
    change query.val - a.val = query.val - b.val at h
    exact Fin.ext (by omega)
  · intro key hkey
    have h : key.val ≤ query.val := (Finset.mem_filter.mp hkey).2
    refine ⟨⟨query.val - key.val, (Nat.sub_le _ _).trans_lt (Nat.lt_succ_self _)⟩,
      Finset.mem_univ _, Fin.ext ?_⟩
    change query.val - (query.val - key.val) = key.val
    omega
  · intro distance _
    rfl

/-- Appendix F's sum over displacements from the query to earlier or current keys. -/
def attentionDistanceFromOffsets {n d : ℕ} (q k : Fin n → Fin d → ℝ) (query : Fin n) : ℝ :=
  let scores := fun distance => dotProduct (q query) (k (keyAtDistance query distance))
  ∑ distance : Fin (query.val + 1), (distance.val : ℝ) * Gram.softmax scores distance

theorem attentionDistanceFromQK_eq_offsets {n d : ℕ} (q k : Fin n → Fin d → ℝ) (query : Fin n) :
    attentionDistanceFromQK q k query = attentionDistanceFromOffsets q k query := by
  have hnorm := sum_keys_by_distance query (fun j => Real.exp (dotProduct (q query) (k j)))
  unfold attentionDistanceFromQK expectedAttentionDistance attentionDistanceFromOffsets
  rw [sum_keys_by_distance query]
  apply Finset.sum_congr rfl
  intro distance _
  have hk : keyAtDistance query distance ≤ query := Nat.sub_le _ _
  have hi : query.val - (keyAtDistance query distance).val = distance.val := by
    have hd := distance.isLt
    change query.val - (query.val - distance.val) = distance.val
    omega
  simp only [hi, Recurrent.MechanisticLoops.causalSoftmax, Matrix.of_apply, if_pos hk,
    Gram.softmax, hnorm]

def headMeanPattern {heads n : ℕ} (patterns : Fin heads → Fin n → Fin n → ℝ)
    (query key : Fin n) : ℝ :=
  (∑ h, patterns h query key) / heads

def headMeanAttentionDistance {heads n : ℕ}
    (patterns : Fin heads → Fin n → Fin n → ℝ) (query : Fin n) : ℝ :=
  (∑ h, expectedAttentionDistance (patterns h) query) / heads

theorem headMeanAttentionDistance_eq {heads n : ℕ}
    (patterns : Fin heads → Fin n → Fin n → ℝ) (query : Fin n) :
    headMeanAttentionDistance patterns query = expectedAttentionDistance (headMeanPattern patterns) query := by
  simp only [headMeanAttentionDistance, headMeanPattern, expectedAttentionDistance,
    ← mul_div_assoc, Finset.mul_sum, ← Finset.sum_div]
  rw [Finset.sum_comm]

def controlledInputs {V : Type*} {length : ℕ} (x y : Fin length → V) : List V × List V :=
  let pre := List.ofFn x
  (pre ++ pre, pre ++ List.ofFn y)

theorem controlledInputs_lengths {V : Type*} {length : ℕ} (x y : Fin length → V) :
    (controlledInputs x y).1.length = 2 * length ∧
      (controlledInputs x y).2.length = 2 * length := by
  simp [controlledInputs, two_mul]

def inductionQuery {length : ℕ} (q : Fin (length - 1)) : Fin (2 * length) :=
  ⟨length + q.val, by have := q.isLt; omega⟩

theorem inductionQuery_second_half {length : ℕ} (q : Fin (length - 1)) :
    length ≤ (inductionQuery q).val :=
  Nat.le_add_right _ _

def inductionTarget {length : ℕ} (q : Fin (length - 1)) : Fin (2 * length) :=
  ⟨q.val + 1, by have := q.isLt; omega⟩

theorem inductionTarget_formula {length : ℕ} (q : Fin (length - 1)) :
    (inductionTarget q).val = (inductionQuery q).val - length + 1 := by
  simp [inductionTarget, inductionQuery]

theorem inductionTarget_first_half {length : ℕ} (q : Fin (length - 1)) :
    (inductionTarget q).val < length := by
  have hq := q.isLt
  change q.val + 1 < length
  omega

def probeRepeatLengths : Finset ℕ := {16, 32, 48, 64, 96}
def probeSampleCount : ℕ := 256
def probeModelsPerGroup : ℕ := 4

/-- Appendix H's paired score with denominator N times the size of the eligible query set. -/
def prefixMatchingScoreOn {samples length : ℕ} (queries : Finset (Fin (length - 1)))
    (repeated control : Fin samples → Fin (2 * length) → Fin (2 * length) → ℝ) : ℝ :=
  (∑ s, ∑ q ∈ queries,
    (repeated s (inductionQuery q) (inductionTarget q) -
      control s (inductionQuery q) (inductionTarget q))) /
    ((samples : ℝ) * queries.card)

def prefixMatchingScore {samples length : ℕ}
    (repeated control : Fin samples → Fin (2 * length) → Fin (2 * length) → ℝ) : ℝ :=
  prefixMatchingScoreOn (length := length) Finset.univ repeated control

theorem prefixMatchingScore_full {samples length : ℕ}
    (repeated control : Fin samples → Fin (2 * length) → Fin (2 * length) → ℝ) :
    prefixMatchingScore (length := length) repeated control =
      (∑ s, ∑ q : Fin (length - 1),
        (repeated s (inductionQuery q) (inductionTarget q) -
          control s (inductionQuery q) (inductionTarget q))) /
        ((samples : ℝ) * ((length - 1 : ℕ) : ℝ)) := by
  simp [prefixMatchingScore, prefixMatchingScoreOn]

theorem prefixMatchingScore_self {samples length : ℕ}
    (patterns : Fin samples → Fin (2 * length) → Fin (2 * length) → ℝ) :
    prefixMatchingScore (length := length) patterns patterns = 0 := by
  simp [prefixMatchingScore, prefixMatchingScoreOn]

def pooledNullScores {models layers heads : ℕ}
    (scores : Fin models → Fin layers → Fin heads → ℝ) : List ℝ :=
  List.ofFn fun i : Fin (models * layers * heads) =>
    let indexed := finProdFinEquiv.symm i
    let ml := finProdFinEquiv.symm indexed.1
    scores ml.1 ml.2 indexed.2

theorem pooledNullScores_length {models layers heads : ℕ}
    (scores : Fin models → Fin layers → Fin heads → ℝ) :
    (pooledNullScores scores).length = models * layers * heads := by
  simp [pooledNullScores]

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

def aboveNullModelHeads {models layers heads : ℕ}
    (randomScores : Fin models → Fin layers → Fin heads → ℝ)
    (modelScores : Fin layers → Fin heads → ℝ) : Option ℕ :=
  aboveNullHeads (pooledNullScores randomScores) fun i : Fin (layers * heads) =>
    let lh := finProdFinEquiv.symm i
    modelScores lh.1 lh.2

/-- Appendix I's per-sequence relabeling by first occurrence. -/
def remapTokenIds (tokens : List ℕ) : List ℕ :=
  let alphabet := tokens.eraseDups
  tokens.map alphabet.idxOf

theorem remapTokenIds_lt {tokens : List ℕ} {id : ℕ} (h : id ∈ remapTokenIds tokens) :
    id < tokens.eraseDups.length := by
  obtain ⟨token, htoken, rfl⟩ := List.mem_map.mp h
  exact List.idxOf_lt_length_iff.2 (by simpa using htoken)

private theorem eraseDupsLoop_length_le (rest kept : List ℕ) :
    (List.eraseDupsBy.loop (· == ·) rest kept).length ≤ rest.length + kept.length := by
  induction rest generalizing kept with
  | nil => simp [List.eraseDupsBy.loop]
  | cons x tail ih =>
    unfold List.eraseDupsBy.loop
    split
    · have h := ih kept
      simp only [List.length_cons]
      omega
    · have h := ih (x :: kept)
      simp only [List.length_cons] at h ⊢
      omega

theorem remapVocabulary_limit {tokens : List ℕ} (h : tokens.length ≤ paperContextLimit) :
    tokens.eraseDups.length ≤ paperContextLimit := by
  have hl : tokens.eraseDups.length ≤ tokens.length := by
    simpa [List.eraseDups, List.eraseDupsBy] using eraseDupsLoop_length_le tokens []
  exact hl.trans h

theorem remapTokenIds_belowContext {tokens : List ℕ} {id : ℕ}
    (h : tokens.length ≤ paperContextLimit) (hid : id ∈ remapTokenIds tokens) :
    id < paperContextLimit :=
  (remapTokenIds_lt hid).trans_le (remapVocabulary_limit h)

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

def mimeticScales : Finset ℝ := {0, 1 / 5, 1 / 2}

def projectionProductResidual {d rank : ℕ}
    (left right : Matrix (Fin d) (Fin rank) ℝ) (target : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  left * rightᵀ - target

theorem projectionProduct_eq_target_add_residual {d rank : ℕ}
    (left right : Matrix (Fin d) (Fin rank) ℝ) (target : Matrix (Fin d) (Fin d) ℝ) :
    left * rightᵀ = target + projectionProductResidual left right target := by
  unfold projectionProductResidual
  abel

section Mimetic

open scoped Matrix.Norms.Frobenius

/-- Appendix J's two product approximations at explicitly chosen tolerances. -/
def mimeticApproximation {d qkRank voRank : ℕ}
    (wQ wK : Matrix (Fin d) (Fin qkRank) ℝ) (wV wProj : Matrix (Fin d) (Fin voRank) ℝ)
    (z₁ z₂ : Matrix (Fin d) (Fin d) ℝ) (α₁ β₁ α₂ β₂ εQK εVO : ℝ) : Prop :=
  ‖projectionProductResidual wQ wK (mimeticQK z₁ α₁ β₁)‖ ≤ εQK ∧
    ‖projectionProductResidual wV wProj (mimeticVO z₂ α₂ β₂)‖ ≤ εVO

end Mimetic

end
end NCA
