import Papers.GRAM.Lean.Architecture
import Papers.ARB.Lean.Interface
import Mathlib.Data.List.MinMax
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! Equations (1)–(19), Algorithm 1, and the validation protocol. -/

open scoped BigOperators

namespace HRMerge
noncomputable section

abbrev mean := @ArithmeticResidualBlocks.sampleMean

def populationVariance {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i, (x i - mean x) ^ 2) / n

def populationStd {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  Real.sqrt (populationVariance x)

def headroom (expert base : ℝ) : ℝ := max 0 (1 - base / expert)

theorem headroom_bounds {expert base : ℝ} (he : 0 < expert) (hb : 0 ≤ base) :
    headroom expert base ∈ Set.Icc (0 : ℝ) 1 :=
  ⟨le_max_left _ _, max_le zero_le_one (sub_le_self _ (div_nonneg hb he.le))⟩

theorem headroom_zero_of_le {expert base : ℝ} (he : 0 < expert) (h : expert ≤ base) :
    headroom expert base = 0 := by
  unfold headroom
  exact max_eq_left (sub_nonpos.mpr ((le_div_iff₀ he).2 (by simpa only [one_mul] using h)))

def temperature {n : ℕ} (c : ℝ) (gaps : Fin n → ℝ) : ℝ :=
  c * populationStd gaps

def headroomWeights {n : ℕ} (c : ℝ) (gaps : Fin n → ℝ) (t : Fin n) : ℝ :=
  let τ := temperature c gaps
  if 0 < τ then (n : ℝ) * Gram.softmax (fun i => gaps i / τ) t else 1

theorem headroomWeights_sum {n : ℕ} [Nonempty (Fin n)] (c : ℝ) (gaps : Fin n → ℝ) :
    ∑ t, headroomWeights c gaps t = n := by
  by_cases h : 0 < temperature c gaps
  · simp only [headroomWeights, if_pos h, ← Finset.mul_sum, Gram.softmax_sum, mul_one]
  · simp [headroomWeights, h]

theorem headroomWeights_mean {n : ℕ} [Nonempty (Fin n)] (c : ℝ) (gaps : Fin n → ℝ) :
    mean (headroomWeights c gaps) = 1 := by
  have hn : (n : ℝ) ≠ 0 := by
    obtain ⟨i⟩ := ‹Nonempty (Fin n)›
    exact_mod_cast (show n ≠ 0 from (Nat.zero_lt_of_lt i.isLt).ne')
  change (∑ t, headroomWeights c gaps t) / (n : ℝ) = 1
  rw [headroomWeights_sum, div_self hn]

theorem headroomWeights_const {n : ℕ} (c value : ℝ) (t : Fin n) :
    headroomWeights c (fun _ : Fin n => value) t = 1 := by
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (Nat.zero_lt_of_lt t.isLt))
  have hm : mean (fun _ : Fin n => value) = value := by
    change (∑ _i : Fin n, value) / (n : ℝ) = value
    rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ,
      Fintype.card_fin, mul_comm, mul_div_cancel_right₀ _ hn]
  simp [headroomWeights, temperature, populationStd, populationVariance, hm]

theorem headroomWeights_mono {n : ℕ} (c : ℝ) (gaps : Fin n → ℝ) {i j : Fin n}
    (h : gaps i ≤ gaps j) : headroomWeights c gaps i ≤ headroomWeights c gaps j := by
  by_cases ht : 0 < temperature c gaps
  · have hs : 0 ≤ ∑ t, Real.exp (gaps t / temperature c gaps) :=
      Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
    simp only [headroomWeights, if_pos ht, Gram.softmax]
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right
      (Real.exp_le_exp.mpr (div_le_div_of_nonneg_right h ht.le)) hs) (by positivity)
  · simp [headroomWeights, ht]

def normalizedAccuracy {n : ℕ} (expert actual : Fin n → ℝ) : ℝ :=
  mean (fun t => actual t / expert t)

theorem normalizedAccuracy_sub {n : ℕ} (expert candidate base : Fin n → ℝ) :
    normalizedAccuracy expert (fun t => candidate t - base t) =
      normalizedAccuracy expert candidate - normalizedAccuracy expert base := by
  simp [normalizedAccuracy, ArithmeticResidualBlocks.sampleMean, sub_div, Finset.sum_sub_distrib]

def taskAccuracyPercent (expert actual : ℝ) : ℝ := 100 * actual / expert

def testNormalizedAccuracy {n : ℕ} (expertTest actualTest : Fin n → ℝ) : ℝ :=
  100 * normalizedAccuracy expertTest actualTest

theorem testNormalizedAccuracy_mean {n : ℕ} (expertTest actualTest : Fin n → ℝ) :
    testNormalizedAccuracy expertTest actualTest =
      mean (fun t => taskAccuracyPercent (expertTest t) (actualTest t)) := by
  simp only [testNormalizedAccuracy, normalizedAccuracy, ArithmeticResidualBlocks.sampleMean,
    taskAccuracyPercent, mul_div_assoc, ← Finset.mul_sum]

def selectStrength (score : ℝ → ℝ) (grid : List ℝ) : ℝ :=
  ((0 :: grid).argmax score).getD 0

private theorem strengthArgmax (score : ℝ → ℝ) (grid : List ℝ) :
    (0 :: grid).argmax score = some (selectStrength score grid) := by
  cases h : (0 :: grid).argmax score with
  | none =>
    have hn := List.argmax_eq_none.mp h
    cases hn
  | some a => simp [selectStrength, h]

theorem selectStrength_spec (score : ℝ → ℝ) (grid : List ℝ) :
    selectStrength score grid ∈ 0 :: grid ∧
      ∀ a ∈ 0 :: grid, score a ≤ score (selectStrength score grid) := by
  obtain ⟨hm, hmax, _⟩ := List.argmax_eq_some_iff.mp (strengthArgmax score grid)
  exact ⟨hm, hmax⟩

theorem selectStrength_no_worse (score : ℝ → ℝ) (grid : List ℝ) :
    score 0 ≤ score (selectStrength score grid) :=
  (selectStrength_spec score grid).2 _ (by simp)

/-- Appendix B.1's conversion from accuracy ratios to percentages preserves selection. -/
theorem selectStrength_scale (score : ℝ → ℝ) (grid : List ℝ) {scale : ℝ} (hscale : 0 < scale) :
    selectStrength (fun a => scale * score a) grid = selectStrength score grid := by
  obtain ⟨hm, hmax, hfirst⟩ := List.argmax_eq_some_iff.mp (strengthArgmax score grid)
  have harg : (0 :: grid).argmax (fun a => scale * score a) = some (selectStrength score grid) := by
    refine List.argmax_eq_some_iff.mpr ⟨hm, ?_, ?_⟩
    · intro a ha
      exact mul_le_mul_of_nonneg_left (hmax a ha) hscale.le
    · intro a ha hs
      exact hfirst a ha (le_of_mul_le_mul_left hs hscale)
  exact Option.some.inj ((strengthArgmax (fun a => scale * score a) grid).symm.trans harg)

/-- Candidate zero appears first, so ties with the base choose zero. -/
theorem selectStrength_zero (score : ℝ → ℝ) (grid : List ℝ)
    (h : ∀ a ∈ 0 :: grid, score a ≤ score 0) : selectStrength score grid = 0 := by
  have h0 : (0 :: grid).argmax score = some 0 :=
    List.argmax_eq_some_iff.mpr ⟨by simp, h, by intro a _ _; simp⟩
  exact Option.some.inj ((strengthArgmax score grid).symm.trans h0)

def selectStrengthWithMargin (margin : ℝ) (score : ℝ → ℝ) (grid : List ℝ) : ℝ :=
  let best := selectStrength score grid
  if score 0 + margin < score best then best else 0

theorem selectStrengthWithMargin_no_worse {margin : ℝ} (hm : 0 ≤ margin)
    (score : ℝ → ℝ) (grid : List ℝ) :
    score 0 ≤ score (selectStrengthWithMargin margin score grid) := by
  by_cases h : score 0 + margin < score (selectStrength score grid)
  · simp only [selectStrengthWithMargin, if_pos h]
    linarith
  · simp [selectStrengthWithMargin, h]

/-- Appendix H's evaluated prefix. The baseline is scored separately at strength zero. -/
def earlyStopPrefix (score : ℝ → ℝ) (minimum : ℝ) (patience : ℕ) :
    ℝ → ℕ → List ℝ → List ℝ
  | _, _, [] => []
  | best, misses, a :: tail =>
    let s := score a
    let misses' := if minimum ≤ a ∧ s ≤ best then misses + 1 else 0
    a :: if patience ≤ misses' then [] else
      earlyStopPrefix score minimum patience (max best s) misses' tail

def selectEarlyStrength (score : ℝ → ℝ) (minimum : ℝ) (patience : ℕ) (grid : List ℝ) : ℝ :=
  selectStrength score (earlyStopPrefix score minimum patience (score 0) 0 grid)

theorem selectEarlyStrength_no_worse (score : ℝ → ℝ) (minimum : ℝ) (patience : ℕ)
    (grid : List ℝ) : score 0 ≤ score (selectEarlyStrength score minimum patience grid) :=
  selectStrength_no_worse _ _

def validationMargin : ℝ := 1 / 2000

def fineStrengthGrid : List ℝ :=
  (List.range 21).map (fun i => (i : ℝ) / 20)

def coarseStrengthGrid : List ℝ :=
  (List.range 11).map (fun i => (i : ℝ) / 10)

def temperatureGrid : List ℝ :=
  (List.range 30).map (fun i => ((i : ℝ) + 1) / 10)

def arithmeticScaleGrid : List ℝ :=
  (List.range 30).map (fun i => ((i : ℝ) + 1) / 30)

/-- Stage zero uses the base method's own criterion and scale grid. -/
def selectBaseScale (score : ℝ → ℝ) (grid : List ℝ) : Option ℝ := grid.argmax score

theorem selectBaseScale_spec (score : ℝ → ℝ) (grid : List ℝ) {scale : ℝ}
    (h : selectBaseScale score grid = some scale) :
    scale ∈ grid ∧ ∀ a ∈ grid, score a ≤ score scale := by
  obtain ⟨hm, hmax, _⟩ := List.argmax_eq_some_iff.mp h
  exact ⟨hm, hmax⟩

def chooseTemperature (temperatures strengths : List ℝ) (margin baseline : ℝ)
    (score : ℝ → ℝ → ℝ) : Option ℝ := do
  let value := fun c => score c (selectStrength (score c) strengths)
  let best ← temperatures.argmax value
  if baseline + margin < value best then some best else none

def calibrateFirstNonflat (temperatures strengths : List ℝ) (margin : ℝ)
    (cells : List (ℝ × (ℝ → ℝ → ℝ))) : Option ℝ :=
  cells.findSome? (fun cell => chooseTemperature temperatures strengths margin cell.1 cell.2)

section Models

variable {W : Type*} [AddCommGroup W] [Module ℝ W]

abbrev MergeOperator (W : Type*) (tasks : ℕ) := (Fin tasks → W) → W

def taskVector (backbone expert : W) : W := expert - backbone

def baseDirection {n : ℕ} (merge : MergeOperator W n) (backbone : W) (experts : Fin n → W) : W :=
  merge (fun t => taskVector backbone (experts t))

def stageZero (backbone : W) (scale : ℝ) (direction : W) : W :=
  backbone + scale • direction

def residual (delta : W) (scale : ℝ) (direction : W) : W :=
  delta - scale • direction

def refinementDirection {n : ℕ} (merge : MergeOperator W n) (weights : Fin n → ℝ)
    (residuals : Fin n → W) : W :=
  merge (fun t => weights t • residuals t)

def candidateModel (base direction : W) (strength : ℝ) : W :=
  base + strength • direction

@[simp] theorem candidateModel_zero (base direction : W) : candidateModel base direction 0 = base := by
  simp [candidateModel]

structure Stage (W : Type*) (n : ℕ) where
  base : W
  gaps : Fin n → ℝ
  weights : Fin n → ℝ
  direction : W

def buildStage {n : ℕ} (backbone : W) (experts : Fin n → W)
    (mergeBase mergeRefinement : MergeOperator W n) (α₀ c : ℝ)
    (expertValidation : Fin n → ℝ) (validate : W → Fin n → ℝ) : Stage W n :=
  let update := baseDirection mergeBase backbone experts
  let base := stageZero backbone α₀ update
  let gaps := fun t => headroom (expertValidation t) (validate base t)
  let weights := headroomWeights c gaps
  let residuals := fun t => residual (taskVector backbone (experts t)) α₀ update
  ⟨base, gaps, weights, refinementDirection mergeRefinement weights residuals⟩

def mapStageDirection {n : ℕ} (stage : Stage W n) (transform : W → W) : Stage W n :=
  { stage with direction := transform stage.direction }

def strengthObjective {n : ℕ} (stage : Stage W n) (expertValidation : Fin n → ℝ)
    (validate : W → Fin n → ℝ) (α : ℝ) : ℝ :=
  normalizedAccuracy expertValidation (validate (candidateModel stage.base stage.direction α))

def hrMerge {n : ℕ} (stage : Stage W n) (expertValidation : Fin n → ℝ)
    (validate : W → Fin n → ℝ) (grid : List ℝ) : W :=
  candidateModel stage.base stage.direction (selectStrength (strengthObjective stage expertValidation validate) grid)

/-- Proposition 1 and equation (19), for any fixed validation criterion. -/
theorem validation_fail_closed (base direction : W) (Φ : W → ℝ) (grid : List ℝ) :
    Φ base ≤ Φ (candidateModel base direction (selectStrength (fun a => Φ (candidateModel base direction a)) grid)) := by
  simpa only [candidateModel_zero] using
    selectStrength_no_worse (fun a => Φ (candidateModel base direction a)) grid

theorem hrMerge_validation {n : ℕ} (stage : Stage W n) (expertValidation : Fin n → ℝ)
    (validate : W → Fin n → ℝ) (grid : List ℝ) :
    normalizedAccuracy expertValidation (validate stage.base) ≤
      normalizedAccuracy expertValidation (validate (hrMerge stage expertValidation validate grid)) :=
  validation_fail_closed stage.base stage.direction
    (fun model => normalizedAccuracy expertValidation (validate model)) grid

def fixedMerge {n : ℕ} (coefficients : Fin n → ℝ) (vectors : Fin n → W) : W :=
  ∑ t, coefficients t • vectors t

end Models

def topCoordinates {d : ℕ} (values : Fin d → ℝ) (count : ℕ) : List (Fin d) :=
  ((List.finRange d).mergeSort (fun i j => decide (|values j| ≤ |values i|))).take count

theorem topCoordinates_length {d : ℕ} (values : Fin d → ℝ) (count : ℕ) :
    (topCoordinates values count).length = min count d := by
  simp [topCoordinates]

def topPercentageCount (dimension : ℕ) (percent : ℝ) : ℕ :=
  min dimension (Nat.floor (dimension * percent / 100))

def topMask {d : ℕ} (values : Fin d → ℝ) (count : ℕ) (i : Fin d) : ℝ :=
  if i ∈ topCoordinates values count then 1 else 0

def patchedModel {d : ℕ} (base values : Fin d → ℝ) (count : ℕ) : Fin d → ℝ :=
  fun i => base i + topMask values count i * values i

theorem patchedModel_full {d : ℕ} (base values : Fin d → ℝ) :
    patchedModel base values d = base + values := by
  have hfull : topCoordinates values d =
      (List.finRange d).mergeSort (fun i j => decide (|values j| ≤ |values i|)) := by
    unfold topCoordinates
    exact List.take_of_length_le (by simp)
  funext i
  simp [patchedModel, topMask, hfull]

theorem fullResidualPatch_recovers {d : ℕ} (backbone expert direction : Fin d → ℝ) (α₀ : ℝ) :
    patchedModel (stageZero backbone α₀ direction) (residual (taskVector backbone expert) α₀ direction) d =
      expert := by
  rw [patchedModel_full]
  unfold stageZero residual taskVector
  abel

def patchInterference {d n : ℕ} (base : Fin d → ℝ) (residuals : Fin n → Fin d → ℝ)
    (validate : (Fin d → ℝ) → Fin n → ℝ) (count : ℕ) (source target : Fin n) : ℝ :=
  100 * (validate (patchedModel base (residuals source) count) target - validate base target)

end
end HRMerge
