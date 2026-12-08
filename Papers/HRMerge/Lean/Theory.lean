import Papers.HRMerge.Lean.Core
import Papers.NCA.Lean.Metrics
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Data.ENNReal.Inv

/-! Equations (20)–(29), the transfer bound, and the fixed-coefficient second round. -/

open scoped BigOperators ENNReal
open MeasureTheory

namespace HRMerge
noncomputable section

def correct {Y : Type*} [DecidableEq Y] (prediction truth : Y) : ℝ :=
  if prediction = truth then 1 else 0

def disagreement {Y : Type*} [DecidableEq Y] (base candidate : Y) : ℝ :=
  if candidate = base then 0 else 1

def pairedDifference {Y : Type*} [DecidableEq Y] (base candidate truth : Y) : ℝ :=
  correct candidate truth - correct base truth

theorem pairedDifference_values {Y : Type*} [DecidableEq Y] (base candidate truth : Y) :
    pairedDifference base candidate truth ∈ ({-1, 0, 1} : Finset ℝ) := by
  by_cases hb : base = truth <;> by_cases hc : candidate = truth <;>
    simp [pairedDifference, correct, hb, hc]

theorem pairedDifference_zero_of_agree {Y : Type*} [DecidableEq Y] (base candidate truth : Y)
    (h : candidate = base) : pairedDifference base candidate truth = 0 := by
  simp [pairedDifference, h]

theorem pairedDifference_sq_le {Y : Type*} [DecidableEq Y] (base candidate truth : Y) :
    pairedDifference base candidate truth ^ 2 ≤ disagreement base candidate := by
  by_cases h : candidate = base
  · subst candidate
    simp [pairedDifference, disagreement]
  · have hs : disagreement base candidate = 1 := if_neg h
    rw [hs]
    by_cases hb : base = truth <;> by_cases hc : candidate = truth <;>
      norm_num [pairedDifference, correct, hb, hc]

theorem pairedDifference_unit {Y : Type*} [DecidableEq Y] (base candidate truth : Y) :
    (pairedDifference base candidate truth + 1) / 2 ∈ Set.Icc (0 : ℝ) 1 := by
  by_cases hb : base = truth <;> by_cases hc : candidate = truth <;>
    norm_num [pairedDifference, correct, hb, hc]

def empiricalDisagreement {n : ℕ} {Y : Type*} [DecidableEq Y] (base candidate : Fin n → Y) : ℝ :=
  mean (fun i => disagreement (base i) (candidate i))

def expectedAccuracy {Ω Y : Type*} [MeasurableSpace Ω] [DecidableEq Y] (μ : Measure Ω)
    (prediction truth : Ω → Y) : ℝ :=
  ∫ x, correct (prediction x) (truth x) ∂μ

theorem expectedAccuracy_sub {Ω Y : Type*} [MeasurableSpace Ω] [DecidableEq Y] (μ : Measure Ω)
    (base candidate truth : Ω → Y)
    (hb : Integrable (fun x => correct (base x) (truth x)) μ)
    (hc : Integrable (fun x => correct (candidate x) (truth x)) μ) :
    expectedAccuracy μ candidate truth - expectedAccuracy μ base truth =
      ∫ x, pairedDifference (base x) (candidate x) (truth x) ∂μ :=
  (integral_sub hc hb).symm

theorem expectedSquaredDifference_le {Ω Y : Type*} [MeasurableSpace Ω] [DecidableEq Y]
    (μ : Measure Ω) (base candidate truth : Ω → Y)
    (hs : MeasurableSet {x | candidate x ≠ base x})
    (hd : Integrable (fun x => pairedDifference (base x) (candidate x) (truth x) ^ 2) μ)
    (hi : Integrable (fun x => disagreement (base x) (candidate x)) μ) :
    (∫ x, pairedDifference (base x) (candidate x) (truth x) ^ 2 ∂μ) ≤
      μ.real {x | candidate x ≠ base x} := by
  have heq : (fun x => disagreement (base x) (candidate x)) =
      Set.indicator {x | candidate x ≠ base x} (1 : Ω → ℝ) := by
    funext x
    by_cases h : candidate x = base x <;> simp [disagreement, Set.indicator, h]
  rw [← integral_indicator_one hs, ← heq]
  exact integral_mono hd hi fun x => pairedDifference_sq_le _ _ _

private theorem sampleVariance_le_raw {n : ℕ} (hn : 1 < n) (x : Fin n → ℝ) :
    NCA.sampleVariance x ≤ (∑ i, (x i) ^ 2) / ((n - 1 : ℕ) : ℝ) := by
  let avg := mean x
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  have hmean : (∑ i, x i) = (n : ℝ) * avg := by
    change (∑ i, x i) = (n : ℝ) * ((∑ i, x i) / n)
    field_simp
  have hconst : (n : ℝ) * avg ^ 2 = ∑ _i : Fin n, avg ^ 2 := by simp
  have hexpand : (∑ i, (x i - avg) ^ 2) =
      (∑ i, (x i) ^ 2) - 2 * avg * (∑ i, x i) + (n : ℝ) * avg ^ 2 := by
    rw [hconst, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  change (∑ i, (x i - avg) ^ 2) / ((n - 1 : ℕ) : ℝ) ≤ _
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [hexpand, hmean]
  calc
    _ = (∑ i, (x i) ^ 2) - (n : ℝ) * avg ^ 2 := by ring
    _ ≤ _ := sub_le_self _ (by positivity)

theorem empiricalVariance_le_disagreement {n : ℕ} {Y : Type*} [DecidableEq Y] (hn : 1 < n)
    (base candidate truth : Fin n → Y) :
    NCA.sampleVariance (fun i => pairedDifference (base i) (candidate i) (truth i)) ≤
      ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) * empiricalDisagreement base candidate := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  have hd : ((n - 1 : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (show n - 1 ≠ 0 by omega)
  calc
    _ ≤ (∑ i, pairedDifference (base i) (candidate i) (truth i) ^ 2) / ((n - 1 : ℕ) : ℝ) :=
      sampleVariance_le_raw hn _
    _ ≤ (∑ i, disagreement (base i) (candidate i)) / ((n - 1 : ℕ) : ℝ) :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => pairedDifference_sq_le _ _ _) (by positivity)
    _ = _ := by
      change (∑ i, disagreement (base i) (candidate i)) / ((n - 1 : ℕ) : ℝ) =
        ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) * ((∑ i, disagreement (base i) (candidate i)) / n)
      field_simp

def candidateSet (baseScales temperatures strengths : Finset ℝ) : Finset (ℝ × ℝ × ℝ) :=
  baseScales ×ˢ (temperatures ×ˢ insert 0 strengths)

theorem candidateSet_card (baseScales temperatures strengths : Finset ℝ) :
    (candidateSet baseScales temperatures strengths).card =
      baseScales.card * temperatures.card * (insert 0 strengths).card := by
  simp [candidateSet, Nat.mul_assoc]

def reportedCandidateCount : ℕ := 30 * 30 * 21
theorem reportedCandidateCount_eq : reportedCandidateCount = 18900 := by decide

def confidenceLog (candidates : ℕ) (δ : ℝ) : ℝ := Real.log (2 * candidates / δ)

def taskConfidenceLog (tasks candidates : ℕ) (δ : ℝ) : ℝ :=
  confidenceLog (tasks * candidates) δ

def bernsteinPenalty (n : ℕ) (variance logFactor : ℝ) : ℝ :=
  Real.sqrt (2 * variance * logFactor / n) + 14 * logFactor / (3 * ((n - 1 : ℕ) : ℝ))

def unitBernsteinPenalty (n : ℕ) (variance logFactor : ℝ) : ℝ :=
  Real.sqrt (2 * variance * logFactor / n) + 7 * logFactor / (3 * ((n - 1 : ℕ) : ℝ))

theorem bernsteinPenalty_rescale (n : ℕ) {variance L : ℝ}
    (hV : 0 ≤ variance) (hL : 0 ≤ L) :
    bernsteinPenalty n variance L = 2 * unitBernsteinPenalty n (variance / 4) L := by
  have hr : 2 * (variance / 4) * L / n = (2 * variance * L / n) / 4 := by ring
  have hp : 0 ≤ 2 * variance * L / (n : ℝ) := by positivity
  rw [bernsteinPenalty, unitBernsteinPenalty, hr, Real.sqrt_div hp 4,
    show Real.sqrt (4 : ℝ) = 2 by norm_num]
  ring

/-- Convert the unit-interval upper tail on the complemented difference to (26). -/
theorem bernstein_lower_from_unit {n : ℕ} {expected observed variance L : ℝ}
    (hV : 0 ≤ variance) (hL : 0 ≤ L)
    (h : (1 - expected) / 2 ≤ (1 - observed) / 2 + unitBernsteinPenalty n (variance / 4) L) :
    observed - bernsteinPenalty n variance L ≤ expected := by
  rw [bernsteinPenalty_rescale n hV hL]
  linarith

def transferSlack (n : ℕ) (disagreementRate logFactor : ℝ) : ℝ :=
  Real.sqrt (2 * disagreementRate * logFactor / ((n - 1 : ℕ) : ℝ)) +
    14 * logFactor / (3 * ((n - 1 : ℕ) : ℝ))

theorem bernsteinPenalty_le_slack {n : ℕ} (hn : 1 < n) {variance rate logFactor : ℝ}
    (hlog : 0 ≤ logFactor) (hV : variance ≤ ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) * rate) :
    bernsteinPenalty n variance logFactor ≤ transferSlack n rate logFactor := by
  have hnr : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hdr : (0 : ℝ) < (n - 1 : ℕ) := by exact_mod_cast (show 0 < n - 1 by omega)
  have hr : 2 * variance * logFactor / n ≤ 2 * rate * logFactor / ((n - 1 : ℕ) : ℝ) := by
    calc
      2 * variance * logFactor / n ≤
        2 * (((n : ℝ) / ((n - 1 : ℕ) : ℝ)) * rate) * logFactor / n :=
        div_le_div_of_nonneg_right
          (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hV (by norm_num)) hlog) hnr.le
      _ = 2 * rate * logFactor / ((n - 1 : ℕ) : ℝ) := by
        field_simp
  exact add_le_add (Real.sqrt_le_sqrt hr) le_rfl

/-- Equations (21)–(22) follow from (26) at the selected candidate. -/
theorem transfer_from_paired_bound {n : ℕ} (hn : 1 < n) {candidate base observed variance rate L : ℝ}
    (hL : 0 ≤ L) (hObserved : 0 ≤ observed)
    (hV : variance ≤ ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) * rate)
    (hBernstein : observed - bernsteinPenalty n variance L ≤ candidate - base) :
    base - transferSlack n rate L ≤ candidate := by
  have hpen := bernsteinPenalty_le_slack hn hL hV
  linarith

theorem normalizedTransfer_from_task_bounds {tasks : ℕ}
    (expert candidate base observed slack : Fin tasks → ℝ)
    (hpos : ∀ t, 0 < expert t)
    (hobs : 0 ≤ normalizedAccuracy expert observed)
    (ht : ∀ t, base t + observed t - slack t ≤ candidate t) :
    normalizedAccuracy expert base - normalizedAccuracy expert slack ≤
      normalizedAccuracy expert candidate := by
  calc
    _ ≤ normalizedAccuracy expert base + normalizedAccuracy expert observed -
        normalizedAccuracy expert slack := by linarith
    _ = normalizedAccuracy expert (fun t => base t + observed t - slack t) := by
      simp [normalizedAccuracy, ArithmeticResidualBlocks.sampleMean, sub_div, add_div,
        Finset.sum_add_distrib, Finset.sum_sub_distrib]
    _ ≤ _ := div_le_div_of_nonneg_right
      (Finset.sum_le_sum fun t _ => div_le_div_of_nonneg_right (ht t) (hpos t).le) (by positivity)

/-- A fixed finite candidate family allows one union bound over the one-candidate tails. -/
theorem finite_failure_mass {Ω I : Type*} [MeasurableSpace Ω] [Fintype I] [Nonempty I]
    (μ : Measure Ω) (bad : I → Set Ω) (δ : ℝ≥0∞)
    (h : ∀ i, μ (bad i) ≤ δ / (Fintype.card I : ℝ≥0∞)) :
    μ (⋃ i, bad i) ≤ δ := by
  have hcard : (Fintype.card I : ℝ≥0∞) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  calc
    _ ≤ ∑' i, μ (bad i) := measure_iUnion_le _
    _ = ∑ i, μ (bad i) := tsum_fintype _
    _ ≤ ∑ _i : I, δ / (Fintype.card I : ℝ≥0∞) := Finset.sum_le_sum fun i _ => h i
    _ = δ := by
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [mul_comm]
      exact ENNReal.div_mul_cancel hcard (ENNReal.natCast_ne_top _)

def bernsteinFailure {Ω I : Type*} {n : ℕ}
    (gain : I → ℝ) (observations : I → Ω → Fin n → ℝ) (L : ℝ) (i : I) : Set Ω :=
  {ω | gain i < mean (observations i ω) - bernsteinPenalty n (NCA.sampleVariance (observations i ω)) L}

/-- Conditional transfer theorem. The imported empirical-Bernstein tail is stated
for each fixed candidate after conditioning on the independent construction split. -/
theorem transfer_failure_mass {Ω I : Type*} [MeasurableSpace Ω] [Fintype I] [Nonempty I]
    {n : ℕ} (hn : 1 < n) (μ : Measure Ω) (δ : ℝ≥0∞) (L : ℝ) (hL : 0 ≤ L)
    (gain : I → ℝ) (observations : I → Ω → Fin n → ℝ)
    (disagreementRate : I → Ω → ℝ) (selected : Ω → I)
    (hBernstein : ∀ i, μ (bernsteinFailure gain observations L i) ≤ δ / (Fintype.card I : ℝ≥0∞))
    (hObserved : ∀ ω, 0 ≤ mean (observations (selected ω) ω))
    (hVariance : ∀ ω, NCA.sampleVariance (observations (selected ω) ω) ≤
      ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) * disagreementRate (selected ω) ω) :
    μ {ω | gain (selected ω) < -transferSlack n (disagreementRate (selected ω) ω) L} ≤ δ := by
  refine (measure_mono ?_).trans (finite_failure_mass μ _ δ hBernstein)
  intro ω hω
  refine Set.mem_iUnion.mpr ⟨selected ω, ?_⟩
  change gain (selected ω) < mean (observations (selected ω) ω) -
    bernsteinPenalty n (NCA.sampleVariance (observations (selected ω) ω)) L
  have hp := bernsteinPenalty_le_slack hn hL (hVariance ω)
  have ho := hObserved ω
  change gain (selected ω) < -transferSlack n (disagreementRate (selected ω) ω) L at hω
  linarith

theorem success_mass_at_least {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {bad : Set Ω} (hbad : MeasurableSet bad) {δ : ℝ≥0∞}
    (h : μ bad ≤ δ) : 1 - δ ≤ μ badᶜ := by
  rw [measure_compl hbad (measure_ne_top μ bad), measure_univ]
  exact tsub_le_tsub_left h _

section Rounds

variable {W : Type*} [AddCommGroup W] [Module ℝ W]

def secondResidual (r direction : W) (strength : ℝ) : W := r - strength • direction

theorem secondResidual_eq (delta direction₀ direction₁ : W) (α₀ α₁ : ℝ) :
    secondResidual (residual delta α₀ direction₀) direction₁ α₁ =
      delta - (α₀ • direction₀ + α₁ • direction₁) := by
  simp only [secondResidual, residual]
  abel

def coefficientMass {tasks : ℕ} (coefficients weights : Fin tasks → ℝ) : ℝ :=
  ∑ t, coefficients t * weights t

def roundTwoDirection {tasks : ℕ} (coefficients weights : Fin tasks → ℝ)
    (residuals : Fin tasks → W) (α₁ : ℝ) : W :=
  let first := refinementDirection (fixedMerge coefficients) weights residuals
  refinementDirection (fixedMerge coefficients) weights (fun t => secondResidual (residuals t) first α₁)

theorem roundTwoDirection_eq {tasks : ℕ} (coefficients weights : Fin tasks → ℝ)
    (residuals : Fin tasks → W) (α₁ : ℝ) :
    roundTwoDirection coefficients weights residuals α₁ =
      (1 - α₁ * coefficientMass coefficients weights) •
        refinementDirection (fixedMerge coefficients) weights residuals := by
  let first := refinementDirection (fixedMerge coefficients) weights residuals
  change refinementDirection (fixedMerge coefficients) weights (fun t => secondResidual (residuals t) first α₁) =
    (1 - α₁ * coefficientMass coefficients weights) • first
  calc
    _ = first - ∑ t, coefficients t • (weights t • (α₁ • first)) := by
      simp only [first, refinementDirection, fixedMerge, secondResidual, smul_sub, Finset.sum_sub_distrib]
    _ = first - (α₁ * coefficientMass coefficients weights) • first := by
      rw [coefficientMass, Finset.mul_sum, Finset.sum_smul]
      congr 1
      exact Finset.sum_congr rfl fun t _ => by
        simp only [smul_smul]
        congr 1
        ring
    _ = _ := by rw [sub_smul, one_smul]

def effectiveStrength (α₁ α₂ coefficientSum : ℝ) : ℝ :=
  α₁ + α₂ * (1 - α₁ * coefficientSum)

theorem roundTwoModel_eq {tasks : ℕ} (base : W) (coefficients weights : Fin tasks → ℝ)
    (residuals : Fin tasks → W) (α₁ α₂ : ℝ) :
    candidateModel
        (candidateModel base (refinementDirection (fixedMerge coefficients) weights residuals) α₁)
        (roundTwoDirection coefficients weights residuals α₁) α₂ =
      candidateModel base (refinementDirection (fixedMerge coefficients) weights residuals)
        (effectiveStrength α₁ α₂ (coefficientMass coefficients weights)) := by
  rw [roundTwoDirection_eq]
  simp only [candidateModel, effectiveStrength, add_smul, smul_smul, add_assoc]

/-- Proposition 2. A zero-first argmax returns zero in round two under the reachability hypothesis. -/
theorem oneRound_returns_zero {tasks : ℕ} (base : W) (coefficients weights : Fin tasks → ℝ)
    (residuals : Fin tasks → W) (Φ : W → ℝ) (grid₁ grid₂ : List ℝ)
    (hreach : ∀ α₂ ∈ grid₂,
      effectiveStrength
        (selectStrength (fun a => Φ (candidateModel base
          (refinementDirection (fixedMerge coefficients) weights residuals) a)) grid₁)
        α₂ (coefficientMass coefficients weights) ∈ 0 :: grid₁) :
    let first := refinementDirection (fixedMerge coefficients) weights residuals
    let α₁ := selectStrength (fun a => Φ (candidateModel base first a)) grid₁
    selectStrength (fun a => Φ (candidateModel (candidateModel base first α₁)
      (roundTwoDirection coefficients weights residuals α₁) a)) grid₂ = 0 := by
  dsimp only
  apply selectStrength_zero
  intro a ha
  rcases List.mem_cons.mp ha with h | h
  · subst a
    exact le_rfl
  · rw [candidateModel_zero, roundTwoModel_eq]
    exact (selectStrength_spec (fun u => Φ (candidateModel base
      (refinementDirection (fixedMerge coefficients) weights residuals) u)) grid₁).2 _ (hreach a h)

end Rounds
end
end HRMerge
