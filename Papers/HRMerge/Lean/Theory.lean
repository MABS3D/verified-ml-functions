import Papers.HRMerge.Lean.Core
import Papers.NCA.Lean.Metrics
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Data.ENNReal.Inv

/-! Equations (20)–(29), the transfer bound, and the fixed-coefficient second round. -/

open scoped BigOperators ENNReal NNReal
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

def empiricalAccuracy {n : ℕ} {Y : Type*} [DecidableEq Y] (prediction truth : Fin n → Y) : ℝ :=
  mean (fun i => correct (prediction i) (truth i))

def pairedSample {n : ℕ} {Y : Type*} [DecidableEq Y] (base candidate truth : Fin n → Y) :
    Fin n → ℝ :=
  fun i => pairedDifference (base i) (candidate i) (truth i)

theorem empiricalAccuracy_sub {n : ℕ} {Y : Type*} [DecidableEq Y]
    (base candidate truth : Fin n → Y) :
    empiricalAccuracy candidate truth - empiricalAccuracy base truth =
      mean (pairedSample base candidate truth) := by
  simp [empiricalAccuracy, pairedSample, pairedDifference, ArithmeticResidualBlocks.sampleMean,
    Finset.sum_sub_distrib, sub_div]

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

private theorem affine_mean {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (scale shift : ℝ) :
    mean (fun i => scale * x i + shift) = scale * mean x + shift := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  change (∑ i, (scale * x i + shift)) / (n : ℝ) = scale * ((∑ i, x i) / n) + shift
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul,
    Finset.card_univ, Fintype.card_fin]
  field_simp

theorem sampleVariance_affine {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (scale shift : ℝ) :
    NCA.sampleVariance (fun i => scale * x i + shift) = scale ^ 2 * NCA.sampleVariance x := by
  change (∑ i, (scale * x i + shift - mean (fun j => scale * x j + shift)) ^ 2) /
      ((n - 1 : ℕ) : ℝ) = scale ^ 2 * ((∑ i, (x i - mean x) ^ 2) / ((n - 1 : ℕ) : ℝ))
  rw [affine_mean hn x scale shift, ← mul_div_assoc, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem complementVariance {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) :
    NCA.sampleVariance (fun i => (1 - x i) / 2) = NCA.sampleVariance x / 4 := by
  have he : (fun i => (1 - x i) / 2) = fun i => (-1 / 2 : ℝ) * x i + 1 / 2 := by
    funext i
    ring
  rw [he, sampleVariance_affine hn]
  ring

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

def publishedCandidateGrid (arithmetic : Bool) : Finset (ℝ × ℝ × ℝ) :=
  candidateSet (if arithmetic then arithmeticScaleGrid.toFinset else temperatureGrid.toFinset)
    temperatureGrid.toFinset fineStrengthGrid.toFinset

private theorem mappedRange_card (n : ℕ) (f : ℕ → ℝ) (hf : Function.Injective f) :
    ((List.range n).map f).toFinset.card = n := by
  rw [List.toFinset_card_of_nodup (List.Nodup.map hf List.nodup_range), List.length_map,
    List.length_range]

theorem publishedCandidateGrid_card (arithmetic : Bool) :
    (publishedCandidateGrid arithmetic).card = reportedCandidateCount := by
  have ha : arithmeticScaleGrid.toFinset.card = 30 :=
    mappedRange_card 30 (fun i => ((i : ℝ) + 1) / 30) (by
      intro a b h
      exact_mod_cast (show (a : ℝ) = b by
        change ((a : ℝ) + 1) / 30 = ((b : ℝ) + 1) / 30 at h
        linarith))
  have ht : temperatureGrid.toFinset.card = 30 :=
    mappedRange_card 30 (fun i => ((i : ℝ) + 1) / 10) (by
      intro a b h
      exact_mod_cast (show (a : ℝ) = b by
        change ((a : ℝ) + 1) / 10 = ((b : ℝ) + 1) / 10 at h
        linarith))
  have hg : fineStrengthGrid.toFinset.card = 21 :=
    mappedRange_card 21 (fun i => (i : ℝ) / 20) (by
      intro a b h
      exact_mod_cast (show (a : ℝ) = b by
        change (a : ℝ) / 20 = (b : ℝ) / 20 at h
        linarith))
  have hz : (0 : ℝ) ∈ fineStrengthGrid.toFinset := by
    apply List.mem_toFinset.mpr
    let scale : ℕ → ℝ := fun i => (i : ℝ) / 20
    have hzero : (0 : ℕ) ∈ List.range 21 := by simp
    have hmap : scale 0 ∈ (List.range 21).map scale :=
      List.mem_map.mpr ⟨0, hzero, rfl⟩
    change (0 : ℝ) ∈ (List.range 21).map scale
    simpa only [scale, Nat.cast_zero, zero_div] using hmap
  cases arithmetic <;>
    simp [publishedCandidateGrid, candidateSet_card, ha, ht, hg, hz, reportedCandidateCount]

def confidenceLog (candidates : ℕ) (δ : ℝ) : ℝ := Real.log (2 * candidates / δ)

theorem confidenceLog_nonneg {candidates : ℕ} (hc : 0 < candidates)
    {δ : ℝ} (hδ : 0 < δ) (hδ₁ : δ ≤ 1) : 0 ≤ confidenceLog candidates δ := by
  unfold confidenceLog
  apply Real.log_nonneg
  apply (le_div_iff₀ hδ).2
  have hc' : (1 : ℝ) ≤ candidates := by exact_mod_cast (show 1 ≤ candidates by omega)
  linarith

def taskConfidenceLog (tasks candidates : ℕ) (δ : ℝ) : ℝ :=
  confidenceLog (tasks * candidates) δ

theorem taskConfidenceLog_eq {tasks : ℕ} (h : 0 < tasks) (candidates : ℕ)
    {δ : ℝ} (hδ : 0 < δ) :
    taskConfidenceLog tasks candidates δ = confidenceLog candidates (δ / tasks) := by
  have h' : (tasks : ℝ) ≠ 0 := by exact_mod_cast h.ne'
  simp only [taskConfidenceLog, confidenceLog, Nat.cast_mul]
  congr 1
  field_simp

def reportedFailureProbability : ℝ := 1 / 20

theorem confidenceLog_tenfold_lt :
    confidenceLog (10 * reportedCandidateCount) reportedFailureProbability <
      (6 / 5) * confidenceLog reportedCandidateCount reportedFailureProbability := by
  have hl : confidenceLog reportedCandidateCount reportedFailureProbability = Real.log 756000 := by
    norm_num [confidenceLog, reportedCandidateCount, reportedFailureProbability]
  have hu : confidenceLog (10 * reportedCandidateCount) reportedFailureProbability =
      Real.log (10 * 756000) := by norm_num [confidenceLog, reportedCandidateCount, reportedFailureProbability]
  rw [hl, hu, Real.log_mul (by norm_num) (by norm_num)]
  have h : Real.log ((10 : ℝ) ^ 5) < Real.log 756000 :=
    Real.log_lt_log (by norm_num) (by norm_num)
  rw [Real.log_pow] at h
  norm_num at h
  linarith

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

theorem reportedSlack_tenfold_lt {n : ℕ} (hn : 1 < n) {rate : ℝ} (hρ : 0 ≤ rate) :
    transferSlack n rate (confidenceLog (10 * reportedCandidateCount) reportedFailureProbability) <
      (6 / 5) * transferSlack n rate (confidenceLog reportedCandidateCount reportedFailureProbability) := by
  let L := confidenceLog reportedCandidateCount reportedFailureProbability
  let larger := confidenceLog (10 * reportedCandidateCount) reportedFailureProbability
  let d : ℝ := (n - 1 : ℕ)
  have hd : 0 < d := by
    change (0 : ℝ) < (n - 1 : ℕ)
    exact_mod_cast (show 0 < n - 1 by omega)
  have hL : 0 ≤ L := confidenceLog_nonneg (by decide) (by norm_num [reportedFailureProbability])
    (by norm_num [reportedFailureProbability])
  have hlarge : larger < (6 / 5) * L := confidenceLog_tenfold_lt
  have hrad : 2 * rate * larger / d ≤ (6 / 5) ^ 2 * (2 * rate * L / d) := by
    calc
      _ ≤ 2 * rate * ((6 / 5) * L) / d := div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left hlarge.le (by positivity)) hd.le
      _ = (6 / 5) * (2 * rate * L / d) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
  have hroot := Real.sqrt_le_sqrt hrad
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (show (0 : ℝ) ≤ 6 / 5 by norm_num)] at hroot
  have hlinear : 14 * larger / (3 * d) < (6 / 5) * (14 * L / (3 * d)) := by
    calc
      _ < 14 * ((6 / 5) * L) / (3 * d) :=
        div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hlarge (by norm_num)) (by positivity)
      _ = _ := by ring
  change Real.sqrt (2 * rate * larger / d) + 14 * larger / (3 * d) <
    (6 / 5) * (Real.sqrt (2 * rate * L / d) + 14 * L / (3 * d))
  linarith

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

/-- Equations (20)–(22) on the same paired predictions used by the selector.
The empirical Bernstein tail is assumed for each fixed candidate on the independent selection split. -/
theorem transfer_from_predictions {Ω I Y : Type*} [MeasurableSpace Ω] [Fintype I] [Nonempty I]
    [DecidableEq Y] {n : ℕ} (hn : 1 < n) (μ : Measure Ω) (δ : ℝ≥0)
    (hδ : (0 : ℝ) < δ) (hδ₁ : (δ : ℝ) < 1)
    (candidateAccuracy baseAccuracy : I → ℝ)
    (candidate base : I → Ω → Fin n → Y) (truth : Ω → Fin n → Y) (selected : Ω → I)
    (hBernstein : ∀ i, μ (bernsteinFailure (fun j => candidateAccuracy j - baseAccuracy j)
      (fun j ω => pairedSample (base j ω) (candidate j ω) (truth ω))
      (confidenceLog (Fintype.card I) δ) i) ≤ (δ : ℝ≥0∞) / Fintype.card I)
    (hSelection : ∀ ω, empiricalAccuracy (base (selected ω) ω) (truth ω) ≤
      empiricalAccuracy (candidate (selected ω) ω) (truth ω)) :
    μ {ω | candidateAccuracy (selected ω) < baseAccuracy (selected ω) -
        transferSlack n (empiricalDisagreement (base (selected ω) ω) (candidate (selected ω) ω))
          (confidenceLog (Fintype.card I) δ)} ≤ δ := by
  let L := confidenceLog (Fintype.card I) δ
  have hL : 0 ≤ L := confidenceLog_nonneg Fintype.card_pos hδ hδ₁.le
  have bound := transfer_failure_mass hn μ (δ : ℝ≥0∞) L hL
    (fun j => candidateAccuracy j - baseAccuracy j)
    (fun j ω => pairedSample (base j ω) (candidate j ω) (truth ω))
    (fun j ω => empiricalDisagreement (base j ω) (candidate j ω)) selected hBernstein
    (fun ω => by
      rw [← empiricalAccuracy_sub]
      exact sub_nonneg.mpr (hSelection ω))
    (fun ω => empiricalVariance_le_disagreement hn _ _ _)
  refine (measure_mono ?_).trans bound
  intro ω hω
  change candidateAccuracy (selected ω) - baseAccuracy (selected ω) <
    -transferSlack n (empiricalDisagreement (base (selected ω) ω) (candidate (selected ω) ω)) L
  change candidateAccuracy (selected ω) < baseAccuracy (selected ω) -
    transferSlack n (empiricalDisagreement (base (selected ω) ω) (candidate (selected ω) ω)) L at hω
  linarith

/-- Appendix M.3 with a union bound over candidate–task pairs. The nonnegative
observed gain is the normalized aggregate optimized by (17). -/
theorem multiTask_transfer_failure_mass {Ω I : Type*} [MeasurableSpace Ω] [Fintype I] [Nonempty I]
    {tasks : ℕ} [Nonempty (Fin tasks)] (n : Fin tasks → ℕ) (hn : ∀ t, 1 < n t)
    (μ : Measure Ω) (δ : ℝ≥0) (hδ : (0 : ℝ) < δ) (hδ₁ : (δ : ℝ) < 1)
    (expert : Fin tasks → ℝ) (hexpert : ∀ t, 0 < expert t)
    (candidate base : I → Fin tasks → ℝ)
    (observations : I → (t : Fin tasks) → Ω → Fin (n t) → ℝ)
    (rate : I → Ω → Fin tasks → ℝ) (selected : Ω → I)
    (hBernstein : ∀ i t, μ (bernsteinFailure (fun j => candidate j t - base j t)
      (fun j ω => observations j t ω) (taskConfidenceLog tasks (Fintype.card I) δ) i) ≤
        (δ : ℝ≥0∞) / ((Fintype.card I * tasks : ℕ) : ℝ≥0∞))
    (hObserved : ∀ ω, 0 ≤ normalizedAccuracy expert (fun t => mean (observations (selected ω) t ω)))
    (hVariance : ∀ ω t, NCA.sampleVariance (observations (selected ω) t ω) ≤
      ((n t : ℝ) / ((n t - 1 : ℕ) : ℝ)) * rate (selected ω) ω t) :
    μ {ω | normalizedAccuracy expert (candidate (selected ω)) <
      normalizedAccuracy expert (base (selected ω)) -
        normalizedAccuracy expert (fun t => transferSlack (n t) (rate (selected ω) ω t)
          (taskConfidenceLog tasks (Fintype.card I) δ))} ≤ δ := by
  let L := taskConfidenceLog tasks (Fintype.card I) δ
  have htasks : 0 < tasks := by
    obtain ⟨i⟩ := ‹Nonempty (Fin tasks)›
    exact Nat.zero_lt_of_lt i.isLt
  have hL : 0 ≤ L := confidenceLog_nonneg (Nat.mul_pos htasks Fintype.card_pos) hδ hδ₁.le
  let bad : I × Fin tasks → Set Ω := fun p =>
    bernsteinFailure (fun j => candidate j p.2 - base j p.2) (fun j ω => observations j p.2 ω) L p.1
  have hmass := finite_failure_mass μ bad (δ : ℝ≥0∞) (fun p => by
    simpa only [Fintype.card_prod, Fintype.card_fin] using hBernstein p.1 p.2)
  refine (measure_mono ?_).trans hmass
  intro ω hω
  by_contra hNoFailure
  have hstep (t : Fin tasks) : base (selected ω) t + mean (observations (selected ω) t ω) -
    transferSlack (n t) (rate (selected ω) ω t) L ≤ candidate (selected ω) t := by
    have hgood : ω ∉ bad (selected ω, t) := fun hmem =>
      hNoFailure (Set.mem_iUnion.mpr ⟨(selected ω, t), hmem⟩)
    change ¬candidate (selected ω) t - base (selected ω) t <
      mean (observations (selected ω) t ω) -
        bernsteinPenalty (n t) (NCA.sampleVariance (observations (selected ω) t ω)) L at hgood
    have hb := le_of_not_gt hgood
    have hp := bernsteinPenalty_le_slack (hn t) hL (hVariance ω t)
    linarith
  exact (not_lt_of_ge (normalizedTransfer_from_task_bounds expert _ _ _ _ hexpert (hObserved ω) hstep)) hω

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

theorem fixedMerge_residual_direction {tasks : ℕ} (coefficients weights : Fin tasks → ℝ)
    (deltas : Fin tasks → W) (direction : W) (α : ℝ) :
    refinementDirection (fixedMerge coefficients) weights (fun t => residual (deltas t) α direction) =
      refinementDirection (fixedMerge coefficients) weights deltas -
        (α * coefficientMass coefficients weights) • direction := by
  calc
    _ = refinementDirection (fixedMerge coefficients) weights deltas -
        ∑ t, coefficients t • (weights t • (α • direction)) := by
      simp only [refinementDirection, fixedMerge, residual, smul_sub, Finset.sum_sub_distrib]
    _ = _ := by
      rw [coefficientMass, Finset.mul_sum, Finset.sum_smul]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => by
        simp only [smul_smul]
        congr 1
        ring

def effectiveTaskCoefficient {tasks : ℕ} (coefficients weights : Fin tasks → ℝ)
    (α₀ α₁ : ℝ) (t : Fin tasks) : ℝ :=
  coefficients t * (α₀ * (1 - α₁ * coefficientMass coefficients weights) + α₁ * weights t)

/-- Appendix F. Fixed-coefficient refinement rescales the task vectors inside the merge. -/
theorem fixedMerge_reweighted {tasks : ℕ} (backbone : W) (coefficients weights : Fin tasks → ℝ)
    (deltas : Fin tasks → W) (α₀ α₁ : ℝ) :
    candidateModel (stageZero backbone α₀ (fixedMerge coefficients deltas))
      (refinementDirection (fixedMerge coefficients) weights
        (fun t => residual (deltas t) α₀ (fixedMerge coefficients deltas))) α₁ =
    backbone + fixedMerge (effectiveTaskCoefficient coefficients weights α₀ α₁) deltas := by
  rw [fixedMerge_residual_direction]
  let d₀ := fixedMerge coefficients deltas
  let w := refinementDirection (fixedMerge coefficients) weights deltas
  let m := coefficientMass coefficients weights
  change backbone + α₀ • d₀ + α₁ • (w - (α₀ * m) • d₀) = _
  calc
    _ = backbone + ((α₀ - α₁ * (α₀ * m)) • d₀ + α₁ • w) := by
      simp only [smul_sub, sub_smul, smul_smul]
      abel
    _ = _ := by
      simp only [d₀, w, fixedMerge, refinementDirection, Finset.smul_sum, smul_smul,
        ← Finset.sum_add_distrib, effectiveTaskCoefficient, ← add_smul]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => by
        congr 1
        unfold m
        ring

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
  change refinementDirection (fixedMerge coefficients) weights (fun t => residual (residuals t) α₁ first) =
    (1 - α₁ * coefficientMass coefficients weights) • first
  rw [fixedMerge_residual_direction, sub_smul, one_smul]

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
