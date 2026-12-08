import Papers.HRMerge.Lean.Core

/-! Probability gain, power laws, and loss-based membership diagnostics. -/

namespace ScalingPastMemorization
open scoped BigOperators
noncomputable section

def meanOn {I : Type*} (selected : Finset I) (values : I → ℝ) : ℝ :=
  (∑ i ∈ selected, values i) / selected.card

/-- Equation (1). Given token probabilities including position zero, score positions 1 through n. -/
def expectedNextTokenAccuracy {n : ℕ} (probability : Fin (n + 1) → ℝ) : ℝ :=
  100 * HRMerge.mean (fun j => probability j.succ)

def maskedExpectedAccuracy {I : Type*} (selected : Finset I) (probability : I → ℝ) : ℝ :=
  100 * meanOn selected probability

def lastEligibleTokens {I : Type*} [DecidableEq I] (eligibleByNumeral : List (List I)) : Finset I :=
  (eligibleByNumeral.filterMap List.getLast?).toFinset

/-- Equation (2). The correction uses the same paired checkpoints and zero-exposure set. -/
def probabilityGain {I : Type*} (zeroExposure : Finset I) (treatment control : I → ℝ) (i : I) : ℝ :=
  treatment i - control i - meanOn zeroExposure (fun j => treatment j - control j)

theorem probabilityGain_zeroExposure_sum {I : Type*} (zeroExposure : Finset I)
    (h : zeroExposure.Nonempty) (treatment control : I → ℝ) :
    ∑ i ∈ zeroExposure, probabilityGain zeroExposure treatment control i = 0 := by
  have hn : (zeroExposure.card : ℝ) ≠ 0 := by exact_mod_cast h.card_pos.ne'
  simp only [probabilityGain, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, meanOn]
  simp only [mul_div_cancel₀ _ hn, sub_self]

def completedExposures (scheduled : List ℕ) (checkpoint : ℕ) : List ℕ :=
  scheduled.filter (fun t => t ≤ checkpoint)

def exposureLag (scheduled : List ℕ) (checkpoint : ℕ) : Option ℕ :=
  ((completedExposures scheduled checkpoint).argmax id).map (fun last => checkpoint - last)

def trainingProgress (elapsed budget : ℕ) : ℝ := (elapsed : ℝ) / budget

def referenceAdjustedPercent (reference difference : ℝ) : ℝ := 100 * difference / reference

def minKScore {n : ℕ} (probability : Fin n → ℝ) (k : ℕ) : ℝ :=
  let smallest := ((List.ofFn probability).mergeSort (fun a b => decide (a ≤ b))).take k
  (smallest.map Real.log).sum / smallest.length

def aucPair (positive negative : ℝ) : ℝ :=
  if negative < positive then 1 else if positive = negative then 1/2 else 0

def auroc {p n : ℕ} (positive : Fin p → ℝ) (negative : Fin n → ℝ) : ℝ :=
  HRMerge.mean (fun i => HRMerge.mean (fun j => aucPair (positive i) (negative j)))

def aucLift (auc : ℝ) : ℝ := auc - 1/2

def membershipDetected (threshold loss : ℝ) : Prop := loss ≤ threshold

/-- Equation (3), using N, D and L in billions and the completed exposure count. -/
def fullPowerLaw (amplitude α δ β γ size volume exposures lag : ℝ) : ℝ :=
  amplitude * size ^ α * volume ^ δ * exposures ^ β * (1 + lag) ^ γ

def sizeVolumeLaw (logAmplitude α δ size volume : ℝ) : ℝ :=
  Real.exp logAmplitude * size ^ α * volume ^ δ

def exposureFixedLaw (logAmplitude effect α δ size volume : ℝ) : ℝ :=
  sizeVolumeLaw (logAmplitude + effect) α δ size volume

def exposureLagLaw (logAmplitude effect α δ γ size volume lag : ℝ) : ℝ :=
  exposureFixedLaw logAmplitude effect α δ size volume * (1 + lag) ^ γ

theorem fullPowerLaw_doubling_size (amplitude α δ β γ size volume exposures lag : ℝ)
    (h : 0 ≤ size) :
    fullPowerLaw amplitude α δ β γ (2 * size) volume exposures lag =
      (2 : ℝ) ^ α * fullPowerLaw amplitude α δ β γ size volume exposures lag := by
  rw [fullPowerLaw, Real.mul_rpow (by norm_num : (0 : ℝ) ≤ 2) h, fullPowerLaw]
  ring

def elasticityDoublingPercent (exponent : ℝ) : ℝ := 100 * ((2 : ℝ) ^ exponent - 1)

def lagChangePercent (before after exponent : ℝ) : ℝ :=
  100 * (((1 + after) / (1 + before)) ^ exponent - 1)

def equivalentLagMultiplier (dataFactor δ γ : ℝ) : ℝ := dataFactor ^ (δ / γ)

theorem equivalentLagMultiplier_pow (dataFactor δ γ : ℝ) (hd : 0 ≤ dataFactor) (hg : γ ≠ 0) :
    (equivalentLagMultiplier dataFactor δ γ) ^ γ = dataFactor ^ δ := by
  rw [equivalentLagMultiplier, ← Real.rpow_mul hd, div_mul_cancel₀ _ hg]

def exposureOffset (β δ : ℝ) : ℝ := (2 : ℝ) ^ (-β / δ)

theorem exposureOffset_cancels (β δ : ℝ) (hδ : δ ≠ 0) :
    (2 : ℝ) ^ β * (exposureOffset β δ) ^ δ = 1 := by
  rw [exposureOffset, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2),
    div_mul_cancel₀ _ hδ, ← Real.rpow_add (by norm_num : (0 : ℝ) < 2), add_neg_cancel,
    Real.rpow_zero]

def residualSquares {n : ℕ} (observed predicted : Fin n → ℝ) : ℝ :=
  ∑ i, (observed i - predicted i) ^ 2

def fitR2 {n : ℕ} (observed predicted : Fin n → ℝ) : ℝ :=
  1 - residualSquares observed predicted / residualSquares observed (fun _ => HRMerge.mean observed)

def controlledEndpointCount : ℕ := 3823 * 2 * 2
theorem controlledEndpointCount_eq : controlledEndpointCount = 15292 := by decide

/-- Appendix A.1 parameterizes the odds by the same multiplicative law. -/
def membershipOdds (logAmplitude α δ β γ size volume exposures lag : ℝ) : ℝ :=
  fullPowerLaw (Real.exp logAmplitude) α δ β γ size volume exposures lag

def probabilityFromOdds (odds : ℝ) : ℝ := odds / (1 + odds)
def oddsFromProbability (q : ℝ) : ℝ := q / (1 - q)

theorem odds_round_trip {odds : ℝ} (h : 0 ≤ odds) :
    oddsFromProbability (probabilityFromOdds odds) = odds := by
  have hn : 1 + odds ≠ 0 := by linarith
  have hcomp : 1 - probabilityFromOdds odds = 1 / (1 + odds) := by
    unfold probabilityFromOdds
    field_simp
    ring
  rw [oddsFromProbability, hcomp, probabilityFromOdds]
  field_simp [hn]

end
end ScalingPastMemorization
