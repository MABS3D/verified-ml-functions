import Papers.HRMerge.Lean.Core

/-! Training budgets, repetition peaks and compute-equivalent quantities. -/

namespace InternalRepetition
noncomputable section

def trainingTokens (parameters overtraining : ℝ) : ℝ := 20 * overtraining * parameters

def denseTrainingCompute (parameters tokens : ℝ) : ℝ := 6 * parameters * tokens

/-- Equation (1). -/
theorem denseTrainingCompute_eq (parameters overtraining : ℝ) :
    denseTrainingCompute parameters (trainingTokens parameters overtraining) =
      120 * overtraining * parameters ^ 2 := by
  simp only [denseTrainingCompute, trainingTokens]
  ring

def targetRepeatedPool (fraction tokens repeats : ℝ) : ℝ := fraction * tokens / repeats

def targetNonRepeatedTokens (fraction tokens : ℝ) : ℝ := (1 - fraction) * tokens

theorem repeatedPool_at_tenth (parameters overtraining repeats : ℝ) :
    targetRepeatedPool (1 / 10) (trainingTokens parameters overtraining) repeats =
      2 * overtraining * parameters / repeats := by
  unfold targetRepeatedPool trainingTokens
  congr 1
  ring

theorem targetRepeatedPool_mul (fraction tokens repeats : ℝ) (hr : repeats ≠ 0) :
    targetRepeatedPool fraction tokens repeats * repeats = fraction * tokens := by
  exact div_mul_cancel₀ _ hr

def actualRepeatedFraction (uniqueRepeated uniqueNonRepeated copies : ℕ) : ℝ :=
  (↑(copies * uniqueRepeated) : ℝ) / ↑(copies * uniqueRepeated + uniqueNonRepeated)

def tokenSum {Document : Type*} (tokens : Document → ℕ) : List Document → ℕ
  | [] => 0
  | d :: ds => tokens d + tokenSum tokens ds

def takeTokenPrefix {Document : Type*} (tokens : Document → ℕ) : List Document → ℕ → List Document
  | [], _ => []
  | d :: ds, budget => if budget = 0 then [] else d :: takeTokenPrefix tokens ds (budget - tokens d)

@[simp] theorem takeTokenPrefix_zero {Document : Type*} (tokens : Document → ℕ)
    (docs : List Document) : takeTokenPrefix tokens docs 0 = [] := by
  cases docs <;> simp [takeTokenPrefix]

/-- Appendix C. The first prefix reaching the budget overshoots by less than one document cap. -/
theorem tokenPrefix_bounds {Document : Type*} (tokens : Document → ℕ) (docs : List Document)
    (budget cap : ℕ) (hcap : 0 < cap)
    (havail : budget ≤ tokenSum tokens docs) (hdoc : ∀ d ∈ docs, tokens d ≤ cap) :
    budget ≤ tokenSum tokens (takeTokenPrefix tokens docs budget) ∧
      tokenSum tokens (takeTokenPrefix tokens docs budget) < budget + cap := by
  induction docs generalizing budget with
  | nil =>
    simp [tokenSum, takeTokenPrefix] at havail ⊢
    exact ⟨havail, by omega⟩
  | cons d ds ih =>
    by_cases hz : budget = 0
    · simp [takeTokenPrefix, tokenSum, hz, hcap]
    have hd := hdoc d (List.mem_cons_self ..)
    by_cases hs : budget ≤ tokens d
    · have hzero : budget - tokens d = 0 := Nat.sub_eq_zero_of_le hs
      simp only [takeTokenPrefix, if_neg hz, hzero, takeTokenPrefix_zero, tokenSum, Nat.add_zero]
      exact ⟨hs, by omega⟩
    · have hremaining : budget - tokens d ≤ tokenSum tokens ds := by
        change budget ≤ tokens d + tokenSum tokens ds at havail
        omega
      obtain ⟨hl, hu⟩ := ih (budget - tokens d) hremaining
        (fun a ha => hdoc a (List.mem_cons_of_mem _ ha))
      simp only [takeTokenPrefix, if_neg hz, tokenSum]
      omega

def selectDocumentPools {Document : Type*} (tokens : Document → ℕ) (shuffled : List Document)
    (repeatBudget nonRepeatBudget : ℕ) : List Document × List Document :=
  let repeated := takeTokenPrefix tokens shuffled repeatBudget
  (repeated, takeTokenPrefix tokens (shuffled.drop repeated.length) nonRepeatBudget)

def withEOSLength (contextLength rawLength eosSize : ℕ) : ℕ :=
  min contextLength rawLength + eosSize

def embeddingParameterBudget (vocab width : ℕ) : ℕ := 2 * vocab * width

def log10 (value : ℝ) : ℝ := Real.log value / Real.log 10

def gaussianLoss (base amplitude center width logRepeats : ℝ) : ℝ :=
  base + amplitude * Real.exp (-((logRepeats - center) ^ 2) / (2 * width ^ 2))

def gaussianPeakRepeats (center : ℝ) : ℝ := (10 : ℝ) ^ center

theorem gaussianLoss_max_at_center (base amplitude center width x : ℝ) (ha : 0 ≤ amplitude) :
    gaussianLoss base amplitude center width x ≤ gaussianLoss base amplitude center width center := by
  have hexp : Real.exp (-((x - center) ^ 2) / (2 * width ^ 2)) ≤ 1 :=
    Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg
      (neg_nonpos.mpr (sq_nonneg _)) (by positivity))
  calc
    _ ≤ base + amplitude * 1 := by
      unfold gaussianLoss
      linarith [mul_le_mul_of_nonneg_left hexp ha]
    _ = _ := by simp [gaussianLoss]

def relativeLossIncrease (baseline measured : ℝ) : ℝ := (measured - baseline) / baseline

def relativePeakProminence (first last peak : ℝ) : ℝ :=
  relativeLossIncrease (max first last) peak

/-- Appendix F parameterizes the relative-loss peak directly in repeat counts. -/
def fractionalGaussian (amplitude peak width repeats : ℝ) : ℝ :=
  gaussianLoss 0 amplitude (log10 peak) width (log10 repeats)

def selectWorstPool (risk : ℕ → ℝ) (pools : List ℕ) : Option ℕ := pools.argmax risk

theorem log10_peak (center : ℝ) : log10 (gaussianPeakRepeats center) = center := by
  unfold log10 gaussianPeakRepeats
  rw [Real.log_rpow (by norm_num : (0 : ℝ) < 10)]
  have hn : Real.log 10 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  exact mul_div_cancel_right₀ _ hn

def fittedRepeatsByParameters (parameters : ℝ) : ℝ := 23100000000 * parameters ^ (-0.96 : ℝ)
def fittedPoolByParameters (parameters : ℝ) : ℝ := (7.58 / 10 ^ 10) * parameters ^ (1.84 : ℝ)
def fittedRepeatsByCompute (compute : ℝ) : ℝ := 14700000 * compute ^ (-0.25 : ℝ)
def fittedPoolByCompute (compute : ℝ) : ℝ := (5.49 / 10 ^ 12) * compute ^ (0.93 : ℝ)

def noRepetitionLoss (floor scale exponent compute : ℝ) : ℝ :=
  floor + scale * compute ^ (-exponent)

def reportedNoRepetitionLoss (compute : ℝ) : ℝ := noRepetitionLoss 2.365 664700 0.317 compute

def equivalentCompute (floor scale exponent loss : ℝ) : ℝ :=
  (scale / (loss - floor)) ^ (1 / exponent)

theorem equivalentCompute_inverse {floor scale exponent compute : ℝ}
    (hk : 0 < scale) (hγ : 0 < exponent) (hC : 0 < compute) :
    equivalentCompute floor scale exponent (noRepetitionLoss floor scale exponent compute) = compute := by
  have hpow : 0 < compute ^ exponent := Real.rpow_pos_of_pos hC _
  rw [equivalentCompute, noRepetitionLoss, add_sub_cancel_left, Real.rpow_neg hC.le]
  have hratio : scale / (scale * (compute ^ exponent)⁻¹) = compute ^ exponent := by
    field_simp [hk.ne', hpow.ne']
  rw [hratio, ← Real.rpow_mul hC.le, one_div, mul_inv_cancel₀ hγ.ne', Real.rpow_one]

theorem equivalentCompute_antitone {floor scale exponent loss higher : ℝ}
    (hs : 0 ≤ scale) (hγ : 0 < exponent) (hfloor : floor < loss) (h : loss ≤ higher) :
    equivalentCompute floor scale exponent higher ≤ equivalentCompute floor scale exponent loss := by
  apply Real.rpow_le_rpow
  · exact div_nonneg hs (by linarith)
  · exact div_le_div_of_nonneg_left hs (by linarith) (by linarith)
  · positivity

theorem equivalentCompute_strict {floor scale exponent loss higher : ℝ}
    (hs : 0 < scale) (hγ : 0 < exponent) (hfloor : floor < loss) (h : loss < higher) :
    equivalentCompute floor scale exponent higher < equivalentCompute floor scale exponent loss := by
  apply Real.rpow_lt_rpow
  · exact div_nonneg hs.le (by linarith)
  · exact div_lt_div_of_pos_left hs (by linarith) (by linarith)
  · positivity

def computeEquivalentGain (floor scale exponent loss actual : ℝ) : ℝ :=
  equivalentCompute floor scale exponent loss / actual

def computeEquivalentLoss (floor scale exponent loss actual : ℝ) : ℝ :=
  1 - computeEquivalentGain floor scale exponent loss actual

theorem reference_gain_one {floor scale exponent compute : ℝ}
    (hk : 0 < scale) (hγ : 0 < exponent) (hC : 0 < compute) :
    computeEquivalentGain floor scale exponent (noRepetitionLoss floor scale exponent compute)
      compute = 1 := by
  rw [computeEquivalentGain, equivalentCompute_inverse hk hγ hC, div_self hC.ne']

theorem gain_gt_one_iff {floor scale exponent compute loss : ℝ}
    (hk : 0 < scale) (hγ : 0 < exponent) (hC : 0 < compute) (hL : floor < loss) :
    1 < computeEquivalentGain floor scale exponent loss compute ↔
      loss < noRepetitionLoss floor scale exponent compute := by
  have hr : floor < noRepetitionLoss floor scale exponent compute := by
    unfold noRepetitionLoss
    exact lt_add_of_pos_right _ (mul_pos hk (Real.rpow_pos_of_pos hC _))
  have hinv := equivalentCompute_inverse (floor := floor) hk hγ hC
  rw [computeEquivalentGain, lt_div_iff₀ hC, one_mul]
  constructor
  · intro hm
    by_contra h
    have hb := equivalentCompute_antitone hk.le hγ hr (le_of_not_gt h)
    exact not_lt_of_ge (hinv ▸ hb) hm
  · intro h
    have hb := equivalentCompute_strict hk hγ hL h
    exact hinv ▸ hb

def logGapElasticity (exponent : ℝ) : ℝ := -(1 / exponent)

def logLossFitObjective {K : ℕ} (floor scale exponent : ℝ) (compute loss : Fin K → ℝ) : ℝ :=
  ∑ i, (Real.log (loss i) - Real.log (noRepetitionLoss floor scale exponent (compute i))) ^ 2

def sampleEfficiency (equivalentClean actual : ℝ) : ℝ := equivalentClean / actual

def excessTestLoss (clean repeated : ℝ) : ℝ := repeated - clean

def reportedOvertraining : List ℝ := [1/4, 1/2, 1, 2, 4]
def completedSweepCount : ℕ := 4 * reportedOvertraining.length + 4 + 1
theorem completedSweepCount_eq : completedSweepCount = 25 := by decide

end
end InternalRepetition
