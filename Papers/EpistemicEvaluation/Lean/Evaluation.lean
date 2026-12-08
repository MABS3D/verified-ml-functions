import Papers.FrequentistEnsembles.Lean.Ensembles
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-! True and realized risk, regret, selective frontiers and acquisition. -/

namespace EpistemicEvaluation
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

def expectedLoss {Y A : Type*} [Fintype Y] (p : Y → ℝ) (loss : A → Y → ℝ) (act : A) : ℝ :=
  mean p (loss act)

def isBayesAct {Y A : Type*} [Fintype Y] (p : Y → ℝ) (loss : A → Y → ℝ) (act : A) : Prop :=
  ∀ a, expectedLoss p loss act ≤ expectedLoss p loss a

structure Components where
  total : ℝ
  aleatoric : ℝ
  regret : ℝ

def realized {Y A : Type*} [Fintype Y] (p : Y → ℝ) (loss : A → Y → ℝ) (model oracle : A) : Components :=
  let t := expectedLoss p loss model
  let a := expectedLoss p loss oracle
  ⟨t, a, t - a⟩

theorem regret_nonneg {Y A : Type*} [Fintype Y] (p : Y → ℝ) (loss : A → Y → ℝ)
    {oracle model : A} (h : isBayesAct p loss oracle) : 0 ≤ (realized p loss model oracle).regret :=
  sub_nonneg.mpr (h model)

def posteriorComponents {M Y A : Type*} [Fintype M] [Fintype Y] (w : M → ℝ)
    (p : M → Y → ℝ) (loss : A → Y → ℝ) (overall : A) (individual : M → A) : Components :=
  let t := mean w (fun m => expectedLoss (p m) loss overall)
  let a := mean w (fun m => expectedLoss (p m) loss (individual m))
  ⟨t, a, t - a⟩

def logComponents {k : ℕ} (p q : Vec k) : Components :=
  ⟨crossEntropy p q, entropy p, kl p q⟩

def extendedLogRegret {k : ℕ} (truth prediction : Vec k) : WithTop ℝ := klExtended truth prediction

theorem log_risk_split {k : ℕ} (p q : Vec k) :
    (logComponents p q).total = (logComponents p q).aleatoric + (logComponents p q).regret :=
  crossEntropy_split p q

def brierLoss {k : ℕ} (q : Vec k) (y : Fin k) : ℝ :=
  ∑ j, (q j - if j = y then 1 else 0) ^ 2

def squaredDifference {k : ℕ} (p q : Vec k) : ℝ := ∑ j, (p j - q j) ^ 2

def brierComponents {k : ℕ} (p q : Vec k) : Components :=
  ⟨mean p (brierLoss q), 1 - dot p p, squaredDifference q p⟩

theorem brier_loss_split {k : ℕ} (p q : Vec k) (hm : ∑ j, p j = 1) :
    (brierComponents p q).total = (brierComponents p q).aleatoric + (brierComponents p q).regret := by
  have hl (y : Fin k) : brierLoss q y = (∑ j, q j ^ 2) + (1 - 2 * q y) := by
    calc
      brierLoss q y = ∑ j, (q j ^ 2 + if j = y then 1 - 2 * q j else 0) := by
        apply Finset.sum_congr rfl
        intro j _
        by_cases h : j = y <;> simp only [h, if_true, if_false] <;> ring
      _ = _ := by simp [Finset.sum_add_distrib]
  change (∑ j, p j * brierLoss q j) = 1 - (∑ j, p j * p j) + ∑ j, (q j - p j) ^ 2
  have sum_const : (∑ j, p j * (∑ i, q i ^ 2)) = ∑ i, q i ^ 2 := by
    rw [← Finset.sum_mul, hm, one_mul]
  have mixed : (∑ j, p j * (2 * q j)) = 2 * ∑ j, p j * q j := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have squares : (∑ j, (q j - p j) ^ 2) =
      ∑ j, (q j ^ 2 + p j * p j - 2 * (p j * q j)) := by
    apply Finset.sum_congr rfl
    intro j _
    ring
  simp only [hl, mul_add, mul_sub, mul_one, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    sum_const, mixed, hm, squares, ← Finset.mul_sum]
  ring

def classificationComponents {Y : Type*} (p : Y → ℝ) (model oracle : Y) : Components :=
  ⟨1 - p model, 1 - p oracle, p oracle - p model⟩

theorem zero_one_split {Y : Type*} (p : Y → ℝ) (model oracle : Y) :
    (classificationComponents p model oracle).total =
      (classificationComponents p model oracle).aleatoric + (classificationComponents p model oracle).regret := by
  simp only [classificationComponents]
  ring

def squaredComponents {Y : Type*} [Fintype Y] (p value : Y → ℝ) (forecast : ℝ) : Components :=
  ⟨mean p (fun y => (forecast - value y) ^ 2), populationVariance p value, (forecast - mean p value) ^ 2⟩

theorem squared_loss_split {Y : Type*} [Fintype Y] (p value : Y → ℝ) (forecast : ℝ)
    (h : ∑ y, p y = 1) :
    (squaredComponents p value forecast).total =
      (squaredComponents p value forecast).aleatoric + (squaredComponents p value forecast).regret := by
  let c := mean p value
  have linear := FrequentistEnsembles.mean_centered_zero p value h
  change (∑ y, p y * (value y - c)) = 0 at linear
  change (∑ y, p y * (forecast - value y) ^ 2) =
    (∑ y, p y * (value y - c) ^ 2) + (forecast - c) ^ 2
  have hexpand :
      (∑ y, p y * (forecast - value y) ^ 2) =
      ∑ y, (p y * (value y - c) ^ 2 + p y * (forecast - c) ^ 2 -
        2 * (forecast - c) * (p y * (value y - c))) := by
    apply Finset.sum_congr rfl
    intro y _
    ring
  rw [hexpand, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, h, one_mul,
    ← Finset.mul_sum, linear, mul_zero, sub_zero]

theorem posterior_squared_regret {M Y : Type*} [Fintype M] [Fintype Y]
    (weight : M → ℝ) (law : M → Y → ℝ) (value : Y → ℝ) (normalized : ∀ m, ∑ y, law m y = 1) :
    (posteriorComponents weight law (fun a y => (a - value y) ^ 2)
        (mean weight (fun m => mean (law m) value)) (fun m => mean (law m) value)).regret =
      populationVariance weight (fun m => mean (law m) value) := by
  let forecast := mean weight (fun m => mean (law m) value)
  have each (m : M) : expectedLoss (law m) (fun a y => (a - value y) ^ 2) forecast =
      expectedLoss (law m) (fun a y => (a - value y) ^ 2) (mean (law m) value) +
        (mean (law m) value - forecast) ^ 2 := by
    have actual := squared_loss_split (law m) value forecast (normalized m)
    have oracle := squared_loss_split (law m) value (mean (law m) value) (normalized m)
    dsimp [squaredComponents] at actual oracle
    simp only [sub_self, zero_pow (by decide : (2 : ℕ) ≠ 0), add_zero] at oracle
    unfold expectedLoss
    rw [actual, oracle, ← neg_sub (mean (law m) value) forecast, neg_sq]
  change mean weight (fun m => expectedLoss (law m) (fun a y => (a - value y) ^ 2) forecast) -
    mean weight (fun m => expectedLoss (law m) (fun a y => (a - value y) ^ 2) (mean (law m) value)) =
    mean weight (fun m => (mean (law m) value - forecast) ^ 2)
  simp only [each, mean, mul_add, Finset.sum_add_distrib]
  ring

def absoluteRisk {Y : Type*} [Fintype Y] (p value : Y → ℝ) (forecast : ℝ) : ℝ :=
  mean p (fun y => |forecast - value y|)

def absoluteRegret (cdf : ℝ → ℝ) (truthMedian modelMedian : ℝ) : ℝ :=
  ∫ t in truthMedian..modelMedian, 2 * cdf t - 1

def betweenMedians {Y : Type*} [Fintype Y] (p value : Y → ℝ) (truthMedian modelMedian : ℝ) : ℝ :=
  2 * mean p (fun y => if min truthMedian modelMedian ≤ value y ∧
      value y ≤ max truthMedian modelMedian then |modelMedian - value y| else 0)

def coverage {X : Type*} [Fintype X] (input accept : X → ℝ) : ℝ := mean input accept

def generalized {X : Type*} [Fintype X] (input accept pointRisk : X → ℝ) : ℝ :=
  mean input (fun x => accept x * pointRisk x)

def selective {X : Type*} [Fintype X] (input accept pointRisk : X → ℝ) : ℝ :=
  generalized input accept pointRisk / coverage input accept

theorem selective_constraint {X : Type*} [Fintype X] (input accept risk : X → ℝ) (target : ℝ)
    (h : 0 < coverage input accept) :
    selective input accept risk ≤ target ↔ generalized input accept risk - target * coverage input accept ≤ 0 := by
  unfold selective
  rw [div_le_iff₀ h, sub_nonpos]

def area (curve : ℝ → ℝ) : ℝ := ∫ t in (0 : ℝ)..1, curve t

def weightedScore (ratio a e : ℝ) : ℝ := (1 - ratio) * a + ratio * e
def threshold (score boundary : ℝ) : ℝ := if score ≤ boundary then 1 else 0

def randomizedThreshold (score boundary tie : ℝ) : ℝ :=
  if score < boundary then 1 else if score = boundary then tie else 0

def tieFraction (target massBelow massAt : ℝ) : ℝ := (target - massBelow) / massAt

theorem randomized_coverage (target below tied : ℝ) (h : tied ≠ 0) :
    below + tieFraction target below tied * tied = target := by
  rw [tieFraction, div_mul_cancel₀ _ h]
  ring

theorem fixed_coverage_minimum {X : Type*} [Fintype X] (input risk alternative : X → ℝ)
    (boundary tie : ℝ) (hp : ∀ x, 0 ≤ input x) (h0 : ∀ x, 0 ≤ alternative x)
    (h1 : ∀ x, alternative x ≤ 1)
    (hc : coverage input (fun x => randomizedThreshold (risk x) boundary tie) = coverage input alternative) :
    generalized input (fun x => randomizedThreshold (risk x) boundary tie) risk ≤
      generalized input alternative risk := by
  let chosen (x : X) := randomizedThreshold (risk x) boundary tie
  have step : generalized input chosen (fun x => risk x - boundary) ≤
      generalized input alternative (fun x => risk x - boundary) := by
    apply Finset.sum_le_sum
    intro x _
    apply mul_le_mul_of_nonneg_left _ (hp x)
    by_cases hlt : risk x < boundary
    · simpa [chosen, randomizedThreshold, hlt] using
        mul_le_mul_of_nonpos_right (h1 x) (sub_nonpos.mpr hlt.le)
    by_cases heq : risk x = boundary
    · simp [heq]
    · simp [chosen, randomizedThreshold, hlt, heq,
        mul_nonneg (h0 x) (sub_nonneg.mpr (le_of_not_gt hlt))]
  have subtract (accept : X → ℝ) : generalized input accept (fun x => risk x - boundary) =
      generalized input accept risk - coverage input accept * boundary := by
    simp only [generalized, coverage, mean, mul_sub, Finset.sum_sub_distrib, ← mul_assoc, ← Finset.sum_mul]
  rw [subtract, subtract, hc] at step
  exact (sub_le_sub_iff_right _).mp step

theorem weighted_score_identity (ratio a e : ℝ) :
    weightedScore ratio a e = (1 - ratio) * (a + e) + (2 * ratio - 1) * e := by
  unfold weightedScore
  ring

def objectiveCoverage (ρ risk regret riskLimit regretLimit : ℝ) : Option ℝ :=
  if risk ≤ riskLimit ∧ regret ≤ regretLimit then some ρ else none

def objectiveRisk (ρ risk regret minimumCoverage regretLimit : ℝ) : Option ℝ :=
  if minimumCoverage ≤ ρ ∧ regret ≤ regretLimit then some risk else none

def objectiveRegret (ρ risk regret minimumCoverage riskLimit : ℝ) : Option ℝ :=
  if minimumCoverage ≤ ρ ∧ risk ≤ riskLimit then some regret else none

def lagrangian (risk regret ρ riskWeight regretWeight coverageWeight constant : ℝ) : ℝ :=
  riskWeight * risk + regretWeight * regret - coverageWeight * ρ + constant

def multiplierScore (riskWeight regretWeight coverageWeight a e : ℝ) : ℝ :=
  riskWeight * a + (riskWeight + regretWeight) * e - coverageWeight

def multiplierParameters (riskWeight regretWeight coverageWeight : ℝ) : ℝ × ℝ :=
  ((riskWeight + regretWeight) / (2 * riskWeight + regretWeight),
   coverageWeight / (2 * riskWeight + regretWeight))

def selectiveCoverageMultiplier (optimal minimumCoverageMultiplier budgetMultiplier budget : ℝ) : ℝ :=
  optimal + minimumCoverageMultiplier + budgetMultiplier * budget

theorem multiplier_range (riskWeight regretWeight coverageWeight : ℝ)
    (r : 0 ≤ riskWeight) (e : 0 ≤ regretWeight) (h : 0 < 2 * riskWeight + regretWeight) :
    (1 / 2 : ℝ) ≤ (multiplierParameters riskWeight regretWeight coverageWeight).1 ∧
      (multiplierParameters riskWeight regretWeight coverageWeight).1 ≤ 1 := by
  unfold multiplierParameters
  exact ⟨(le_div_iff₀ h).2 (by linarith), (div_le_iff₀ h).2 (by linarith)⟩

theorem multiplier_threshold (r e c a v : ℝ) (h : 0 < 2 * r + e) :
    multiplierScore r e c a v ≤ 0 ↔
      weightedScore (multiplierParameters r e c).1 a v ≤ (multiplierParameters r e c).2 := by
  have he : weightedScore (multiplierParameters r e c).1 a v =
      (r * a + (r + e) * v) / (2 * r + e) := by
    have hc : 1 - (r + e) / (2 * r + e) = r / (2 * r + e) := by
      apply (eq_div_iff h.ne').2
      rw [sub_mul, one_mul, div_mul_cancel₀ _ h.ne']
      ring
    change (1 - (r + e) / (2 * r + e)) * a + ((r + e) / (2 * r + e)) * v = _
    rw [hc]
    ring
  rw [he, multiplierParameters]
  change r * a + (r + e) * v - c ≤ 0 ↔
    (r * a + (r + e) * v) / (2 * r + e) ≤ c / (2 * r + e)
  rw [div_le_div_iff_of_pos_right h, sub_nonpos]

theorem pointwise_lagrange_minimum {X : Type*} [Fintype X] (input cost accept : X → ℝ)
    (hp : ∀ i, 0 ≤ input i) (h0 : ∀ i, 0 ≤ accept i) (h1 : ∀ i, accept i ≤ 1) :
    generalized input (fun i => threshold (cost i) 0) cost ≤ generalized input accept cost := by
  apply Finset.sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (hp i)
  by_cases h : cost i ≤ 0
  · simp only [threshold, if_pos h, one_mul]
    simpa using mul_le_mul_of_nonpos_right (h1 i) h
  · simp [threshold, h, mul_nonneg (h0 i) (le_of_lt (lt_of_not_ge h))]

def detectionRates {X : Type*} [Fintype X] (id ood accept : X → ℝ) : ℝ × ℝ :=
  (coverage id accept, coverage ood accept)

def likelihoodRatio (id ood : ℝ) : ℝ := ood / id
def extendedLikelihoodRatio (id ood : ℝ) : WithTop ℝ :=
  if id = 0 ∧ 0 < ood then ⊤ else (ood / id : ℝ)

def detectionThreshold (falsePositive falseNegative : ℝ) : ℝ := falsePositive / falseNegative

def detectionCost (fpr tpr falsePositive falseNegative : ℝ) : ℝ :=
  falsePositive * fpr + falseNegative * (1 - tpr)

def pairwiseAUROC {X : Type*} [Fintype X] (id ood score : X → ℝ) : ℝ :=
  mean id (fun i => mean ood (fun j => if score i < score j then 1 else if score i = score j then 1/2 else 0))

def finalRisk {X : Type*} [Fintype X] (mass risk : X → ℝ) : ℝ := mean mass risk

def batchObjective {Outcome : Type*} [Fintype Outcome] (outcome followupRisk : Outcome → ℝ) : ℝ :=
  mean outcome followupRisk

def independentLabelLaw {Y : Type*} {n : ℕ} (pointLaw : Fin n → Y → ℝ) (labels : Fin n → Y) : ℝ :=
  ∏ i, pointLaw i (labels i)

def batchLearningObjective {Y : Type*} [Fintype Y] {n : ℕ} (pointLaw : Fin n → Y → ℝ)
    (followupRisk : (Fin n → Y) → ℝ) : ℝ :=
  batchObjective (independentLabelLaw pointLaw) followupRisk

def errorReduction {X Y : Type*} [Fintype X] [Fintype Y] (deployment : X → ℝ) (label : Y → ℝ)
    (old : X → ℝ) (new : Y → X → ℝ) : ℝ :=
  mean label (fun y => mean deployment (fun x => old x - new y x))

abbrev bald := @Uncertainty.mutualInformation
def learningCurveMean {n : ℕ} (measure : Vec n) : ℝ := mean (uniform n) measure

def widths : List ℝ := [1/100, 1/20, 1/10, 1/5]
def radialFeature (x center width : ℝ) : ℝ := Real.exp (-((x - center) ^ 2) / width ^ 2)

def rossellini (x : ℝ) : ℝ :=
  (1 - 0.8 * Real.exp (-((x - 0.3) / 0.08) ^ 2)) * Real.sin (0.2 / (x + 0.16) ^ 3)

def originalRossellini (x noise : ℝ) : ℝ := Real.sin (0.2 / (x + 0.16) ^ 3) + noise

def wellNormalization (lower upper wellLower wellUpper attenuation : ℝ) : ℝ :=
  upper ^ 2 - lower ^ 2 - (1 - attenuation) * (wellUpper ^ 2 - wellLower ^ 2)

def rosselliniTrainingDensity (lower upper wellLower wellUpper attenuation x : ℝ) : ℝ :=
  if lower ≤ x ∧ x ≤ upper then
    (2 * x * if wellLower ≤ x ∧ x ≤ wellUpper then attenuation else 1) /
      wellNormalization lower upper wellLower wellUpper attenuation
  else 0

def rosselliniDeploymentDensity (lower upper x : ℝ) : ℝ :=
  if lower ≤ x ∧ x ≤ upper then (upper - lower)⁻¹ else 0

def ridgeTargetLoss {n d : ℕ} (design : Mat n d) (target : Vec n) (penalty : ℝ) (weight : Vec d) : ℝ :=
  (∑ i, (mv design weight i - target i) ^ 2) + penalty * dot weight weight

def jaccard {X : Type*} [DecidableEq X] (p q : Finset X) : ℝ :=
  if p ∪ q = ∅ then 1 else (↑(p ∩ q).card : ℝ) / ↑(p ∪ q).card

def observationVariance (x : ℝ) : ℝ := 4 * x ^ 4 + 0.001

def linearPosteriorPrecision {n d : ℕ} (features : Matrix (Fin n) (Fin d) ℝ) (precision : Vec n) :
    Matrix (Fin d) (Fin d) ℝ :=
  features.transpose * Matrix.diagonal precision * features + FLARE.identityCov 30

def posteriorPrediction {d : ℕ} (features coefficients : Vec d) : ℝ := dot features coefficients

def gaussianBald (noise variance : ℝ) : ℝ := Real.log (1 + variance / noise) / 2
def retrainedExpectedRegret (error queryError gain noise : ℝ) : ℝ :=
  (error - gain * queryError) ^ 2 + gain ^ 2 * noise

def surfaceScore (w₁ w₂ a e : ℝ) : ℝ := w₁ * a + w₂ * e
def oneSidedDistance (ideal achieved : Vec 3) : ℝ :=
  Real.sqrt (∑ j, (max (achieved j - ideal j) 0) ^ 2)

def invertedGenerationalDistance {m n : ℕ} (oracle : Fin m → Vec 3) (estimated : Fin n → Vec 3) : ℝ :=
  mean (uniform m) (fun i => sInf (Set.range fun j => oneSidedDistance (oracle i) (estimated j)))

def normalizePoint (ρ risk regret meanRisk meanRegret : ℝ) : Vec 3 :=
  ![1 - ρ, risk / meanRisk, regret / meanRegret]

def normalizedMetric (score oracle random : ℝ) : ℝ := (score - oracle) / (random - oracle)

end
end EpistemicEvaluation
