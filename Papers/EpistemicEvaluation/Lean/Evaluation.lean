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
def detectionCost (fpr tpr falsePositive falseNegative : ℝ) : ℝ :=
  falsePositive * fpr + falseNegative * (1 - tpr)

def pairwiseAUROC {X : Type*} [Fintype X] (id ood score : X → ℝ) : ℝ :=
  mean id (fun i => mean ood (fun j => if score i < score j then 1 else if score i = score j then 1/2 else 0))

def finalRisk {X : Type*} [Fintype X] (mass risk : X → ℝ) : ℝ := mean mass risk

def batchObjective {Outcome : Type*} [Fintype Outcome] (outcome followupRisk : Outcome → ℝ) : ℝ :=
  mean outcome followupRisk

def errorReduction {X Y : Type*} [Fintype X] [Fintype Y] (deployment : X → ℝ) (label : Y → ℝ)
    (old : X → ℝ) (new : Y → X → ℝ) : ℝ :=
  mean label (fun y => mean deployment (fun x => old x - new y x))

abbrev bald := @Uncertainty.mutualInformation
def learningCurveMean {n : ℕ} (measure : Vec n) : ℝ := mean (uniform n) measure

def widths : List ℝ := [1/100, 1/20, 1/10, 1/5]
def radialFeature (x center width : ℝ) : ℝ := Real.exp (-((x - center) ^ 2) / width ^ 2)

def rossellini (x : ℝ) : ℝ :=
  (1 - 0.8 * Real.exp (-((x - 0.3) / 0.08) ^ 2)) * Real.sin (0.2 / (x + 0.16) ^ 3)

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
