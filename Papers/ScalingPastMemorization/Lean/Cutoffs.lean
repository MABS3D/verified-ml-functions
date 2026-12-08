import Papers.ScalingPastMemorization.Lean.Scores
import Papers.Shared.Lean.Basic
import Mathlib.Data.Matrix.Mul

/-! Before–after and stacked cutoff designs, centered scale and clustered score algebra. -/

namespace ScalingPastMemorization
open scoped Matrix BigOperators
noncomputable section

def monthIndex (year month : ℤ) : ℤ := 12 * year + month - 1

def prePeriod (month : ℤ) : Prop :=
  monthIndex 2020 1 ≤ month ∧ month ≤ monthIndex 2022 12

def postPeriod (cutoff month : ℤ) : Prop := cutoff < month ∧ month ≤ cutoff + 24

def qualifiesAsControl (switchCutoff comparisonCutoff : ℤ) : Prop :=
  switchCutoff + 24 + 6 ≤ comparisonCutoff

theorem post_finishes_before_control {cutoff comparison month : ℤ}
    (hpost : postPeriod cutoff month) (hc : qualifiesAsControl cutoff comparison) :
    month < comparison := by
  obtain ⟨_, hm⟩ := hpost
  change cutoff + 24 + 6 ≤ comparison at hc
  omega

def eventMonth (cutoff month : ℤ) : ℤ := month - cutoff
def coverageDecile (zeroBased : Fin 10) : ℝ := ((zeroBased : ℕ) : ℝ) / 9

def cosineSimilarity {d : ℕ} (a b : Recurrent.Vec d) : ℝ :=
  Recurrent.dot a b / Real.sqrt (Recurrent.dot a a * Recurrent.dot b b)

def highSimilarity (pairScores : List ℝ) : Prop := ∃ score ∈ pairScores, (99 : ℝ) / 100 ≤ score

def indicator (on : Bool) : ℝ := if on then 1 else 0

def postByCohort (cutoff month : ℤ) : Bool := by
  classical
  exact decide (postPeriod cutoff month)

/-- In the article sample, out-of-window observations have no regression period. -/
def articlePeriod (cutoff month : ℤ) : Option Bool := by
  classical
  exact if postPeriod cutoff month then some true
    else if month < cutoff ∧ prePeriod month then some false else none

def beforeAfterFromMeans (before after : ℝ) : ℝ := after - before

/-- Equation (4), with the residual explicitly supplied. -/
def beforeAfterModel (intercept β : ℝ) (post : Bool) (residual : ℝ) : ℝ :=
  intercept + β * indicator post + residual

theorem beforeAfter_model_change (intercept β : ℝ) :
    beforeAfterFromMeans (beforeAfterModel intercept β false 0)
      (beforeAfterModel intercept β true 0) = β := by simp [beforeAfterFromMeans, beforeAfterModel, indicator]

/-- Equation (5). The two fixed effects are taken at this row's cohort and firm indices. -/
def staggeredModel (cohortFirmMonth cohortFirmCheckpoint β : ℝ)
    (switching post : Bool) (residual : ℝ) : ℝ :=
  cohortFirmMonth + cohortFirmCheckpoint + β * (indicator switching * indicator post) + residual

def contrastDiD (switchBefore switchAfter comparisonBefore comparisonAfter : ℝ) : ℝ :=
  (switchAfter - switchBefore) - (comparisonAfter - comparisonBefore)

theorem staggeredModel_twoByTwo (before after switchEffect comparisonEffect β : ℝ) :
    contrastDiD (staggeredModel before switchEffect β true false 0)
      (staggeredModel after switchEffect β true true 0)
      (staggeredModel before comparisonEffect β false false 0)
      (staggeredModel after comparisonEffect β false true 0) = β := by
  simp only [contrastDiD, staggeredModel, indicator, if_true, Bool.false_eq_true, if_false]
  ring

def coverageEffect (main slope : ℝ) (decile : Fin 10) : ℝ :=
  main + slope * coverageDecile decile

def coverageModel (cohortFirmMonth cohortFirmCheckpoint β slope : ℝ)
    (switching post : Bool) (decile : Fin 10) (residual : ℝ) : ℝ :=
  staggeredModel cohortFirmMonth cohortFirmCheckpoint (coverageEffect β slope decile)
    switching post residual

def eventStudyModel (cohortFirmMonth cohortFirmCheckpoint : ℝ) (byMonth : ℤ → ℝ)
    (event : ℤ) (switching : Bool) : ℝ :=
  cohortFirmMonth + cohortFirmCheckpoint + indicator switching * byMonth event

def trainingRatio (tokens activeParameters : ℝ) : ℝ := tokens / activeParameters

def log2 (value : ℝ) : ℝ := Real.log value / Real.log 2

def weightedGeometricMean {I : Type*} (selected : Finset I) (weights values : I → ℝ) : ℝ :=
  Real.exp ((∑ i ∈ selected, weights i * Real.log (values i)) / ∑ i ∈ selected, weights i)

def centeredLogRatio (tokens activeParameters tokenGeomean parameterGeomean : ℝ) : ℝ :=
  log2 (trainingRatio (tokens / tokenGeomean) (activeParameters / parameterGeomean))

theorem centeredLogRatio_eq {tokens activeParameters tokenGeomean parameterGeomean : ℝ}
    (ht : tokens ≠ 0) (ha : activeParameters ≠ 0) (hgt : tokenGeomean ≠ 0) (hga : parameterGeomean ≠ 0) :
    centeredLogRatio tokens activeParameters tokenGeomean parameterGeomean =
      log2 (trainingRatio tokens activeParameters) - log2 (trainingRatio tokenGeomean parameterGeomean) := by
  simp only [centeredLogRatio, log2, trainingRatio, Real.log_div (div_ne_zero ht hgt) (div_ne_zero ha hga),
    Real.log_div ht hgt, Real.log_div ha hga, Real.log_div ht ha, Real.log_div hgt hga, sub_div]
  ring

/-- Equation (6), and its staggered counterpart using the same centered interaction. -/
def scaledBeforeAfter (cohortCheckpoint β θ centeredRatio : ℝ) (post : Bool) (residual : ℝ) : ℝ :=
  beforeAfterModel cohortCheckpoint β post residual + θ * (indicator post * centeredRatio)

def scaledStaggered (cohortFirmMonth cohortFirmCheckpoint β θ centeredRatio : ℝ)
    (switching post : Bool) (residual : ℝ) : ℝ :=
  staggeredModel cohortFirmMonth cohortFirmCheckpoint (β + θ * centeredRatio) switching post residual

def offsetDoublings (β θ : ℝ) : ℝ := -β / θ
def offsetDataMultiplier (β θ : ℝ) : ℝ := (2 : ℝ) ^ offsetDoublings β θ

theorem offset_cancels_linear_gap (β θ : ℝ) (hθ : θ ≠ 0) :
    β + θ * offsetDoublings β θ = 0 := by
  unfold offsetDoublings
  field_simp [hθ]
  ring

def symmetricInterval (estimate standardError criticalValue : ℝ) : ℝ × ℝ :=
  (estimate - criticalValue * standardError, estimate + criticalValue * standardError)

def clusterScore {n p : ℕ} {Cluster : Type*} [DecidableEq Cluster]
    (design : Matrix (Fin n) (Fin p) ℝ) (residual : Fin n → ℝ)
    (cluster : Fin n → Cluster) (g : Cluster) (j : Fin p) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i => cluster i = g), design i j * residual i

def clusterMeat {n p : ℕ} {Cluster : Type*} [DecidableEq Cluster]
    (design : Matrix (Fin n) (Fin p) ℝ) (residual : Fin n → ℝ)
    (cluster : Fin n → Cluster) (groups : Finset Cluster) : Matrix (Fin p) (Fin p) ℝ :=
  fun i j => ∑ g ∈ groups, clusterScore design residual cluster g i *
    clusterScore design residual cluster g j

def twoWayMeat {p : ℕ} (checkpoint firm intersection : Matrix (Fin p) (Fin p) ℝ) :
    Matrix (Fin p) (Fin p) ℝ := checkpoint + firm - intersection

def sandwich {p : ℕ} (inverseBread meat : Matrix (Fin p) (Fin p) ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  inverseBread * meat * inverseBreadᵀ

def computeEquivalentTokens (flops activeParameters : ℝ) : ℝ := flops / (6 * activeParameters)

def gpt4EstimatedRatio : ℝ := trainingRatio (13 * 10 ^ 12) (280 * 10 ^ 9)
def gpt4oEstimatedActive : ℝ := 400 * 10 ^ 9 / 4
def gpt4oEstimatedCompute : ℝ := (10 ^ 25 + 5 * 10 ^ 25) / 2
def gpt4oEstimatedRatio : ℝ :=
  trainingRatio (computeEquivalentTokens gpt4oEstimatedCompute gpt4oEstimatedActive) gpt4oEstimatedActive

theorem appendixD_ratios : gpt4EstimatedRatio = 325/7 ∧ gpt4oEstimatedRatio = 500 := by
  norm_num [gpt4EstimatedRatio, gpt4oEstimatedRatio, trainingRatio, computeEquivalentTokens,
    gpt4oEstimatedActive, gpt4oEstimatedCompute]

end
end ScalingPastMemorization
