import Papers.DecisionUncertainty.Lean.VerifiedLimits
import Papers.Shared.Lean.Uncertainty

/-! Polynomial-chaos attribution, diagnostic bounds and decision values. -/

namespace DecisionUncertainty
open Recurrent Uncertainty
open scoped BigOperators
noncomputable section

def expansion {J : Type*} (support : Finset J) (coefficient basis : J → ℝ) : ℝ :=
  ∑ j ∈ support, coefficient j * basis j

def totalDegree {d : ℕ} (j : Fin d → ℕ) : ℕ := ∑ k, j k

def polynomialVariance {d : ℕ} (pce : PCExpansion d) : ℝ :=
  ∑ j ∈ pce.support, if totalDegree j > 0 then pce.coefficients j ^ 2 else 0

def totalOrder {d : ℕ} (pce : PCExpansion d) (i : Fin d) : ℝ :=
  (∑ j ∈ pce.support, if j i > 0 then pce.coefficients j ^ 2 else 0) / polynomialVariance pce

def interactionFraction {d : ℕ} (pce : PCExpansion d) : ℝ := 1 - ∑ i, sobol_first_order pce i

def hyperbolicDegree {d : ℕ} (j : Fin d → ℕ) (q : ℝ) : ℝ :=
  Real.rpow (∑ i, Real.rpow (j i) q) (1 / q)

def candidateTermCount (dimension degree : ℕ) : ℕ := (dimension + degree).choose degree

def empiricalMoment {n : ℕ} (samples : Vec n) (degree : ℕ) : ℝ :=
  mean (uniform n) (fun i => samples i ^ degree)

def momentMatrix {n : ℕ} (samples : Vec n) (degree : ℕ) : Mat (degree + 1) (degree + 1) :=
  fun i j => empiricalMoment samples (i.val + j.val)

def isOrthonormal {J X : Type*} [DecidableEq J] [Fintype X] (input : X → ℝ) (basis : J → X → ℝ) : Prop :=
  ∀ i j, mean input (fun x => basis i x * basis j x) = if i = j then 1 else 0

def bestSparseTail {J : Type*} [DecidableEq J] (all : Finset J) (coefficient : J → ℝ) (sparsity : ℕ) : ℝ :=
  sInf {error | ∃ active ⊆ all, active.card ≤ sparsity ∧
    error = ∑ j ∈ all.filter (fun j => j ∉ active), |coefficient j|}

def normalizedDesign {L P : ℕ} (basis : Mat L P) : Mat L P :=
  fun l j => basis l j / Real.sqrt L

def restrictedIsometry {L P : ℕ} (design : Mat L P) (order : ℕ) (δ : ℝ) : Prop :=
  ∀ c : Vec P, (Finset.univ.filter fun i => c i ≠ 0).card ≤ order →
    (1 - δ) * dot c c ≤ dot (mv design c) (mv design c) ∧
      dot (mv design c) (mv design c) ≤ (1 + δ) * dot c c

def recoveryIsometryThreshold : ℝ := Real.sqrt 2 - 1

def sparseRecoveryBound (tail sparsity noise c₀ c₁ : ℝ) : ℝ :=
  c₀ * tail / Real.sqrt sparsity + c₁ * noise

def sparseSampleRate (sparsity dictionary : ℝ) : ℝ := sparsity * (Real.log dictionary) ^ 3

def basisEnvelope {J : Type*} (support : Finset J) (basis : J → ℝ) : ℝ :=
  Real.sqrt (∑ j ∈ support, (basis j) ^ 2)

def fidelityBound (basisAmplitude coefficientError : ℝ) : ℝ := basisAmplitude * coefficientError

def deltaSobolBound (coefficientNorm error variance : ℝ) : ℝ :=
  (2 * coefficientNorm * error + error ^ 2) / variance

def trajectoryBalance {n : ℕ} (partition reward : ℝ) (forward backward : Vec n) : ℝ :=
  (Real.log (partition * (∏ t, forward t) / (reward * ∏ t, backward t))) ^ 2

def subtrajectoryBalance {n : ℕ} (startFlow endFlow : ℝ) (forward backward : Vec n)
    (first last : ℕ) : ℝ :=
  let segment := Finset.univ.filter (fun i : Fin n => first ≤ i.val ∧ i.val < last)
  (Real.log (startFlow * (∏ t ∈ segment, forward t) / (endFlow * ∏ t ∈ segment, backward t))) ^ 2

def additiveLogRatio {n : ℕ} (p : Vec (n + 1)) (i : Fin n) : ℝ := Real.log (p i.castSucc / p (Fin.last n))

def inverseLogRatio {n : ℕ} (z : Vec n) : Vec (n + 1) :=
  softmax (Fin.snoc z 0)

def surrogatePolicy {n d : ℕ} (pce : Fin n → PCExpansion d) (basis : (Fin d → ℕ) → ℝ) : Vec (n + 1) :=
  inverseLogRatio (fun i => expansion (pce i).support (pce i).coefficients basis)

def meanActionSobol {n d : ℕ} (pce : Fin n → PCExpansion d) (i : Fin d) : ℝ × ℝ :=
  (mean (uniform n) (fun k => sobol_first_order (pce k) i),
    mean (uniform n) (fun k => totalOrder (pce k) i))

def correctedLOO {n : ℕ} (residual leverage : Vec n) (parameters : ℕ) (gramInverseTrace : ℝ) : ℝ :=
  mean (uniform n) (fun i => (residual i / (1 - leverage i)) ^ 2) *
    (1 - (parameters : ℝ) / n)⁻¹ * (1 + gramInverseTrace)

def totalVariation {n : ℕ} (p q : Vec n) : ℝ := (∑ i, |p i - q i|) / 2

def fragility {M : Type*} [Fintype M] {n : ℕ} (w : M → ℝ) (policy : M → Vec n) : ℝ :=
  mean w (fun m => totalVariation (policy m) (mixture w policy))

def policyValue {n : ℕ} (policy reward : Vec n) : ℝ := mean policy reward

theorem decision_value_bound {n : ℕ} (p q r : Vec n) (R : ℝ) (h : ∀ i, |r i| ≤ R) :
    |policyValue p r - policyValue q r| ≤ 2 * R * totalVariation p q := by
  have eq : policyValue p r - policyValue q r = ∑ i, (p i - q i) * r i := by
    simp [policyValue, mean, sub_mul, Finset.sum_sub_distrib]
  rw [eq]
  have h' := value_diff_le_l1 p q r R h
  unfold totalVariation
  linarith

def shapleyWeight (dimension selected : ℕ) : ℝ :=
  (Nat.factorial selected : ℝ) * Nat.factorial (dimension - selected - 1) / Nat.factorial dimension

def shapleyEffect {d : ℕ} (variance : Finset (Fin d) → ℝ) (i : Fin d) : ℝ :=
  (∑ s ∈ (Finset.univ.erase i).powerset,
    shapleyWeight d s.card * (variance (insert i s) - variance s)) / variance Finset.univ

def doubleCenteredDistance {n : ℕ} (distance : Mat n n) : Mat n n :=
  fun i j => distance i j - mean (uniform n) (distance i) - mean (uniform n) (fun k => distance k j) +
    mean (uniform n) (fun k => mean (uniform n) (distance k))

def distanceCovarianceSquared {n : ℕ} (a b : Mat n n) : ℝ :=
  mean (uniform n) (fun i => mean (uniform n) (fun j => a i j * b i j))

def distanceCorrelation {n : ℕ} (left right : Mat n n) : ℝ :=
  let a := doubleCenteredDistance left
  let b := doubleCenteredDistance right
  Real.sqrt (distanceCovarianceSquared a b /
    Real.sqrt (distanceCovarianceSquared a a * distanceCovarianceSquared b b))

def conditionedExpansion {d : ℕ} (pce : PCExpansion d) (resolved : Finset (Fin d))
    (basis : (Fin d → ℕ) → ℝ) : ℝ :=
  expansion (pce.support.filter fun j => ∀ i, j i > 0 → i ∈ resolved) pce.coefficients basis

def residualValueVariance {M : Type*} [Fintype M] (w value conditional : M → ℝ) : ℝ :=
  populationVariance w (value - conditional) / populationVariance w value

def trainingNoiseFraction (seedVariance ensembleVariance : ℝ) : ℝ := seedVariance / ensembleVariance

def maternFiveHalves (distance scale variance : ℝ) : ℝ :=
  let r := Real.sqrt 5 * distance / scale
  variance * (1 + r + r ^ 2 / 3) * Real.exp (-r)

def karhunenLoeve {n : ℕ} (center : ℝ) (eigenvalue score mode : Vec n) : ℝ :=
  center + ∑ j, Real.sqrt (eigenvalue j) * score j * mode j

def wienerEigenvalue (duration : ℝ) (i : ℕ) : ℝ :=
  duration ^ 2 / (((i : ℝ) + 1 / 2) * Real.pi) ^ 2

def wienerBasis (duration time : ℝ) (i : ℕ) : ℝ :=
  Real.sqrt (2 / duration) * Real.sin (((i : ℝ) + 1 / 2) * Real.pi * time / duration)

def wienerApproximation {n : ℕ} (duration time : ℝ) (coordinates : Vec n) : ℝ :=
  ∑ i, coordinates i * Real.sqrt (wienerEigenvalue duration i.val) * wienerBasis duration time i.val

def linearNode {n : ℕ} (parent coefficient : Vec n) (noise : ℝ) : ℝ := dot parent coefficient + noise

def preferenceLoss (preferred other : ℝ) : ℝ := Real.log (1 + Real.exp (other - preferred))
def softThompson {n : ℕ} (scores : Vec n) (temperature : ℝ) : Vec n := softmax (fun i => scores i / temperature)
def rewardGap (proxy gold : ℝ) : ℝ := proxy - gold

def squaredPredictionError {n : ℕ} (truth prediction : Vec n) : ℝ :=
  mean (uniform n) (fun i => (truth i - prediction i) ^ 2)

def squaredPredictionErrorRelative {n : ℕ} (truth prediction : Vec n) : ℝ :=
  squaredPredictionError truth prediction / populationVariance (uniform n) truth

def maximumMeanSquaredError {n k : ℕ} (truth prediction : Mat n k) : ℝ :=
  sSup (Set.range fun j => squaredPredictionError (fun i => truth i j) (fun i => prediction i j))

def relativeMultioutputMSE {n k : ℕ} (truth prediction : Mat n k) : ℝ :=
  (∑ j, squaredPredictionError (fun i => truth i j) (fun i => prediction i j)) /
    ∑ j, populationVariance (uniform n) (fun i => truth i j)

def empiricalCDF {n : ℕ} (samples : Vec n) (x : ℝ) : ℝ :=
  mean (uniform n) (fun i => if samples i ≤ x then 1 else 0)

def kolmogorovSmirnov (cdf₁ cdf₂ : ℝ → ℝ) : ℝ :=
  sSup (Set.range fun x => |cdf₁ x - cdf₂ x|)

def predictionIntervalCoverage {n : ℕ} (z : Vec n) (cutoff : ℝ) : ℝ :=
  mean (uniform n) (fun i => if |z i| ≤ cutoff then 1 else 0)

def predictionIntervalWidth (cutoff scale : ℝ) : ℝ := 2 * cutoff * scale

def withinBestFraction (tolerance best value : ℝ) : Prop := best - tolerance * |best| ≤ value

def gaussianCRPS (z scale cdf density : ℝ) : ℝ :=
  scale * (z * (2 * cdf - 1) + 2 * density - 1 / Real.sqrt Real.pi)

def mahalanobisSquared {n : ℕ} (score : Vec n) (inverse : Mat n n) : ℝ :=
  dot score (mv inverse score)

end
end DecisionUncertainty
