import Papers.FLARE.Lean.FLARE
import Papers.HRMerge.Lean.Diagnostics
import Mathlib.MeasureTheory.Measure.ProbabilityMeasure

/-! Conditional entropy, the Fisher coefficient and the asymptotic comparisons of v4. -/

namespace FrequentistEnsembles
open Recurrent Uncertainty Filter MeasureTheory
open scoped BigOperators Topology ENNReal
noncomputable section

abbrev posteriorInformation := @Uncertainty.mutualInformation
abbrev bootstrapInformation := @Uncertainty.mutualInformation
abbrev fixedDatasetEnsemble := @Uncertainty.mutualInformation

def resamplingInformation {D S Y : Type*} [Fintype D] [Fintype S] [Fintype Y]
    (data : D → ℝ) (seed : S → ℝ) (probability : D → S → Y → ℝ) : ℝ :=
  mutualInformation data (fun d => mixture seed (probability d))

def seedInformation {D S Y : Type*} [Fintype D] [Fintype S] [Fintype Y]
    (data : D → ℝ) (seed : S → ℝ) (probability : D → S → Y → ℝ) : ℝ :=
  mean data (fun d => mutualInformation seed (probability d))

def nestedInformation {D S Y : Type*} [Fintype D] [Fintype S] [Fintype Y]
    (data : D → ℝ) (seed : S → ℝ) (probability : D → S → Y → ℝ) : ℝ :=
  entropy (mixture data (fun d => mixture seed (probability d))) -
    mean data (fun d => mean seed (fun s => entropy (probability d s)))

theorem nested_decomposition {D S Y : Type*} [Fintype D] [Fintype S] [Fintype Y]
    (data : D → ℝ) (seed : S → ℝ) (p : D → S → Y → ℝ) :
    nestedInformation data seed p = resamplingInformation data seed p + seedInformation data seed p := by
  unfold nestedInformation resamplingInformation seedInformation mutualInformation
  simp only [mean, mul_sub, Finset.sum_sub_distrib]
  ring

def predictedVariance {k d : ℕ} (jacobian : Matrix (Fin k) (Fin d) ℝ)
    (fisherInverse : Matrix (Fin d) (Fin d) ℝ) : Vec k :=
  fun i => FLARE.pushCovariance jacobian fisherInverse i i

def leadingTerm {k : ℕ} (sampleCount : ℝ) (reference variance : Vec k) : ℝ :=
  (∑ j, variance j / reference j) / (2 * sampleCount)

def binaryLeading (sampleCount p variance : ℝ) : ℝ :=
  variance / (2 * sampleCount * p * (1 - p))

theorem binary_leading_identity (n p v : ℝ) (hn : n ≠ 0) (hp : p ≠ 0) (hq : 1 - p ≠ 0) :
    (v / p + v / (1 - p)) / (2 * n) = binaryLeading n p v := by
  unfold binaryLeading
  field_simp [hn, hp, hq]
  ring

def entropyGradient {k : ℕ} (p : Vec k) : Vec k := fun i => -1 - Real.log (p i)
def entropyHessian {k : ℕ} (p : Vec k) : Mat k k := fun i j => if i = j then -1 / p i else 0
def entropyThird {k : ℕ} (p : Vec k) (i j l : Fin k) : ℝ :=
  if i = j ∧ j = l then 1 / (p i) ^ 2 else 0

def linearTaylor {k : ℕ} (center p : Vec k) : ℝ := ∑ j, (p j - center j) * entropyGradient center j
def quadraticTaylor {k : ℕ} (center p : Vec k) : ℝ := (-1 / 2) * ∑ j, (p j - center j) ^ 2 / center j
def cubicRemainder {k : ℕ} (center p intermediate : Vec k) : ℝ :=
  (1 / 6) * ∑ j, (p j - center j) ^ 3 / (intermediate j) ^ 2

def posteriorQuadratic {M : Type*} [Fintype M] {k : ℕ} (mass : M → ℝ) (p : M → Vec k) : ℝ :=
  (∑ j, populationVariance mass (fun m => p m j) / mixture mass p j) / 2

theorem mean_centered_zero {M : Type*} [Fintype M] (w v : M → ℝ) (h : ∑ m, w m = 1) :
    mean w (fun m => v m - mean w v) = 0 := by
  unfold mean
  simp only [mul_sub, Finset.sum_sub_distrib]
  rw [← Finset.sum_mul, h, one_mul, sub_self]

theorem mean_linear_taylor_zero {M : Type*} [Fintype M] {k : ℕ}
    (w : M → ℝ) (p : M → Vec k) (h : ∑ m, w m = 1) :
    mean w (fun m => linearTaylor (mixture w p) (p m)) = 0 := by
  simp only [mean, linearTaylor, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero
  intro j _
  simp only [← mul_assoc, ← Finset.sum_mul]
  change mean w (fun m => p m j - mean w (fun r => p r j)) * entropyGradient (mixture w p) j = 0
  rw [mean_centered_zero _ _ h, zero_mul]

theorem finite_taylor_information {M : Type*} [Fintype M] {k : ℕ}
    (w : M → ℝ) (p intermediate : M → Vec k) (hm : ∑ m, w m = 1)
    (hTaylor : ∀ m, entropy (p m) = entropy (mixture w p) + linearTaylor (mixture w p) (p m) +
      quadraticTaylor (mixture w p) (p m) + cubicRemainder (mixture w p) (p m) (intermediate m)) :
    mutualInformation w p =
      posteriorQuadratic w p - mean w (fun m => cubicRemainder (mixture w p) (p m) (intermediate m)) := by
  have hquad : mean w (fun m => quadraticTaylor (mixture w p) (p m)) = -posteriorQuadratic w p := by
    have hsum : (∑ m, w m * ∑ j, (p m j - mixture w p j) ^ 2 / mixture w p j) =
        ∑ j, (∑ m, w m * (p m j - mixture w p j) ^ 2) / mixture w p j := by
      simp only [Finset.mul_sum, Finset.sum_div]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro m _
      ring
    change (∑ m, w m * ((-1 / 2) * ∑ j, (p m j - mixture w p j) ^ 2 / mixture w p j)) = _
    conv_lhs => arg 2; ext m; rw [← mul_left_comm (-1 / 2)]
    rw [← Finset.mul_sum, hsum]
    unfold posteriorQuadratic populationVariance
    change (-1 / 2) * (∑ j, (∑ m, w m * (p m j - mixture w p j) ^ 2) / mixture w p j) =
      -((∑ j, (∑ m, w m * (p m j - mixture w p j) ^ 2) / mixture w p j) / 2)
    ring
  have hconst : mean w (fun _ => entropy (mixture w p)) = entropy (mixture w p) := by
    rw [mean, ← Finset.sum_mul, hm, one_mul]
  unfold mutualInformation
  have h : mean w (fun m => entropy (p m)) =
      entropy (mixture w p) - posteriorQuadratic w p +
        mean w (fun m => cubicRemainder (mixture w p) (p m) (intermediate m)) := by
    conv_lhs => arg 2; ext m; rw [hTaylor m]
    have add (f g : M → ℝ) : mean w (fun i => f i + g i) = mean w f + mean w g := by
      simp [mean, mul_add, Finset.sum_add_distrib]
    rw [add, add, add, hconst, mean_linear_taylor_zero _ _ hm, hquad]
    ring
  rw [h]
  ring

def fisherScore {d : ℕ} (dProbability : Vec d) (probability : ℝ) : Vec d :=
  fun j => dProbability j / probability

def binaryLogistic (intercept slope x : ℝ) : ℝ :=
  1 / (1 + Real.exp (-(slope * x + intercept)))

def weightedLogLikelihood {n : ℕ} (weight probability : Vec n) : ℝ :=
  ∑ i, weight i * Real.log (probability i)

def maximizesWeightedLikelihood {Θ : Type*} {n : ℕ} (weight : Vec n) (p : Θ → Vec n)
    (estimate : Θ) : Prop :=
  ∀ θ, weightedLogLikelihood weight (p θ) ≤ weightedLogLikelihood weight (p estimate)

def meanScore {X : Type*} [Fintype X] {d : ℕ} (mass : X → ℝ) (score : X → Vec d) : Vec d :=
  fun j => mean mass (fun x => score x j)

def centeredScore {X : Type*} [Fintype X] {d : ℕ} (mass : X → ℝ) (score : X → Vec d) : Prop :=
  meanScore mass score = 0

def scoreFisher {X : Type*} [Fintype X] {d : ℕ} (mass : X → ℝ) (score : X → Vec d) : Mat d d :=
  fun i j => mean mass (fun x => score x i * score x j)

def scoreResidual {n d : ℕ} (weight : Vec n) (score : Mat n d) : Vec d :=
  fun j => Real.sqrt n * meanScore weight score j

def momentControl {M : Type*} [Fintype M] {k : ℕ} (weight : ℕ → M → ℝ)
    (prediction : ℕ → M → Vec k) (truth : Vec k) (δ bound : ℝ) : Prop :=
  ∀ n j, mean (weight n) (fun m => Real.rpow (|Real.sqrt n * (prediction n m j - truth j)|) (3 + δ))
    ≤ bound

def scaledParameter {d : ℕ} (n : ℕ) (estimate center : Vec d) : Vec d :=
  fun j => Real.sqrt n * (estimate j - center j)

def boundedLipschitzDistance {E : Type*} [PseudoMetricSpace E] [MeasurableSpace E]
    (μ ν : Measure E) : ℝ :=
  sSup {difference | ∃ f : E → ℝ, LipschitzWith 1 f ∧ (∀ x, |f x| ≤ 1) ∧
    difference = |(∫ x, f x ∂μ) - (∫ x, f x ∂ν)|}

def convergesInProbability {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (law : ∀ n, Measure (Ω n)) (x : ∀ n, Ω n → ℝ) (target : ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun n => law n {ω | ε < |x n ω - target|}) atTop (𝓝 0)

def uniformlyConsistentTests {P Ω : Type*} [PseudoMetricSpace P] [MeasurableSpace Ω]
    (θ₀ : P) (law : ℕ → P → Measure Ω) (test : ℕ → Set Ω) (ε : ℝ) : Prop :=
  Tendsto (fun n => law n θ₀ (test n)) atTop (𝓝 0) ∧
    Tendsto (fun n => ⨆ θ : {θ : P // ε < dist θ θ₀}, law n θ (test n)ᶜ) atTop (𝓝 0)

def scaledRemainder (sampleCount value leading : ℝ) : ℝ := sampleCount * value - leading

theorem same_leading_ratio {I : Type*} (l : Filter I) {bayesian bootstrap : I → ℝ} {a : ℝ}
    (h₁ : Tendsto bayesian l (𝓝 a)) (h₂ : Tendsto bootstrap l (𝓝 a)) (ha : a ≠ 0) :
    Tendsto (fun n => bayesian n / bootstrap n) l (𝓝 1) := by
  change Tendsto (bayesian / bootstrap) l (𝓝 1)
  simpa [ha] using h₁.div h₂ ha

def originSlope {n : ℕ} (x y : Vec n) : ℝ := dot x y / dot x x
abbrev rankCorrelation := @HRMerge.spearman

def influenceApproximation {n d : ℕ} (base : Vec d) (weights : Vec n) (influence : Mat n d) : Vec d :=
  fun j => base j + ∑ i, (weights i - 1) * influence i j

def normalizedExponentialWeights {n : ℕ} (raw : Vec n) : Vec n :=
  fun i => (n : ℝ) * raw i / ∑ j, raw j

def dirichletWeight {n : ℕ} (raw : Vec n) : Vec n := fun i => raw i / ∑ j, raw j

theorem dirichlet_weight_sum {n : ℕ} (raw : Vec n) (h : ∑ j, raw j ≠ 0) :
    ∑ i, dirichletWeight raw i = 1 := by
  simp only [dirichletWeight, ← Finset.sum_div]
  exact div_self h

def empiricalLogLikelihoodHessian {n d : ℕ} (hessian : Fin n → Mat d d) : Mat d d :=
  fun i j => (∑ k, hessian k i j) / n

def influenceFunction {d : ℕ} (inverseHessian : Mat d d) (score : Vec d) : Vec d :=
  fun j => -(mv inverseHessian score j)

def laplacePrecision {d : ℕ} (data prior : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d) (Fin d) ℝ := data + prior

end
end FrequentistEnsembles
