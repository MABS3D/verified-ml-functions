import Papers.Shared.Lean.Uncertainty
import Mathlib.Data.Matrix.Mul

/-! Fisher–Laplace uncertainty for forward and fixed-noise reverse diffusion. -/

namespace FLARE
open Recurrent Uncertainty
open scoped BigOperators Matrix
noncomputable section

def forwardMean {d : ℕ} (α : ℝ) (x : Vec d) : Vec d := fun i => Real.sqrt α * x i
def forwardVariance (α : ℝ) : ℝ := 1 - α
def cumulativeAlpha (α : ℕ → ℝ) (t : ℕ) : ℝ := ∏ j ∈ Finset.range t, α j

def gaussianForward {d : ℕ} (α : ℝ) (x noise : Vec d) : Vec d :=
  fun i => forwardMean α x i + Real.sqrt (forwardVariance α) * noise i

def reverseMean {d : ℕ} (a b : ℝ) (x epsilon : Vec d) : Vec d := fun i => a * x i - b * epsilon i
def reverseStep {d : ℕ} (a b : ℝ) (x epsilon η : Vec d) : Vec d := reverseMean a b x epsilon + η
def reverseNoiseVariance (β previous cumulative : ℝ) : ℝ := (1 - previous) / (1 - cumulative) * β

def reportedCoefficients (α cumulative : ℝ) : ℝ × ℝ :=
  (1 / Real.sqrt α * (1 - (1 - α) / Real.sqrt (1 - cumulative)),
   Real.sqrt (1 - α) / Real.sqrt α)

/-- The epsilon parameterization used by the main text and Algorithm 1. -/
def algorithmCoefficients (α cumulative : ℝ) : ℝ × ℝ :=
  ((Real.sqrt α)⁻¹, (1 - α) / (Real.sqrt α * Real.sqrt (1 - cumulative)))

def sectionOneNoiseVariance (β previousAlpha cumulative : ℝ) : ℝ :=
  reverseNoiseVariance β previousAlpha cumulative

theorem algorithm_reverse_mean {d : ℕ} (α cumulative : ℝ) (x ε : Vec d) :
    reverseMean (algorithmCoefficients α cumulative).1 (algorithmCoefficients α cumulative).2 x ε =
      fun i => (Real.sqrt α)⁻¹ * (x i - (1 - α) / Real.sqrt (1 - cumulative) * ε i) := by
  funext i
  unfold reverseMean algorithmCoefficients
  rw [div_eq_mul_inv, mul_inv, div_eq_mul_inv]
  ring

def referenceTrajectory {d : ℕ} (steps : List (ℝ × ℝ)) (denoise : ℕ → Vec d → Vec d)
    (terminal : Vec d) : List (Vec d) :=
  steps.zipIdx.foldr
    (fun ((a, b), t) path =>
      let state := path.headD terminal
      reverseMean a b state (denoise t state) :: path)
    [terminal]

def posteriorMode {P : Type*} (logLikelihood logPrior : P → ℝ) (estimate : P) : Prop :=
  ∀ p, logLikelihood p + logPrior p ≤ logLikelihood estimate + logPrior estimate

def identityCov {d : ℕ} (γ : ℝ) : Matrix (Fin d) (Fin d) ℝ := Matrix.diagonal (fun _ => γ)

def crossCovariance {M : Type*} [Fintype M] {d e : ℕ} (w : M → ℝ)
    (x : M → Vec d) (y : M → Vec e) : Matrix (Fin d) (Fin e) ℝ :=
  fun i j => covariance w (fun m => x m i) (fun m => y m j)

def totalCovariance {M : Type*} [Fintype M] {d : ℕ} (w : M → ℝ) (conditionalMean : M → Vec d)
    (conditionalCov : M → Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  fun i j => mean w (fun m => conditionalCov m i j) + crossCovariance w conditionalMean conditionalMean i j

theorem conditional_constant_covariance {M : Type*} [Fintype M] {d : ℕ} (w : M → ℝ)
    (h : ∑ m, w m = 1) (μ : M → Vec d) (conditional : Matrix (Fin d) (Fin d) ℝ) :
    totalCovariance w μ (fun _ => conditional) = conditional + crossCovariance w μ μ := by
  ext i j
  simp [totalCovariance, mean, ← Finset.sum_mul, h]

def denoiserTaylor {d p : ℕ} (atMode : Vec d) (jac : Mat d p) (offset : Vec p) (residual : Vec d) : Vec d :=
  atMode + mv jac offset + residual

def pushCovariance {d p : ℕ} (J : Matrix (Fin d) (Fin p) ℝ)
    (parameterCov : Matrix (Fin p) (Fin p) ℝ) : Matrix (Fin d) (Fin d) ℝ := J * parameterCov * Jᵀ

def localEpistemic {d p : ℕ} (b : ℝ) (J : Matrix (Fin d) (Fin p) ℝ)
    (parameterCov : Matrix (Fin p) (Fin p) ℝ) : Matrix (Fin d) (Fin d) ℝ := b ^ 2 • pushCovariance J parameterCov

def localTotal {d p : ℕ} (β b : ℝ) (J : Matrix (Fin d) (Fin p) ℝ)
    (parameterCov : Matrix (Fin p) (Fin p) ℝ) (remainder : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d) (Fin d) ℝ := identityCov β + localEpistemic b J parameterCov + remainder

def propagate {d : ℕ} (a : ℝ) (future innovation : Matrix (Fin d) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  a ^ 2 • future + innovation

def propagationWeights (a b : ℕ → ℝ) (t : ℕ) : ℝ :=
  (∏ j ∈ Finset.range t, a j) ^ 2 * b t ^ 2

def propagatedSum {d p : ℕ} (a b : ℕ → ℝ) (J : ℕ → Matrix (Fin d) (Fin p) ℝ)
    (parameterCov : Matrix (Fin p) (Fin p) ℝ) (T : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  ∑ t ∈ Finset.range T, propagationWeights a b t • pushCovariance (J t) parameterCov

def selectColumns {d p k : ℕ} (subset : Fin k ↪ Fin p) (J : Matrix (Fin d) (Fin p) ℝ) :
    Matrix (Fin d) (Fin k) ℝ := fun i j => J i (subset j)

def gaussNewton {m d p : ℕ} (J : Fin m → Matrix (Fin d) (Fin p) ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  (1 / (m : ℝ)) • ∑ i, (J i)ᵀ * J i

def fisherAction {m d p : ℕ} (J : Fin m → Matrix (Fin d) (Fin p) ℝ)
    (ridge : ℝ) (vector : Vec p) : Vec p :=
  fun j => ridge * vector j + (1 / (m : ℝ)) * ∑ i, mv ((J i)ᵀ) (mv (J i) vector) j

def precisionQuadratic {p : ℕ} (gradient solved : Vec p) : ℝ := dot gradient solved

def ridgePrecision {p : ℕ} (h : Matrix (Fin p) (Fin p) ℝ) (ridge : ℝ) :
    Matrix (Fin p) (Fin p) ℝ := h + identityCov ridge

def inversePrecision {p : ℕ} (precision inverse : Matrix (Fin p) (Fin p) ℝ) : Prop :=
  precision * inverse = 1 ∧ inverse * precision = 1

def traceSolve {d p : ℕ} (J solved : Matrix (Fin d) (Fin p) ℝ) : ℝ :=
  ∑ k, dot (J k) (solved k)

def solves {d p : ℕ} (precision : Matrix (Fin p) (Fin p) ℝ) (J solved : Matrix (Fin d) (Fin p) ℝ) : Prop :=
  precision * solvedᵀ = Jᵀ

theorem trace_solve {d p : ℕ} (J Z : Matrix (Fin d) (Fin p) ℝ) :
    (J * Zᵀ).trace = traceSolve J Z := by
  simp [Matrix.trace, Matrix.diag, Matrix.mul_apply, traceSolve, dot]

def frobeniusSquared {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ∑ i, ∑ j, (A i j) ^ 2

theorem least_squares_trace {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) :
    (Xᵀ * X).trace = frobeniusSquared X := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, frobeniusSquared, pow_two]
  exact Finset.sum_comm

def leastSquaresLoss {k m n : ℕ} (A : Matrix (Fin k) (Fin m) ℝ)
    (X : Matrix (Fin m) (Fin n) ℝ) (B : Matrix (Fin k) (Fin n) ℝ) : ℝ := frobeniusSquared (A * X - B)

def solvesMinimumNorm {k m n : ℕ} (A : Matrix (Fin k) (Fin m) ℝ)
    (B : Matrix (Fin k) (Fin n) ℝ) (X : Matrix (Fin m) (Fin n) ℝ) : Prop :=
  (∀ Z, leastSquaresLoss A X B ≤ leastSquaresLoss A Z B) ∧
  ∀ Z, leastSquaresLoss A Z B = leastSquaresLoss A X B → frobeniusSquared X ≤ frobeniusSquared Z

def subspaceRate (p γ μ m δ κ : ℝ) : ℝ := Real.sqrt (p * γ * μ / (m * δ)) * κ

def singularCondition (largest smallest : ℝ) : ℝ := largest / smallest

def subspaceCoherence {p rank : ℕ} (leftSingularVectors : Mat p rank) : ℝ :=
  sSup (Set.range fun i => dot (leftSingularVectors i) (leftSingularVectors i))

def hasAlignment {p l : ℕ} (query : Matrix (Fin p) (Fin l) ℝ)
    (projector : Matrix (Fin p) (Fin p) ℝ) (γ : ℝ) : Prop :=
  γ * frobeniusSquared ((1 - projector) * query) ≤ frobeniusSquared (projector * query)

def traceGap (exact_ approximated : ℝ) : ℝ := |exact_ - approximated|

theorem squared_norm_gap (x y ε : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) (he : 0 ≤ ε)
    (h : |x - y| ≤ ε * x) : |x ^ 2 - y ^ 2| ≤ (2 + ε) * ε * x ^ 2 := by
  have hs : x + y ≤ (2 + ε) * x := by linarith [(abs_le.mp h).1]
  have hfactor : x ^ 2 - y ^ 2 = (x - y) * (x + y) := by ring
  rw [hfactor, abs_mul, abs_of_nonneg (by positivity : 0 ≤ x + y)]
  calc
    _ ≤ (ε * x) * ((2 + ε) * x) := mul_le_mul h hs (by positivity) (by positivity)
    _ = _ := by ring

def gapClosure (filtered unfiltered : ℝ) : ℝ :=
  (|(1 / 2 : ℝ) - filtered| - |(1 / 2 : ℝ) - unfiltered|) / |(1 / 2 : ℝ) - unfiltered|

def spectralInnovation {d p r : ℕ} (b : ℝ) (J : Matrix (Fin d) (Fin p) ℝ) (eigenvalues : Vec r)
    (basis : Mat r p) : Matrix (Fin d) (Fin d) ℝ :=
  fun i j => b ^ 2 * ∑ k, eigenvalues k * mv J (basis k) i * mv J (basis k) j

def exactPropagation {d : ℕ} (a b : ℝ) (state denoiser cross : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d) (Fin d) ℝ := a ^ 2 • state + b ^ 2 • denoiser - (a * b) • (cross + crossᵀ)

def printedSectionFourStep {d : ℕ} (a b : ℝ) (state denoiser cross : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d) (Fin d) ℝ := a ^ 2 • state + b ^ 2 • denoiser + (2 * a * b) • cross

def scalarCovarianceStep (a b state denoiser cross : ℝ) : ℝ :=
  a ^ 2 * state + b ^ 2 * denoiser - 2 * a * b * cross

theorem scalar_variance_step {M : Type*} [Fintype M] (w x y : M → ℝ) (a b : ℝ) :
    populationVariance w (fun m => a * x m - b * y m) =
      scalarCovarianceStep a b (populationVariance w x) (populationVariance w y) (covariance w x y) := by
  have linear : mean w (fun m => a * x m - b * y m) = a * mean w x - b * mean w y := by
    unfold mean
    simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
    congr 1 <;> (apply Finset.sum_congr rfl; intro i _; ring)
  unfold populationVariance covariance scalarCovarianceStep
  change (∑ i, w i * (a * x i - b * y i - mean w (fun m => a * x m - b * y m)) ^ 2) =
    a ^ 2 * (∑ i, w i * (x i - mean w x) ^ 2) + b ^ 2 * (∑ i, w i * (y i - mean w y) ^ 2) -
      2 * a * b * (∑ i, w i * ((x i - mean w x) * (y i - mean w y)))
  rw [linear]
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

def directionalBounds (a b δ state innovation : ℝ) : ℝ × ℝ :=
  ((a ^ 2 - |a * b| * δ) * state + (b ^ 2 - |a * b| / δ) * innovation,
   (a ^ 2 + |a * b| * δ) * state + (b ^ 2 + |a * b| / δ) * innovation)

def schwartzBound (xVariance yVariance : ℝ) : ℝ := Real.sqrt xVariance * Real.sqrt yVariance
def youngBound (δ xVariance yVariance : ℝ) : ℝ := δ * xVariance + δ⁻¹ * yVariance
def lipschitzCrossBound (L J trace top : ℝ) : ℝ := L * J * Real.sqrt (trace * top)

def sampleCross {n : ℕ} (state innovation : Vec n) : ℝ :=
  (∑ i, (state i - mean (uniform n) state) * (innovation i - mean (uniform n) innovation)) / ((n : ℝ) - 1)

def relativeCrossEffect (withCross withoutCross : ℝ) : ℝ := (withCross - withoutCross) / withoutCross

def monteCarloCross {samples d : ℕ} (state innovation : Mat samples d) : Vec d :=
  fun j => sampleCross (fun s => state s j) (fun s => innovation s j)
def noninferiorityHypotheses (meanRelative threshold : ℝ) : Prop × Prop :=
  (threshold ≤ meanRelative, meanRelative < threshold)

def noninferiorityStatistic {m : ℕ} (relative : Vec m) (threshold : ℝ) : ℝ :=
  (mean (uniform m) relative - threshold) /
    Real.sqrt (populationVariance (uniform m) relative / ((m : ℝ) - 1))

def discriminatorAccuracy {n : ℕ} (prediction gold : Fin n → Bool) : ℝ :=
  mean (uniform n) (fun i => if prediction i = gold i then 1 else 0)

def strictRankingAUC {P N : Type*} [Fintype P] [Fintype N]
    (posMass : P → ℝ) (negMass : N → ℝ) (posScore : P → ℝ) (negScore : N → ℝ) : ℝ :=
  mean posMass (fun i => mean negMass (fun j => if negScore j < posScore i then 1 else 0))

def bimodalSignal (time sign noise : ℝ) : ℝ := sign * Real.sin (2 * Real.pi * time) + noise
def chirpSignal (time amplitude frequency rate noise : ℝ) : ℝ :=
  amplitude * Real.sin (2 * Real.pi * (frequency * time + rate * time ^ 2 / 2)) + noise
def dampedSignal (time amplitude decay frequency phase noise : ℝ) : ℝ :=
  amplitude * Real.exp (-decay * time) * Real.sin (2 * Real.pi * frequency * time + phase) + noise

end
end FLARE
