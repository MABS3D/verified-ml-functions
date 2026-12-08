import Papers.InternalRepetition.Lean.Internal
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-! Block covariance, OLS aliasing and the conditional risks in §4.4 and Appendix D. -/

namespace InternalRepetition
open scoped Matrix BigOperators
open MeasureTheory
noncomputable section

abbrev Mat (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ
abbrev Rows (unique repeated copies : ℕ) := Fin unique ⊕ (Fin repeated × Fin copies)

def expandedRows (unique repeated copies : ℕ) : ℕ := unique + copies * repeated

theorem expandedRows_card (unique repeated copies : ℕ) :
    Fintype.card (Rows unique repeated copies) = expandedRows unique repeated copies := by
  simp [expandedRows, Nat.mul_comm]

/-- Equation (8). Different original observations have zero covariance. -/
def duplicateCov (n d r : ℕ) : Matrix (Rows n d r) (Rows n d r) ℝ :=
  fun i j => match i, j with
  | .inl a, .inl b => if a = b then 1 else 0
  | .inr a, .inr b => if a.1 = b.1 then 1 else 0
  | _, _ => 0

def expandObserved {n d m r : ℕ} (u : Mat n m) (v : Mat d m) : Matrix (Rows n d r) (Fin m) ℝ :=
  fun i j => match i with
  | .inl a => u a j
  | .inr a => v a.1 j

def gramOf {I J : Type*} [Fintype I] (x : Matrix I J ℝ) : Matrix J J ℝ := xᵀ * x

def expandedGram {m : ℕ} (unique repeated : Mat m m) (copies : ℕ) : Mat m m :=
  unique + (copies : ℝ) • repeated

def duplicatedNoiseGram {m : ℕ} (unique repeated : Mat m m) (copies : ℕ) : Mat m m :=
  unique + (copies : ℝ) ^ 2 • repeated

theorem cov_mul_expanded {n d m r : ℕ} (u : Mat n m) (v : Mat d m) :
    duplicateCov n d r * expandObserved u v = expandObserved u ((r : ℝ) • v) := by
  ext i j
  cases i with
  | inl a =>
    simp [Matrix.mul_apply, duplicateCov, expandObserved, Fintype.sum_sum_type]
  | inr a =>
    simp [Matrix.mul_apply, duplicateCov, expandObserved, Fintype.sum_sum_type,
      Fintype.sum_prod_type, nsmul_eq_mul]

private theorem expanded_crossGram {n d m r : ℕ} (u : Mat n m) (v : Mat d m) (scale : ℝ) :
    (expandObserved (r := r) u v)ᵀ * expandObserved u (scale • v) =
      gramOf u + ((r : ℝ) * scale) • gramOf v := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, gramOf, Fintype.sum_sum_type,
    Fintype.sum_prod_type, expandObserved, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
    Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem expanded_observed_gram {n d m r : ℕ} (u : Mat n m) (v : Mat d m) :
    gramOf (expandObserved (r := r) u v) = expandedGram (gramOf u) (gramOf v) r := by
  simpa only [one_smul, mul_one, gramOf, expandedGram] using expanded_crossGram (r := r) u v 1

theorem expanded_noise_gram {n d m r : ℕ} (u : Mat n m) (v : Mat d m) :
    (expandObserved (r := r) u v)ᵀ * duplicateCov n d r * expandObserved u v =
      duplicatedNoiseGram (gramOf u) (gramOf v) r := by
  rw [Matrix.mul_assoc, cov_mul_expanded (r := r), expanded_crossGram, duplicatedNoiseGram, pow_two]

theorem duplicateCov_trace (n d r : ℕ) : Matrix.trace (duplicateCov n d r) = expandedRows n d r := by
  simp [Matrix.trace, Matrix.diag, duplicateCov, expandedRows, Fintype.sum_sum_type,
    nsmul_eq_mul, mul_comm]

def conditionalNoiseCovariance {n d r : ℕ} (omittedEnergy : ℝ) :
    Matrix (Rows n d r) (Rows n d r) ℝ :=
  omittedEnergy • duplicateCov n d r

def noiselessLabels {I J K : Type*} [Fintype J] [Fintype K]
    (observed : Matrix I J ℝ) (omitted : Matrix I K ℝ)
    (βin : J → ℝ) (βout : K → ℝ) : I → ℝ :=
  observed.mulVec βin + omitted.mulVec βout

def ols {I J : Type*} [Fintype I] [Fintype J] (x : Matrix I J ℝ)
    (inverse : Matrix J J ℝ) (labels : I → ℝ) : J → ℝ :=
  inverse.mulVec (xᵀ.mulVec labels)

def aliasing {I J : Type*} [Fintype I] [Fintype J] (x : Matrix I J ℝ)
    (inverse : Matrix J J ℝ) (omittedSignal : I → ℝ) : J → ℝ :=
  ols x inverse omittedSignal

theorem ols_decomposition {I J : Type*} [Fintype I] [Fintype J] [DecidableEq J]
    (x : Matrix I J ℝ) (inverse : Matrix J J ℝ)
    (h : inverse * (xᵀ * x) = 1) (β : J → ℝ) (z : I → ℝ) :
    ols x inverse (x.mulVec β + z) = β + aliasing x inverse z := by
  simp only [ols, aliasing, Matrix.mulVec_add, Matrix.mulVec_mulVec, h, Matrix.one_mulVec]

def hatMatrix {I J : Type*} [Fintype J] (x : Matrix I J ℝ) (inverse : Matrix J J ℝ) :
    Matrix I I ℝ := x * inverse * xᵀ

theorem hat_idempotent {I J : Type*} [Fintype I] [Fintype J] [DecidableEq J]
    (x : Matrix I J ℝ) (inverse : Matrix J J ℝ) (h : (xᵀ * x) * inverse = 1) :
    hatMatrix x inverse * hatMatrix x inverse = hatMatrix x inverse := by
  calc
    _ = x * inverse * ((xᵀ * x) * inverse) * xᵀ := by simp only [hatMatrix, Matrix.mul_assoc]
    _ = _ := by simp only [hatMatrix, h, Matrix.mul_one]

theorem residual_from_alias {I J : Type*} [Fintype I] [Fintype J] [DecidableEq I] [DecidableEq J]
    (x : Matrix I J ℝ) (inverse : Matrix J J ℝ) (h : inverse * (xᵀ * x) = 1)
    (β : J → ℝ) (z : I → ℝ) :
    (x.mulVec β + z) - x.mulVec (ols x inverse (x.mulVec β + z)) =
      (1 - hatMatrix x inverse).mulVec z := by
  rw [ols_decomposition x inverse h, Matrix.mulVec_add, Matrix.sub_mulVec, Matrix.one_mulVec]
  have hv : x.mulVec (aliasing x inverse z) = (hatMatrix x inverse).mulVec z := by
    simp only [aliasing, ols, hatMatrix, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rw [hv]
  abel

def conditionalTrainRisk {m : ℕ} (n d r : ℕ) (u v inverse : Mat m m) (omittedEnergy : ℝ) : ℝ :=
  omittedEnergy / expandedRows n d r *
    ((expandedRows n d r : ℝ) - Matrix.trace (duplicatedNoiseGram u v r * inverse))

def conditionalTestRisk {m : ℕ} (r : ℕ) (u v inverse : Mat m m) (omittedEnergy : ℝ) : ℝ :=
  omittedEnergy * (1 + Matrix.trace (inverse * duplicatedNoiseGram u v r * inverse))

def trainRiskFromData {n d m : ℕ} (r : ℕ) (u : Mat n m) (v : Mat d m) (energy : ℝ) : ℝ :=
  conditionalTrainRisk n d r (gramOf u) (gramOf v) ((expandedGram (gramOf u) (gramOf v) r)⁻¹) energy

def testRiskFromData {n d m : ℕ} (r : ℕ) (u : Mat n m) (v : Mat d m) (energy : ℝ) : ℝ :=
  conditionalTestRisk r (gramOf u) (gramOf v) ((expandedGram (gramOf u) (gramOf v) r)⁻¹) energy

theorem trace_hat_covariance {I J : Type*} [Fintype I] [Fintype J]
    (x : Matrix I J ℝ) (inverse : Matrix J J ℝ) (cov : Matrix I I ℝ) :
    Matrix.trace (hatMatrix x inverse * cov) = Matrix.trace (xᵀ * cov * x * inverse) := by
  calc
    _ = Matrix.trace ((x * inverse) * (xᵀ * cov)) := by simp only [hatMatrix, Matrix.mul_assoc]
    _ = Matrix.trace ((xᵀ * cov) * (x * inverse)) := Matrix.trace_mul_comm _ _
    _ = _ := by simp only [Matrix.mul_assoc]

/-- The train risk is the norm expectation from the residual-projector trace. -/
theorem conditionalTrainRisk_from_trace {n d m r : ℕ}
    (u : Mat n m) (v : Mat d m) (inverse : Mat m m) (energy : ℝ) :
    energy / expandedRows n d r *
        Matrix.trace ((1 - hatMatrix (expandObserved (r := r) u v) inverse) * duplicateCov n d r) =
      conditionalTrainRisk n d r (gramOf u) (gramOf v) inverse energy := by
  rw [Matrix.sub_mul, Matrix.one_mul, Matrix.trace_sub, trace_hat_covariance, duplicateCov_trace,
    expanded_noise_gram, conditionalTrainRisk]

def aliasOperator {I J : Type*} [Fintype J] (x : Matrix I J ℝ) (inverse : Matrix J J ℝ) :
    Matrix J I ℝ := inverse * xᵀ

def aliasCovariance {I J : Type*} [Fintype I] [Fintype J] (x : Matrix I J ℝ)
    (inverse : Matrix J J ℝ) (cov : Matrix I I ℝ) : Matrix J J ℝ :=
  aliasOperator x inverse * cov * (aliasOperator x inverse)ᵀ

theorem aliasCovariance_repeated {n d m r : ℕ} (u : Mat n m) (v : Mat d m)
    (inverse : Mat m m) (h : inverseᵀ = inverse) :
    aliasCovariance (expandObserved (r := r) u v) inverse (duplicateCov n d r) =
      inverse * duplicatedNoiseGram (gramOf u) (gramOf v) r * inverse := by
  rw [← expanded_noise_gram]
  simp only [aliasCovariance, aliasOperator, Matrix.transpose_mul, Matrix.transpose_transpose,
    h, Matrix.mul_assoc]

/-- Independence and zero-mean isotropic test features remove the cross term. -/
def isotropicTestRisk (omittedEnergy aliasEnergy : ℝ) : ℝ := omittedEnergy + aliasEnergy

def populationTestLoss {m : ℕ} (omittedEnergy : ℝ) (fitError : Fin m → ℝ) : ℝ :=
  isotropicTestRisk omittedEnergy (∑ i, (fitError i) ^ 2)

theorem conditionalTestRisk_from_trace {n d m r : ℕ}
    (u : Mat n m) (v : Mat d m) (inverse : Mat m m) (h : inverseᵀ = inverse) (energy : ℝ) :
    isotropicTestRisk energy
        (energy * Matrix.trace (aliasCovariance (expandObserved (r := r) u v) inverse (duplicateCov n d r))) =
      conditionalTestRisk r (gramOf u) (gramOf v) inverse energy := by
  rw [aliasCovariance_repeated u v inverse h, isotropicTestRisk, conditionalTestRisk, mul_add, mul_one]

def secondMomentMatrix {Ω I : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (z : Ω → I → ℝ) : Matrix I I ℝ :=
  fun i j => ∫ ω, z ω i * z ω j ∂μ

def quadraticEnergy {I : Type*} [Fintype I] (a : Matrix I I ℝ) (x : I → ℝ) : ℝ :=
  ∑ i, ∑ j, a i j * (x j * x i)

/-- Appendix D's expectation of a quadratic form in terms of its second moments. -/
theorem integral_quadraticEnergy_eq_trace {Ω I : Type*} [MeasurableSpace Ω] [Fintype I]
    (μ : Measure Ω) (a : Matrix I I ℝ) (z : Ω → I → ℝ)
    (hi : ∀ i j, Integrable (fun ω => z ω i * z ω j) μ) :
    (∫ ω, quadraticEnergy a (z ω) ∂μ) = Matrix.trace (a * secondMomentMatrix μ z) := by
  have hrow (i : I) : Integrable (fun ω => ∑ j, a i j * (z ω j * z ω i)) μ :=
    integrable_finsetSum _ (fun j _ => (hi j i).const_mul (a i j))
  simp only [quadraticEnergy]
  rw [integral_finsetSum _ (fun i _ => hrow i)]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, secondMomentMatrix]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum _ (fun j _ => (hi j i).const_mul (a i j))]
  simp only [integral_const_mul]

theorem conditionalTrainRisk_of_second_moment {Ω : Type*} [MeasurableSpace Ω] {n d m r : ℕ}
    (μ : Measure Ω) (z : Ω → Rows n d r → ℝ) (u : Mat n m) (v : Mat d m)
    (inverse : Mat m m) (energy : ℝ)
    (hi : ∀ i j, Integrable (fun ω => z ω i * z ω j) μ)
    (hc : secondMomentMatrix μ z = conditionalNoiseCovariance energy) :
    (∫ ω, quadraticEnergy (1 - hatMatrix (expandObserved (r := r) u v) inverse) (z ω) ∂μ) /
        expandedRows n d r =
      conditionalTrainRisk n d r (gramOf u) (gramOf v) inverse energy := by
  rw [integral_quadraticEnergy_eq_trace μ _ z hi, hc, conditionalNoiseCovariance, Matrix.mul_smul,
    Matrix.trace_smul, smul_eq_mul, ← conditionalTrainRisk_from_trace (r := r) u v inverse energy]
  ring

end
end InternalRepetition
