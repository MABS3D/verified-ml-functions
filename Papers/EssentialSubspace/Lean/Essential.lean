import Papers.HRMerge.Lean.Core
import Papers.Shared.Lean.Basic
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-! ESM and the truncation and whitening formulas from the published supplement. -/

namespace EssentialSubspace
open scoped Matrix BigOperators
open MeasureTheory
noncomputable section

abbrev Mat (rows cols : ℕ) := Matrix (Fin rows) (Fin cols) ℝ

def taskMatrix {m n : ℕ} (base expert : Mat m n) : Mat m n := expert - base

def flattenedTask {m n : ℕ} (base expert : Mat m n) : Fin m × Fin n → ℝ :=
  fun i => taskMatrix base expert i.1 i.2

def mergedWeights {m n T : ℕ} (base : Mat m n) (merge : (Fin T → Mat m n) → Mat m n)
    (updates : Fin T → Mat m n) : Mat m n := base + merge updates

def activationShifts {samples m n : ℕ} (proxy : Mat samples n) (update : Mat m n) : Mat samples m :=
  proxy * updateᵀ

def centerShifts {samples m : ℕ} (shifts : Mat samples m) : Mat samples m :=
  fun s i => shifts s i - HRMerge.mean (fun t => shifts t i)

def shiftCovariance {samples m : ℕ} (shifts : Mat samples m) : Mat m m :=
  ((samples : ℝ)⁻¹) • ((centerShifts shifts)ᵀ * centerShifts shifts)

def pcaEigenpairs {m : ℕ} (covariance basis : Mat m m) (values : Fin m → ℝ) : Prop :=
  covariance * basis = basis * Matrix.diagonal values ∧
  basisᵀ * basis = 1 ∧ Antitone values

def coordinates {m n k : ℕ} (basis : Mat m k) (update : Mat m n) : Mat k n := basisᵀ * update

def reconstruct {m n k : ℕ} (basis : Mat m k) (update : Mat m n) : Mat m n :=
  basis * coordinates basis update

theorem reconstruct_full {m n : ℕ} (basis : Mat m m) (update : Mat m n)
    (h : basis * basisᵀ = 1) : reconstruct basis update = update := by
  simp [reconstruct, coordinates, ← Matrix.mul_assoc, h]

def topBasis {m k : ℕ} (basis : Mat m m) (h : k ≤ m) : Mat m k :=
  basis.submatrix id (Fin.castLE h)

def retainedRank (out tasks : ℕ) : ℕ := out / tasks

def scaledRetainedRank (out tasks numerator denominator : ℕ) : ℕ :=
  (numerator * out) / (denominator * tasks)

def frobenius {R C : Type*} [Fintype R] [Fintype C] (a : Matrix R C ℝ) : ℝ :=
  Real.sqrt (∑ i, ∑ j, (a i j) ^ 2)

def squaredEnergy {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ := ∑ i, (x i) ^ 2

private theorem squaredEnergy_eq_dot {ι : Type*} [Fintype ι] (v : ι → ℝ) :
    squaredEnergy v = v ⬝ᵥ v := by
  simp [squaredEnergy, dotProduct, pow_two]

theorem squaredEnergy_mulVec {m k : ℕ} (u : Mat m k) (h : uᵀ * u = 1) (x : Fin k → ℝ) :
    squaredEnergy (u.mulVec x) = squaredEnergy x := by
  simp only [squaredEnergy_eq_dot]
  rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose u x, Matrix.vecMul_vecMul, h,
    Matrix.vecMul_one]

/-- Supplement (18) and (19). Supply the thin SVD factors for the discarded components. -/
def svdPart {m n k : ℕ} (u : Mat m k) (σ : Fin k → ℝ) (v : Mat n k) : Mat m n :=
  u * (Matrix.diagonal σ * vᵀ)

theorem svd_residual {m n k q : ℕ} (update : Mat m n)
    (u : Mat m k) (σ : Fin k → ℝ) (v : Mat n k)
    (discardedU : Mat m q) (discardedσ : Fin q → ℝ) (discardedV : Mat n q)
    (h : update = svdPart u σ v + svdPart discardedU discardedσ discardedV) :
    update - svdPart u σ v = svdPart discardedU discardedσ discardedV := by
  rw [h, add_sub_cancel_left]

theorem svd_activation {m n k : ℕ} (u : Mat m k) (σ : Fin k → ℝ) (v : Mat n k)
    (x : Fin n → ℝ) :
    (svdPart u σ v).mulVec x = u.mulVec (fun i => σ i * (vᵀ.mulVec x) i) := by
  rw [svdPart, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
  congr 1
  funext i
  simp [Matrix.mulVec, dotProduct, Matrix.diagonal_apply]

theorem svd_pointwise_error {m n k : ℕ} (u : Mat m k) (h : uᵀ * u = 1)
    (σ : Fin k → ℝ) (v : Mat n k) (x : Fin n → ℝ) :
    squaredEnergy ((svdPart u σ v).mulVec x) = ∑ i, (σ i) ^ 2 * ((vᵀ.mulVec x) i) ^ 2 := by
  rw [svd_activation, squaredEnergy_mulVec u h]
  exact Finset.sum_congr rfl fun i _ => mul_pow _ _ _

/-- Equation (4) and supplement (20)–(22), over a general input law. -/
theorem svd_expected_error {m n k : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (u : Mat m k) (h : uᵀ * u = 1) (σ : Fin k → ℝ) (v : Mat n k) (x : Ω → Fin n → ℝ)
    (hi : ∀ i, Integrable (fun ω => ((vᵀ.mulVec (x ω)) i) ^ 2) μ) :
    (∫ ω, squaredEnergy ((svdPart u σ v).mulVec (x ω)) ∂μ) =
      ∑ i, (σ i) ^ 2 * (∫ ω, ((vᵀ.mulVec (x ω)) i) ^ 2 ∂μ) := by
  simp_rw [svd_pointwise_error u h]
  rw [integral_finsetSum _ (fun i _ => (hi i).const_mul ((σ i) ^ 2))]
  simp only [integral_const_mul]

def residualProjector {m k : ℕ} (basis : Mat m k) : Mat m m := 1 - basis * basisᵀ

theorem esd_residual {m n k : ℕ} (basis : Mat m k) (update : Mat m n) :
    update - reconstruct basis update = residualProjector basis * update := by
  simp [reconstruct, coordinates, residualProjector, Matrix.sub_mul, Matrix.mul_assoc]

theorem residualProjector_eq {m k q : ℕ} (retained : Mat m k) (discarded : Mat m q)
    (h : retained * retainedᵀ + discarded * discardedᵀ = 1) :
    residualProjector retained = discarded * discardedᵀ := by
  unfold residualProjector
  rw [← h, add_sub_cancel_left]

theorem esd_pointwise_error {m n k q : ℕ} (retained : Mat m k) (discarded : Mat m q)
    (h : retained * retainedᵀ + discarded * discardedᵀ = 1) (horth : discardedᵀ * discarded = 1)
    (update : Mat m n) (x : Fin n → ℝ) :
    squaredEnergy ((update - reconstruct retained update).mulVec x) =
      ∑ i, ((discardedᵀ.mulVec (update.mulVec x)) i) ^ 2 := by
  rw [esd_residual, residualProjector_eq retained discarded h, Matrix.mul_assoc,
    ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, squaredEnergy_mulVec discarded horth]
  rfl

/-- Supplement (23)–(26) gives the discarded second moments before centering. -/
theorem esd_expected_second_moments {m n k q : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (retained : Mat m k) (discarded : Mat m q)
    (h : retained * retainedᵀ + discarded * discardedᵀ = 1) (horth : discardedᵀ * discarded = 1)
    (update : Mat m n) (x : Ω → Fin n → ℝ)
    (hi : ∀ i, Integrable (fun ω => ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2) μ) :
    (∫ ω, squaredEnergy ((update - reconstruct retained update).mulVec (x ω)) ∂μ) =
      ∑ i, ∫ ω, ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2 ∂μ := by
  simp_rw [esd_pointwise_error retained discarded h horth]
  exact integral_finsetSum _ (fun i _ => hi i)

/-- Equation (8) and supplement (27)–(28). A covariance eigenvalue plus the
squared mean equals the corresponding second moment. -/
theorem esd_expected_error_with_mean {m n k q : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (retained : Mat m k) (discarded : Mat m q)
    (h : retained * retainedᵀ + discarded * discardedᵀ = 1) (horth : discardedᵀ * discarded = 1)
    (update : Mat m n) (x : Ω → Fin n → ℝ) (eigenvalues : Fin q → ℝ)
    (hi : ∀ i, Integrable (fun ω => ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2) μ)
    (he : ∀ i, eigenvalues i =
      (∫ ω, ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2 ∂μ) -
      (∫ ω, (discardedᵀ.mulVec (update.mulVec (x ω))) i ∂μ) ^ 2) :
    (∫ ω, squaredEnergy ((update - reconstruct retained update).mulVec (x ω)) ∂μ) =
      ∑ i, (eigenvalues i + (∫ ω, (discardedᵀ.mulVec (update.mulVec (x ω))) i ∂μ) ^ 2) := by
  rw [esd_expected_second_moments μ retained discarded h horth update x hi]
  exact Finset.sum_congr rfl fun i _ => by rw [he, sub_add_cancel]

theorem centeredEigensum {q : ℕ} (moments eigenvalues means : Fin q → ℝ)
    (he : ∀ i, eigenvalues i = moments i - (means i) ^ 2) (hc : ∀ i, means i = 0) :
    ∑ i, moments i = ∑ i, eigenvalues i := by
  exact Finset.sum_congr rfl fun i _ => by simp [he, hc]

theorem esd_expected_error_centered {m n k q : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (retained : Mat m k) (discarded : Mat m q)
    (h : retained * retainedᵀ + discarded * discardedᵀ = 1) (horth : discardedᵀ * discarded = 1)
    (update : Mat m n) (x : Ω → Fin n → ℝ) (eigenvalues : Fin q → ℝ)
    (hi : ∀ i, Integrable (fun ω => ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2) μ)
    (hc : ∀ i, (∫ ω, (discardedᵀ.mulVec (update.mulVec (x ω))) i ∂μ) = 0)
    (he : ∀ i, eigenvalues i = (∫ ω, ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2 ∂μ)) :
    (∫ ω, squaredEnergy ((update - reconstruct retained update).mulVec (x ω)) ∂μ) =
      ∑ i, eigenvalues i := by
  have hv (i : Fin q) : eigenvalues i =
      (∫ ω, ((discardedᵀ.mulVec (update.mulVec (x ω))) i) ^ 2 ∂μ) -
        (∫ ω, (discardedᵀ.mulVec (update.mulVec (x ω))) i ∂μ) ^ 2 := by
    simpa only [hc i, pow_two, zero_mul, sub_zero] using he i
  rw [esd_expected_error_with_mean μ retained discarded h horth update x eigenvalues hi hv]
  simp only [hc, pow_two, zero_mul, add_zero]

def concatenateBasis {m k T : ℕ} (basis : Fin T → Mat m k) :
    Matrix (Fin m) (Fin T × Fin k) ℝ := fun i tk => basis tk.1 i tk.2

def concatenateCoordinates {n k T : ℕ} (coords : Fin T → Mat k n) :
    Matrix (Fin T × Fin k) (Fin n) ℝ := fun tk j => coords tk.1 tk.2 j

theorem concatenate_product {m n k T : ℕ} (basis : Fin T → Mat m k)
    (coords : Fin T → Mat k n) :
    concatenateBasis basis * concatenateCoordinates coords = ∑ t, basis t * coords t := by
  ext i j
  simp only [Matrix.sum_apply, Matrix.mul_apply, concatenateBasis, concatenateCoordinates,
    Fintype.sum_prod_type]

def weightBasis {R C : Type*} (basis : Matrix R C ℝ) (weight : C → ℝ) : Matrix R C ℝ :=
  fun i j => basis i j * weight j

def weightCoordinates {R C : Type*} (coords : Matrix R C ℝ) (weight : R → ℝ) : Matrix R C ℝ :=
  fun i j => weight i * coords i j

def polarFactor {R C K : Type*} [Fintype K] (u : Matrix R K ℝ) (v : Matrix C K ℝ) :
    Matrix R C ℝ := u * vᵀ

def mergedUpdate {R C I K Q : Type*} [Fintype K] [Fintype Q] [Fintype I]
    (up : Matrix R K ℝ) (vp : Matrix I K ℝ) (ua : Matrix I Q ℝ) (va : Matrix C Q ℝ) :
    Matrix R C ℝ := polarFactor up vp * polarFactor ua va

theorem gram_svd {m k : ℕ} (u : Mat m k) (σ v : Mat k k) (hu : uᵀ * u = 1) :
    (u * σ * vᵀ)ᵀ * (u * σ * vᵀ) = v * (σᵀ * σ) * vᵀ := by
  calc
    _ = v * σᵀ * (uᵀ * u) * σ * vᵀ := by
      simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = _ := by simp only [hu, Matrix.mul_one, Matrix.mul_assoc]

def inverseGramRoot {k : ℕ} (v : Mat k k) (σ : Fin k → ℝ) : Mat k k :=
  v * Matrix.diagonal (fun i => (σ i)⁻¹) * vᵀ

theorem whitening_eq_polar {m k : ℕ} (u : Mat m k) (σ : Fin k → ℝ) (v : Mat k k)
    (hv : vᵀ * v = 1) (hs : ∀ i, σ i ≠ 0) :
    (u * Matrix.diagonal σ * vᵀ) * inverseGramRoot v σ = polarFactor u v := by
  have hdiag : Matrix.diagonal σ * Matrix.diagonal (fun i => (σ i)⁻¹) = 1 := by
    rw [Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases h : i = j
    · subst j
      simp [hs i]
    · simp [Matrix.diagonal_apply_ne _ h, Matrix.one_apply_ne h]
  calc
    _ = u * Matrix.diagonal σ * (vᵀ * v) * Matrix.diagonal (fun i => (σ i)⁻¹) * vᵀ := by
      simp only [inverseGramRoot, Matrix.mul_assoc]
    _ = polarFactor u v := by
      rw [hv, Matrix.mul_one, Matrix.mul_assoc u, hdiag, Matrix.mul_one]
      rfl

def polarized (norm meanNorm : ℝ) : ℝ := (norm / meanNorm) ^ 2

def polarizedExponent (norm meanNorm exponent : ℝ) : ℝ := (norm / meanNorm) ^ exponent

def taskScale {n k T : ℕ} (a : Fin T → Mat k n) (t : Fin T) : ℝ :=
  polarized (frobenius (a t)) (HRMerge.mean (fun i => frobenius (a i)))

def dimensionScale {I : Type*} [Fintype I] {n : ℕ} (a : Matrix I (Fin n) ℝ) (j : Fin n) : ℝ :=
  let columnNorm := fun d => Real.sqrt (squaredEnergy (fun i => a i d))
  polarized (columnNorm j) (HRMerge.mean columnNorm)

def layerScale {L : Type*} [DecidableEq L] (sameType : Finset L) (norms : L → ℝ) (ℓ : L) : ℝ :=
  polarized (norms ℓ) ((∑ j ∈ sameType, norms j) / sameType.card)

def polarizedCoordinates {n k T : ℕ} (a : Fin T → Mat k n) :
    Matrix (Fin T × Fin k) (Fin n) ℝ :=
  let cat := concatenateCoordinates (fun t => taskScale a t • a t)
  fun i j => dimensionScale cat j * cat i j

def dimensionThenTaskCoordinates {n k T : ℕ} (a : Fin T → Mat k n) :
    Matrix (Fin T × Fin k) (Fin n) ℝ :=
  let scaled : Fin T → Mat k n := fun t i j =>
    dimensionScale (concatenateCoordinates a) j * a t i j
  concatenateCoordinates (fun t => taskScale scaled t • scaled t)

def finalLayer {m n : ℕ} (base update : Mat m n) (α β : ℝ) : Mat m n :=
  base + (α * β) • update

def alphaSearchInterval : Set ℝ := Set.Icc 0 2

def selectGlobalScale (score : ℝ → ℝ) (queried : List ℝ) : Option ℝ := by
  classical
  exact HRMerge.selectBaseScale score (queried.filter (fun α => decide (α ∈ alphaSearchInterval)))

def averageNonmatrix {T W : Type*} [Fintype T] [AddCommGroup W] [Module ℝ W] (x : T → W) : W :=
  ((Fintype.card T : ℝ)⁻¹) • ∑ t, x t

def retainedEnergy {k : ℕ} (energy : Fin k → ℝ) (keep : ℕ) : ℝ :=
  (∑ i ∈ Finset.univ.filter (fun i : Fin k => (i : ℕ) < keep), energy i) / ∑ i, energy i

def svdEnergyRetention {k : ℕ} (σ : Fin k → ℝ) (keep : ℕ) : ℝ :=
  retainedEnergy (fun i => (σ i) ^ 2) keep

def esdEnergyRetention {k : ℕ} (eigenvalues : Fin k → ℝ) (keep : ℕ) : ℝ :=
  retainedEnergy eigenvalues keep

end
end EssentialSubspace
