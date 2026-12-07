import Papers.AnytimePretraining.Lean.AnytimeFiniteSpectrum
import Mathlib.Probability.Distributions.Gaussian.Multivariate
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter Finset Matrix
open scoped InnerProductSpace BigOperators NNReal ENNReal
abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)
def diagonalLaw {d : ℕ} (vals : Fin d→ℝ) : Measure (Vec d) := multivariateGaussian 0 (diagonal vals)
instance {d : ℕ} (vals : Fin d→ℝ) : IsGaussian (diagonalLaw vals) := by unfold diagonalLaw;infer_instance
theorem diagonal_center {d : ℕ} (vals : Fin d→ℝ) : Centered (diagonalLaw vals) := by
  intro u
  change (∫ x,(innerSL ℝ u) x ∂diagonalLaw vals)=0
  rw [ContinuousLinearMap.integral_comp_comm _ IsGaussian.integrable_fun_id]
  simp [diagonalLaw]
def diagonalH {d : ℕ} (vals : Fin d→ℝ) : Vec d→L[ℝ] Vec d := toEuclideanCLM (𝕜:=ℝ) (diagonal vals)
theorem diagonal_rep {d : ℕ} (vals : Fin d→ℝ) (pos : ∀ i,0 ≤ vals i) (u v : Vec d) :
    cov (diagonalLaw vals) u v=proj u (diagonalH vals v) := by
  have H:=covarianceBilin_apply (IsGaussian.memLp_two_id (μ:=diagonalLaw vals)) u v
  have ps:(diagonal vals).PosSemidef := PosSemidef.diagonal pos
  simp only [diagonalLaw,Function.id_def,integral_id_multivariateGaussian,sub_zero,covarianceBilin_multivariateGaussian ps] at H
  rw [proj,diagonalH,inner_toEuclideanCLM]
  simpa only [cov,proj,diagonalLaw] using H.symm
theorem diagonal_eigen {d : ℕ} (vals : Fin d→ℝ) (i : Fin d) :
    diagonalH vals (EuclideanSpace.basisFun (Fin d) ℝ i)=vals i • EuclideanSpace.basisFun (Fin d) ℝ i := by
  ext j
  dsimp only [diagonalH]
  rw [ofLp_toEuclideanCLM]
  by_cases h : j=i
  · subst j;simp [mulVec_diagonal]
  · simp [mulVec_diagonal,EuclideanSpace.basisFun_apply,h]
def diagonalSpectrum {d : ℕ} (vals : Fin d→ℝ) (pos : ∀ i,0 ≤ vals i) : Spectrum (diagonalLaw vals) :=
  Spectrum.ofFinite _ (EuclideanSpace.basisFun _ _) _ _ (diagonal_rep vals pos) (diagonal_eigen vals)

end
end Recurrent.Anytime.Gaussian
