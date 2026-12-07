import Papers.AnytimePretraining.Lean.AnytimeGaussianStep
import Mathlib.Analysis.InnerProductSpace.l2Space
import Mathlib.MeasureTheory.Integral.DominatedConvergence
namespace Recurrent.Anytime.Gaussian
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter
open scoped InnerProductSpace BigOperators NNReal ENNReal
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [MeasurableSpace E]
/-- The diagonalization of the covariance in the paper. These assumptions
characterize a covariance operator and its eigenbasis, without specifying fourth moments. -/
structure Spectrum (P : Measure E) where
  basis : ℕ→E
  H : E →L[ℝ] E
  lam : ℕ→ℝ
  represent : ∀ u v,cov P u v=proj u (H v)
  eigen : ∀ i,H (basis i)=lam i • basis i
  norm_or_null : ∀ i,‖basis i‖=1 ∨ lam i=0
  expansion : ∀ u v,HasSum (fun i=>proj u (basis i)*proj (basis i) v) (proj u v)

namespace Spectrum
variable {P : Measure E} (D : Spectrum P)
theorem axis (w : E) (i : ℕ) : cov P w (D.basis i)=D.lam i*proj (D.basis i) w := by
  rw [D.represent,D.eigen];simp [proj,inner_smul_right,real_inner_comm w (D.basis i)]
theorem diag (i : ℕ) : cov P (D.basis i) (D.basis i)=D.lam i := by
  rw [D.axis]
  rcases D.norm_or_null i with h|h
  · simp [proj,h]
  · simp [h]
theorem nonneg (i : ℕ) : 0 ≤ D.lam i := by
  rw [←D.diag];exact integral_nonneg fun x=>mul_self_nonneg _
theorem spec_sum (w : E) : HasSum (fun i=>D.lam i*(proj (D.basis i) w)^2) (cov P w w) := by
  rw [D.represent]
  have h:=D.expansion w (D.H w)
  have term (i : ℕ) : ⟪w,D.basis i⟫_ℝ*⟪D.basis i,D.H w⟫_ℝ=D.lam i*(proj (D.basis i) w)^2 := by
    have B : cov P (D.basis i) w=cov P w (D.basis i) := by unfold cov;simp only [mul_comm]
    change proj w (D.basis i)*proj (D.basis i) (D.H w)=_
    rw [←D.represent,B,D.axis,show proj w (D.basis i)=proj (D.basis i) w from real_inner_comm ..];ring
  change HasSum (fun i=>⟪w,D.basis i⟫_ℝ*⟪D.basis i,D.H w⟫_ℝ) _ at h
  simpa only [term] using h

/-- Tonelli for nonnegative real summands with summable integrals.
The zero integral case is handled even when a variance or the initial error vanishes. -/
theorem sum_expectation {Ω : Type*} [MeasurableSpace Ω] (R : Measure Ω)
    (F : ℕ→Ω→ℝ) (pos : ∀ i x,0 ≤ F i x) (hi : ∀ i,Integrable (F i) R)
    (hs : Summable (fun i=>∫ x,F i x ∂R)) :
    Integrable (fun x=>∑' i,F i x) R ∧
    (∫ x,∑' i,F i x ∂R)=∑' i,∫ x,F i x ∂R := by
  have hn : Summable (fun i=>∫ x,‖F i x‖ ∂R) := by simpa only [Real.norm_of_nonneg (pos _ _)] using hs
  have eq:=(integral_tsum_of_summable_integral_norm hi hn).symm
  refine ⟨?_,eq⟩
  by_cases z : (∑' i,∫ x,F i x ∂R)=0
  · have Z (i) : (∫ x,F i x ∂R)=0 := by
      have U:=hs.sum_le_tsum ({i}:Finset ℕ) (fun j _=>integral_nonneg (pos j))
      simp only [Finset.sum_singleton,z] at U
      exact le_antisymm U (integral_nonneg (pos i))
    have ae : ∀ᵐ x ∂R,∀ i,F i x=0 := ae_all_iff.mpr (fun i=>(integral_eq_zero_iff_of_nonneg (pos i) (hi i)).mp (Z i))
    apply (integrable_zero Ω ℝ R).congr
    filter_upwards [ae] with x hx;simp [hx]
  · exact Integrable.of_integral_ne_zero (eq.trans_ne z)

theorem expected_energy {Ω : Type*} [MeasurableSpace Ω] (R : Measure Ω) (W : Ω→E)
    (hi : ∀ i,Integrable (fun x=>(proj (D.basis i) (W x))^2) R)
    (hs : Summable (fun i=>D.lam i*(∫ x,(proj (D.basis i) (W x))^2 ∂R))) :
    Integrable (fun x=>cov P (W x) (W x)) R ∧
    (∫ x,cov P (W x) (W x) ∂R)=energyInf D.lam (fun i=>∫ x,(proj (D.basis i) (W x))^2 ∂R) := by
  have hs' : Summable (fun i=>∫ x,D.lam i*(proj (D.basis i) (W x))^2 ∂R):=by simpa only [integral_const_mul] using hs
  have H:=sum_expectation R (fun i x=>D.lam i*(proj (D.basis i) (W x))^2)
    (fun i _=>mul_nonneg (D.nonneg _) (sq_nonneg _)) (fun i=>(hi i).const_mul _) hs'
  simpa only [(D.spec_sum _).tsum_eq,energyInf,integral_const_mul] using H

end Spectrum
end
end Recurrent.Anytime.Gaussian
