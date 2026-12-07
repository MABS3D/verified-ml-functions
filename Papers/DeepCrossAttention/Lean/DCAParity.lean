import Papers.Shared.Lean.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Integral.Gamma

/-! Independent check of Heddes et al., arXiv:2502.06785v2, Appendix B.
The identity (B.6) is false. No assumption on Gaussian moments is added. -/
namespace Recurrent.DCA
noncomputable section
open Real Set MeasureTheory ProbabilityTheory

private theorem scale_half :
    (1/2:ℝ)^(-(4+1:ℝ)/2) = 4 * √2 := by
  rw [show -(4+1:ℝ)/2 = -(2 + 1/2:ℝ) by ring, one_div (2:ℝ),
    Real.inv_rpow (by norm_num : (0:ℝ) ≤ 2), Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2),
    inv_inv, Real.rpow_add (by norm_num : (0:ℝ) < 2)]
  rw [← one_div (2:ℝ), ← Real.sqrt_eq_rpow]
  norm_num

private theorem gamma_five_halves :
    Gamma ((4+1:ℝ)/2) = (3/2)*(1/2)*√π := by
  rw [show (4+1:ℝ)/2 = (1/2+1)+1 by ring,
    Gamma_add_one (by norm_num : (1/2+1:ℝ) ≠ 0),
    Gamma_add_one (by norm_num : (1/2:ℝ) ≠ 0), Gamma_one_half_eq]
  ring

theorem one_dimensional_moment :
    (∫ x : ℝ, (max x 0)^2 * x^2 ∂gaussianReal 0 1) = 3/2 := by
  rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1:NNReal) ≠ 0)]
  have hid : (fun x : ℝ => gaussianPDFReal 0 1 x • ((max x 0)^2*x^2)) =
      (Ioi (0:ℝ)).indicator (fun x : ℝ => (√(2*π))⁻¹ *
        (x^4 * exp (-(1/2:ℝ)*x^2))) := by
    funext x
    by_cases h : 0 < x
    · simp [Set.indicator_of_mem, Set.mem_Ioi.mpr h, max_eq_left h.le,
        gaussianPDFReal, smul_eq_mul, show -(x^2)/2 = -(1/2:ℝ)*x^2 by ring]
      ring
    · simp [Set.indicator_of_notMem, show x ∉ Ioi (0:ℝ) from h, max_eq_right (le_of_not_gt h)]
  rw [hid, integral_indicator measurableSet_Ioi, integral_const_mul]
  have hi := integral_rpow_mul_exp_neg_mul_rpow (p:=2) (q:=4) (b:=1/2)
    (by norm_num) (by norm_num) (by norm_num)
  rw [scale_half, gamma_five_halves] at hi
  norm_cast at hi
  rw [hi, Real.sqrt_mul (by norm_num)]
  field_simp [Real.sqrt_ne_zero'.mpr Real.pi_pos, Real.sqrt_ne_zero'.mpr (by norm_num : (0:ℝ) < 2)]
  ring

/-- Literal right-hand side of (B.6), specialised to w=1 and d=1. -/
theorem published_B6_counterexample :
    (∫ x : ℝ, (max x 0)^2 * x^2 ∂gaussianReal 0 1) ≠ (1+1)/2 := by
  rw [one_dimensional_moment]
  norm_num

theorem appendix_summands (d normSq : ℝ) :
    normSq * (3/2 + (d-1)/2) = normSq*((d+2)/2) := by ring
end
end Recurrent.DCA
