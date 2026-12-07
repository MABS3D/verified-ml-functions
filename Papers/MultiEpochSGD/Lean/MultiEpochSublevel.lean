import Papers.MultiEpochSGD.Lean.MultiEpochOptimalRisk
import Mathlib.Analysis.InnerProductSpace.Basic
namespace Recurrent.MultiEpoch
noncomputable section
open Real
open scoped InnerProductSpace
/-- Correct sublevel radius obtained directly from the strong convexity quadratic form. -/
theorem sublevel_radius {μ D r R A B : ℝ} (hm : 0<μ) (hD : 0 ≤ D) (hr : 0 ≤ r) (hR : 0 ≤ R)
    (low : μ*r^2/2 ≤ A) (level : A ≤ B) (high : B ≤ D^2*R^2/2) :
    r ≤ D/√μ*R := by
  have sm:=Real.sqrt_pos.mpr hm
  have sq:=Real.sq_sqrt hm.le
  have e : (√μ*r)^2 ≤ (D*R)^2 := by rw [mul_pow,mul_pow,sq];linarith
  have z:= (sq_le_sq₀ (mul_nonneg sm.le hr) (mul_nonneg hD hR)).mp e
  rw [div_mul_eq_mul_div,le_div_iff₀ sm];linarith

theorem corrected_K4 {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {w hat truth x : E} {ξ D μ A B : ℝ} (hμ : 0<μ) (hD : 0 ≤ D) (hx : ‖x‖ ≤ D)
    (low : μ*‖w-hat‖^2/2 ≤ A) (level : A ≤ B) (high : B ≤ D^2*‖hat‖^2/2) :
    ‖(⟪w-truth,x⟫_ℝ-ξ) • x‖ ≤ D*|ξ|+D^2*(‖hat-truth‖+D/√μ*‖hat‖) := by
  have R:=sublevel_radius hμ hD (norm_nonneg _) (norm_nonneg _) low level high
  have W:‖w-truth‖ ≤ ‖hat-truth‖+D/√μ*‖hat‖ := by
    have H:=dist_triangle w hat truth;simp only [dist_eq_norm] at H;linarith
  have I:=abs_real_inner_le_norm (w-truth) x
  have A1:=abs_sub (⟪w-truth,x⟫_ℝ) ξ
  rw [norm_smul,Real.norm_eq_abs]
  calc
    _ ≤ (‖w-truth‖*D+|ξ|)*D := mul_le_mul (by linarith [mul_le_mul_of_nonneg_left hx (norm_nonneg (w-truth))]) hx (norm_nonneg _) (by positivity)
    _ ≤ _ := by nlinarith only [mul_le_mul_of_nonneg_right W (sq_nonneg D)]

/-- Ordinary least squares on x=1, y=1+ξ, w0=0. Even the gradient at the initial
point exceeds printed (40) throughout a nontrivial interval of label noise. -/
theorem printed_K4 {ξ : ℝ} (hξ : |ξ| ≤ 1/100) :
    (1:ℝ)*|ξ|+1^2*(|(1+ξ)-1|+√(1^2/(2*1))*|1+ξ|) < |0-(1+ξ)| := by
  have H:=abs_le.mp hξ
  have q:√((1:ℝ)/2)<3/4 := by
    have z:=Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 1/2)
    nlinarith [Real.sqrt_nonneg ((1:ℝ)/2)]
  have xp : 0<1+ξ := by linarith
  simp only [one_pow,one_mul,mul_one,add_sub_cancel_left,zero_sub,abs_neg,abs_of_pos xp]
  nlinarith [mul_lt_mul_of_pos_right q xp]
end
end Recurrent.MultiEpoch
