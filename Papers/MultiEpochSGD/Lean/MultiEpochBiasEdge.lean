import Papers.MultiEpochSGD.Lean.MultiEpochNoiseless
import Mathlib.Analysis.Complex.ExponentialBounds
namespace Recurrent.MultiEpoch
noncomputable section
open Real Filter Asymptotics
open scoped Asymptotics Topology

/-- This bias is independent of the label-noise variance. The feature is an IID zero
or one and eta=1 is an endpoint of the allowed interval. -/
def bernBiasGap (n : ℕ) := noiselessOpt 1 n-biasEach (1/2) (-1) 1 1 n

theorem bern_bias_gap_value (n : ℕ) :
    bernBiasGap n=(1/4:ℝ)*(1/2:ℝ)^n*(1-(1/2:ℝ)^n) := by
  rw [bernBiasGap,noiseless_at_one one_ne_zero];unfold biasEach
  norm_num only [one_mul,one_sub_div,one_pow,neg_one_sq]
  have e : (1:ℝ)-1/2=1/2:=by norm_num
  have num : 2*1*n=n+n:=by omega
  rw [num,pow_add];ring

/-- The printed K=1 estimate G.3 cannot cover the full globally admissible eta interval.
This refutes extrapolation to fixed eta=1, not the shrinking-step regime in G.1. -/
theorem bern_bias_not_G3 : ¬ ((fun n : ℕ=>bernBiasGap n) =O[atTop]
    fun n=>(n:ℝ)*exp (-(n:ℝ))) := by
  let f:=fun n : ℕ=>(1/2:ℝ)^n
  have lower : f =O[atTop] (fun n=>bernBiasGap n) := by
    refine isBigO_iff.mpr ⟨8,(eventually_ge_atTop 1).mono (fun n hn=>?_)⟩
    have le : f n ≤ 1/2:=by
      simpa only [pow_one] using pow_le_pow_of_le_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num : (1/2:ℝ) ≤ 1) hn
    have pos:0 ≤ f n:=by dsimp [f];positivity
    have gap:0 ≤ bernBiasGap n:=by rw [bern_bias_gap_value];change 0 ≤ (1/4:ℝ)*f n*(1-f n);exact mul_nonneg (mul_nonneg (by norm_num) pos) (by linarith only [le])
    rw [Real.norm_eq_abs,abs_of_nonneg pos,Real.norm_eq_abs,abs_of_nonneg gap,bern_bias_gap_value]
    change f n ≤ 8*((1/4:ℝ)*f n*(1-f n))
    nlinarith only [mul_nonneg pos (sub_nonneg.mpr le)]
  have lt': ‖exp (-1)‖<(1/2:ℝ):=by
    rw [Real.norm_eq_abs,abs_of_pos (exp_pos _),exp_neg,←one_div]
    exact one_div_lt_one_div_of_lt (by norm_num) exp_one_gt_two
  have small := isLittleO_pow_const_mul_const_pow_const_pow_of_norm_lt 1 lt'
  have eq (n : ℕ) : (exp (-1))^n=exp (-(n:ℝ)) := by rw [←exp_nat_mul];congr 1;ring
  have fast : (fun n : ℕ=>(n:ℝ)*exp (-(n:ℝ))) =o[atTop] f := by simpa only [pow_one,eq] using small
  intro H
  exact (lower.trans H).not_isLittleO (Eventually.frequently (Eventually.of_forall (fun n=>show f n≠0 by dsimp [f];positivity))) fast
end
end Recurrent.MultiEpoch
