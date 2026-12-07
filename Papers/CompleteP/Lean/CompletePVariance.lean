import Papers.CompleteP.Lean.CompletePTheory
import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
/-! CompleteP (v4), Appendix C.1, equations (9)–(11).
The premise is the scalar infinite-width moment recursion (10). The large-depth
limit is derived here, including degenerate initialization cases. -/
namespace Recurrent.CompleteP
open Filter
open scoped Topology
noncomputable section

private theorem scale_eventually (s a : ℝ) :
 (fun n : ℕ => (n:ℝ)*(s^2*(n:ℝ)^(-2*a)/2)) =ᶠ[atTop]
 (fun n : ℕ => (s^2/2)*(n:ℝ)^(1-2*a)) := by
 filter_upwards [eventually_gt_atTop (0:ℕ)] with n hn
 have hp : (0:ℝ)<n := by exact_mod_cast hn
 rw [show (1-2*a)=1+(-2*a) by ring,Real.rpow_add hp, Real.rpow_one]
 ring

theorem reluVariance_above (h s a : ℝ) (ha : 1/2<a) :
 Tendsto (fun n : ℕ => reluVariance h s n a n) atTop (𝓝 h) := by
 have hs := (tendsto_rpow_neg_atTop (by linarith : 0<2*a-1)).comp
   (tendsto_natCast_atTop_atTop (R := ℝ))
 have hs' : Tendsto (fun n : ℕ => (s^2/2)*(n:ℝ)^(1-2*a)) atTop (𝓝 0) := by
   simpa [Function.comp_def, neg_sub] using hs.const_mul (s^2/2)
 have hl := Real.tendsto_one_add_pow_exp_of_tendsto
   (hs'.congr' (scale_eventually s a).symm)
 simpa [reluVariance] using hl.const_mul h

theorem reluVariance_critical (h s : ℝ) :
 Tendsto (fun n : ℕ => reluVariance h s n (1/2) n) atTop (𝓝 (h*Real.exp (s^2/2))) := by
 have e := scale_eventually s (1/2)
 have he : Tendsto (fun n : ℕ => (n:ℝ)*(s^2*(n:ℝ)^(-2*(1/2:ℝ))/2)) atTop (𝓝 (s^2/2)) := by
   refine Filter.Tendsto.congr' e.symm ?_
   norm_num
 exact (Real.tendsto_one_add_pow_exp_of_tendsto he).const_mul h

theorem reluVariance_below (h s a : ℝ) (hh : 0<h) (hs : s≠0) (ha : a<1/2) :
 Tendsto (fun n : ℕ => reluVariance h s n a n) atTop atTop := by
 have hp : 0<s^2/2 := by positivity
 have hx := (tendsto_rpow_atTop (by linarith : 0<1-2*a)).comp (tendsto_natCast_atTop_atTop (R:=ℝ))
 have hscale : Tendsto (fun n : ℕ => (n:ℝ)*(s^2*(n:ℝ)^(-2*a)/2)) atTop atTop :=
   (hx.const_mul_atTop hp).congr' (scale_eventually s a).symm
 apply Tendsto.const_mul_atTop hh
 apply tendsto_atTop_mono _ hscale
 intro n
 have hz : 0 ≤ s^2*(n:ℝ)^(-2*a)/2 := by positivity
 linarith [one_add_mul_le_pow (by linarith : -2 ≤ s^2*(n:ℝ)^(-2*a)/2) n]

theorem reluVariance_zero_scale (h a : ℝ) (n : ℕ) : reluVariance h 0 n a n=h := by simp [reluVariance]
theorem reluVariance_zero_initial (s a : ℝ) (n : ℕ) : reluVariance 0 s n a n=0 := by simp [reluVariance]

end
end Recurrent.CompleteP
