import Papers.ReasoningScaling.Lean.ReasonScaling
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
namespace Recurrent.ReasonScaling
noncomputable section
open scoped BigOperators
def logCurve (lo hi mid g x : ℝ) :=
 lo+(hi-lo)/(1+Real.exp ((mid-x)*(g*Real.log 10)))
def decadeSlope (lo hi g y : ℝ) := g*Real.log 10*(y-lo)*(hi-y)/(hi-lo)

theorem logCurve_eq_physical (lo hi cm c g : ℝ) (hm : 0<cm) (hc : 0<c) :
 logCurve lo hi (Real.log cm/Real.log 10) g (Real.log c/Real.log 10) =
 lo+(hi-lo)/(1+(cm/c)^g) := by
 have l10 : Real.log 10 ≠ 0 := (Real.log_pos (by norm_num)).ne'
 rw [Real.rpow_def_of_pos (div_pos hm hc),Real.log_div hm.ne' hc.ne']
 unfold logCurve
 congr 3
 field_simp [l10]

theorem logCurve_derivative (lo hi mid g x : ℝ) (hd : hi≠lo) :
 HasDerivAt (logCurve lo hi mid g) (decadeSlope lo hi g (logCurve lo hi mid g x)) x := by
 let k:=g*Real.log 10
 let z:=Real.exp ((mid-x)*k)
 have hz : 0<z := Real.exp_pos _
 have d0:=(((hasDerivAt_id x).const_sub mid).mul_const k).exp
 have d1:=((hasDerivAt_const x (hi-lo)).div (d0.const_add 1) (by change 1+z≠0;positivity)).const_add lo
 suffices he : decadeSlope lo hi g (logCurve lo hi mid g x)=(0*(1+z)-(hi-lo)*(z*(-1*k)))/(1+z)^2 by
  rw [he];exact d1
 change k*((lo+(hi-lo)/(1+z))-lo)*(hi-(lo+(hi-lo)/(1+z)))/(hi-lo) = _
 field_simp [sub_ne_zero.mpr hd,show 1+z≠0 by positivity]
 ring

/-- Least-squares slope after within-group centering: every perturbation adds a nonnegative square. -/
theorem centered_minimizes {n : ℕ} (x y : Vec n) (b t : ℝ)
 (h : ∑ i,x i*(y i-b*x i)=0) :
 (∑ i,(y i-b*x i)^2) ≤ ∑ i,(y i-(b+t)*x i)^2 := by
 have he i : (y i-(b+t)*x i)^2=(y i-b*x i)^2-2*t*(x i*(y i-b*x i))+t^2*(x i)^2 := by ring
 simp only [he,Finset.sum_add_distrib,Finset.sum_sub_distrib,←Finset.mul_sum,h,mul_zero,sub_zero]
 exact le_add_of_nonneg_right (mul_nonneg (sq_nonneg t) (Finset.sum_nonneg fun i _=>sq_nonneg _))
end
end Recurrent.ReasonScaling
