import Papers.MultiEpochSGD.Lean.MultiEpochExact
import Papers.DeepCrossAttention.Lean.DCAParity
import Mathlib.Probability.Distributions.Gaussian.Multivariate
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory ProbabilityTheory
private abbrev Z:=gaussianReal 0 1
theorem gaussian_second : (∫ x : ℝ,x^2 ∂Z)=1 := by
  have H:=variance_fun_id_gaussianReal (μ:=0) (v:=1)
  rw [variance_eq_integral measurable_id'.aemeasurable] at H;simpa using H
theorem gaussian_fourth : (∫ x : ℝ,x^4 ∂Z)=3 := by
  let f:=fun x : ℝ=>(max x 0)^2*x^2
  have even : Z.map (fun x : ℝ=>-x)=Z := by simp [gaussianReal_map_neg]
  have z : (∫ x,f (-x) ∂Z)=∫ x,f x ∂Z := by
    rw [←integral_map (φ:=fun x : ℝ=>-x) (by fun_prop) (by dsimp [f];fun_prop),even]
  have i4 : Integrable (fun x : ℝ=>‖x‖^4) Z := MemLp.integrable_norm_pow' (f:=id) (memLp_id_gaussianReal' _ (by simp))
  have fi : Integrable f Z := by
    apply i4.mono' (by dsimp [f];fun_prop);filter_upwards with x
    by_cases h : 0 ≤ x
    · simp [f,max_eq_left h,Real.norm_eq_abs,abs_of_nonneg h];ring_nf;exact le_rfl
    · simp [f,max_eq_right (le_of_not_ge h)]
  have fi' : Integrable (fun x=>f (-x)) Z := by
    have H : Integrable f (Z.map (fun x : ℝ=>-x)) := by rwa [even]
    exact H.comp_measurable (by fun_prop : Measurable (fun x : ℝ=>-x))
  have q (x : ℝ) : x^4=f x+f (-x) := by
    by_cases h : 0 ≤ x
    · simp [f,max_eq_left h,max_eq_right (neg_nonpos.mpr h)];ring
    · simp [f,max_eq_right (le_of_not_ge h),max_eq_left (neg_nonneg.mpr (le_of_not_ge h))];ring
  simp_rw [q];rw [integral_add fi fi',z,show (∫ x,f x ∂Z)=3/2 from Recurrent.DCA.one_dimensional_moment];norm_num
/-- n=d=1 and moment order two. The scalar norm is the spectral norm of the 1×1 operator. -/
theorem gaussian_fluctuation (η : ℝ) :
    let A:=fun x : ℝ=>1-η*x^2
    (∫ x,‖A x-(∫ z,A z ∂Z)‖^2 ∂Z)=2*η^2 := by
  have i2 : Integrable (fun x : ℝ=>x^2) Z := by
    have H : Integrable (fun x : ℝ=>‖x‖^2) Z:=MemLp.integrable_norm_pow' (f:=id) (memLp_id_gaussianReal' _ (by simp))
    simpa [Real.norm_eq_abs] using H
  have i4 : Integrable (fun x : ℝ=>x^4) Z := by
    have H : Integrable (fun x : ℝ=>‖x‖^4) Z:=MemLp.integrable_norm_pow' (f:=id) (memLp_id_gaussianReal' _ (by simp))
    simpa [Real.norm_eq_abs,show ∀ x : ℝ,|x|^4=x^4 by intro x;rw [show (4:ℕ)=2*2 by decide,pow_mul,sq_abs,pow_mul]] using H
  dsimp only
  rw [integral_sub (integrable_const _) (i2.const_mul η),integral_const_mul,gaussian_second]
  simp only [integral_const,probReal_univ,one_smul,mul_one]
  have e (x : ℝ) : ‖1-η*x^2-(1-η)‖^2=η^2*(x^4-2*x^2+1) := by rw [Real.norm_eq_abs,sq_abs];ring
  have hdiff : Integrable (fun x : ℝ=>x^4-2*x^2) Z := i4.sub (i2.const_mul 2)
  simp_rw [e];rw [integral_const_mul,integral_add hdiff (integrable_const (1:ℝ)),
    integral_sub i4 (i2.const_mul 2),integral_const_mul,gaussian_second,gaussian_fourth];simp;ring
theorem printed_J4_gaussian (η C D : ℝ) (he : η≠0) :
    let A:=fun x : ℝ=>1-η*x^2
    (√(C*8*exp 1*D^4*log 1*η^2*1*2))^2 < ∫ x,‖A x-(∫ z,A z ∂Z)‖^2 ∂Z := by
  dsimp only
  rw [gaussian_fluctuation η];simp;positivity
/-- The bounded version in the proof also fails with log d alone: X=0,1 equiprobably. -/
theorem printed_J4_bounded (η C : ℝ) (he : η≠0) :
    let mean:=(1+(1-η))/2
    (√(C*8*exp 1*log 1*η^2*1*2))^2 < ((1-mean)^2+(1-η-mean)^2)/2 := by
  dsimp only;simp;nlinarith [sq_pos_of_ne_zero he]
end
end Recurrent.MultiEpoch
