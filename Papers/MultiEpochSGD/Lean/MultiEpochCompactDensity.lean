import Papers.MultiEpochSGD.Lean.MultiEpochSpectralData
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
namespace Recurrent.MultiEpoch
noncomputable section
open Real MeasureTheory Set Finset Filter
open scoped BigOperators Topology ENNReal

/-- Smooth inside its support and continuous at its endpoints. -/
def compactDensity (r x : ℝ) := 3/(4*r)*max 0 (1-(x/r)^2)
def clipped (r x : ℝ) := max (-r) (min r x)
theorem density_continuous (r : ℝ) : Continuous (compactDensity r):=by unfold compactDensity;fun_prop
theorem density_nonnegative {r : ℝ} (rp : 0<r) (x) : 0 ≤ compactDensity r x:=mul_nonneg (by positivity) (le_max_left ..)
theorem density_cap {r : ℝ} (rp : 0<r) (x) : compactDensity r x ≤ 3/(4*r):=by
  apply mul_le_of_le_one_right (by positivity);exact max_le zero_le_one (sub_le_self _ (sq_nonneg _))
theorem clipped_abs {r : ℝ} (rp : 0<r) (x) : |clipped r x| ≤ r:=abs_le.mpr ⟨le_max_left ..,max_le (by linarith) (min_le_left ..)⟩
theorem density_outside {r x : ℝ} (rp : 0<r) (o : x∉Ioc (-r) r) : compactDensity r x=0:=by
  have H:1 ≤ |x/r|:=by
    rw [abs_div,abs_of_pos rp,one_le_div rp,le_abs];by_cases h:x ≤ -r
    · exact Or.inr (by linarith)
    · exact Or.inl (le_of_not_ge (fun hx=>o ⟨lt_of_not_ge h,hx⟩))
  have V:=pow_le_pow_left₀ zero_le_one H 2
  simp only [one_pow,sq_abs] at V
  simp [compactDensity,max_eq_left (sub_nonpos.mpr V)]
theorem density_inside {r x : ℝ} (rp : 0<r) (o : x∈Icc (-r) r) : compactDensity r x=3/(4*r)*(1-(x/r)^2):=by
  have H:|x/r| ≤ 1:=by rw [abs_div,abs_of_pos rp,div_le_one rp];exact abs_le.mpr o
  have V:=pow_le_pow_left₀ (abs_nonneg _) H 2
  simp only [one_pow,sq_abs] at V;simp [compactDensity,max_eq_right (sub_nonneg.mpr V)]
theorem clipped_weight {r : ℝ} (rp : 0<r) (x : ℝ) (k : ℕ) :
    compactDensity r x*(clipped r x)^k=compactDensity r x*x^k:=by
  by_cases h:x∈Ioc (-r) r
  · rw [clipped,min_eq_right h.2,max_eq_right h.1.le]
  · rw [density_outside rp h];ring

theorem density_moment {r : ℝ} (rp : 0<r) (k : ℕ) :
    (∫ x : ℝ,compactDensity r x*x^k)=3/(4*r)*((r^(k+1)-(-r)^(k+1))/(k+1:ℕ)-
      (r^(k+2+1)-(-r)^(k+2+1))/(k+2+1:ℕ)/r^2) :=by
  have neg:-r ≤ r:=by linarith
  have zero (x : ℝ) (h : x∉Ioc (-r) r) : compactDensity r x*x^k=0:=by rw [density_outside rp h,zero_mul]
  have C (j : ℕ) : IntervalIntegrable (fun x : ℝ=>x^j) volume (-r) r:=(continuous_pow j).intervalIntegrable ..
  calc _ = ∫ x in (-r)..r,compactDensity r x*x^k :=by
             rw [intervalIntegral.integral_of_le neg];exact (setIntegral_eq_integral_of_forall_compl_eq_zero zero).symm
       _ = ∫ x in (-r)..r,3/(4*r)*(x^k-x^(k+2)/r^2) :=by
             apply intervalIntegral.integral_congr;intro x hx
             rw [uIcc_of_le neg] at hx;dsimp only;rw [density_inside rp hx,pow_add];ring
       _ = _ :=by
             rw [intervalIntegral.integral_const_mul,intervalIntegral.integral_sub (C k) ((C (k+2)).div_const _),
                 intervalIntegral.integral_div,integral_pow,integral_pow]
             push_cast;ring
theorem density_values {r : ℝ} (rp : 0<r) :
    (∫ x : ℝ,compactDensity r x)=1 ∧ (∫ x : ℝ,compactDensity r x*x)=0 ∧
    (∫ x : ℝ,compactDensity r x*x^2)=r^2/5 ∧ (∫ x : ℝ,compactDensity r x*x^4)=3*r^4/35:=by
  have A:=density_moment rp 0;have B:=density_moment rp 1;have C:=density_moment rp 2;have E:=density_moment rp 4
  simp only [pow_zero,mul_one] at A;simp only [pow_one] at B
  rw [A,B,C,E];norm_num;field_simp;ring_nf;simp

theorem density_integrable {r : ℝ} (rp : 0<r) (k : ℕ) : Integrable (fun x : ℝ=>compactDensity r x*x^k) :=by
  have cont:Continuous (fun x : ℝ=>compactDensity r x*x^k):=(density_continuous r).mul (continuous_pow k)
  apply cont.integrable_of_hasCompactSupport
  apply HasCompactSupport.intro (K:=Icc (-r) r) isCompact_Icc
  intro x hx;rw [density_outside rp (fun h=>hx ⟨h.1.le,h.2⟩),zero_mul]
end
end Recurrent.MultiEpoch
