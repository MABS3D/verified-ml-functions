import Papers.MultiEpochSGD.Lean.MultiEpochStrongScaling
import Papers.MultiEpochSGD.Lean.MultiEpochInverseLog
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics

theorem small_log_transfer (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (h : Tendsto (fun n : ℕ=>(K n:ℝ)/log (n:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n=>(K n:ℝ)/log (rounds K n)) atTop (𝓝 0) := by
  apply squeeze_zero' _ _ h
  · filter_upwards [(rounds_grow K hk).eventually_ge_atTop 1] with n H;exact div_nonneg (Nat.cast_nonneg _) (log_nonneg H)
  · filter_upwards [hk,eventually_gt_atTop 1] with n hK hn
    have nr:1<(n:ℝ):=by exact_mod_cast hn
    have nT:(n:ℝ) ≤ rounds K n:=le_mul_of_one_le_left (Nat.cast_nonneg n) (by exact_mod_cast hK)
    exact div_le_div_of_nonneg_left (Nat.cast_nonneg _) (log_pos nr) (log_le_log (zero_lt_one.trans nr) nT)

theorem large_log_transfer (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) (h : Tendsto (fun n : ℕ=>log (n:ℝ)/(K n:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n=>log (rounds K n)/(K n:ℝ)) atTop (𝓝 0) := by
  have lg:=tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  have inv:Tendsto (fun n=>1/(K n:ℝ)) atTop (𝓝 0):=by
    apply squeeze_zero' (Eventually.of_forall fun _=>by positivity) _ h
    filter_upwards [lg.eventually_ge_atTop 1] with n l;exact div_le_div_of_nonneg_right l (Nat.cast_nonneg _)
  have lim:= (inv.const_mul (log A)).add (h.const_mul (11/10:ℝ))
  apply squeeze_zero' _ _ (show Tendsto _ _ (𝓝 (0:ℝ)) by simpa only [mul_zero,add_zero] using lim)
  · filter_upwards [(rounds_grow K hk).eventually_ge_atTop 1] with n H;exact div_nonneg (log_nonneg H) (Nat.cast_nonneg _)
  · filter_upwards [growth,hk,eventually_gt_atTop 0] with n cap k np
    have kp:0<(K n:ℝ):=by exact_mod_cast k
    have nr:0<(n:ℝ):=by exact_mod_cast np
    have H:=log_le_log kp cap;rw [log_mul ap.ne' (rpow_pos_of_pos nr _).ne',log_rpow nr] at H
    change log ((K n:ℝ)*n)/(K n:ℝ) ≤ _
    rw [log_mul kp.ne' nr.ne'];field_simp [kp.ne'];linarith only [H]

namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

def reuse (k n : ℕ) := (firstMatch (p.optimum 1) (p.optimum k n):ℝ)/n
theorem reuse_def (k n : ℕ) (h : ∃ m,p.optimum 1 m ≤ p.optimum k n) :
    p.reuse k n=effectiveReuse p.optimum k n h := by classical simp only [reuse,firstMatch,dif_pos h,effectiveReuse]

theorem onepass_curve : Tendsto (fun n : ℕ=>(n:ℝ)/log (n:ℝ)*p.optimum 1 n) atTop (𝓝 p.logCoefficient) := by
  let K:=fun _ : ℕ=>1
  have k:∀ᶠ n in atTop,0<K n:=Eventually.of_forall fun _=>by decide
  have growth:∀ᶠ n : ℕ in atTop,(K n:ℝ) ≤ 1*(n:ℝ)^(1/10:ℝ):=by
    filter_upwards [eventually_ge_atTop 1] with n hn;simpa only [K,Nat.cast_one,one_mul] using one_le_rpow (by exact_mod_cast hn : 1 ≤ (n:ℝ)) (by norm_num : (0:ℝ) ≤ 1/10)
  have small:Tendsto (fun n=>(K n:ℝ)/log (rounds K n)) atTop (𝓝 0):=by simpa only [K,Nat.cast_one] using inverse_log K k
  simpa only [K,rounds,Nat.cast_one,one_mul] using p.small_optimum K zero_lt_one k growth small

/-- Small-K effective reuse (4.2), with the exact minimum sample count in 3.1. -/
theorem small_reuse (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ))
    (small : Tendsto (fun n : ℕ=>(K n:ℝ)/log (n:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n=>p.reuse (K n) n/(K n:ℝ)) atTop (𝓝 1) := by
  let g:=fun n=>p.optimum (K n) n;let T:=rounds K
  let m:=fun n=>firstMatch (p.optimum 1) (g n)
  have top:=rounds_grow K hk
  have a:=p.small_optimum K ap hk growth (small_log_transfer K hk small)
  have lr:Tendsto (fun n=>log (T n)/T n) atTop (𝓝 0):=by
    simpa only [Function.comp_def,rpow_one] using (log_rpow_zero (show (0:ℝ)<1 by norm_num)).comp top
  have gz:Tendsto g atTop (𝓝 0):=by
    apply (show Tendsto _ _ (𝓝 (0:ℝ)) by simpa only [mul_zero] using a.mul lr).congr'
    filter_upwards [top.eventually_gt_atTop 1] with n h
    change T n/log (T n)*g n*(log (T n)/T n)=g n
    change 1<T n at h
    field_simp [(log_pos h).ne',(zero_lt_one.trans h).ne']
  have gp:∀ᶠ n in atTop,0<g n:=by
    filter_upwards [a.eventually_const_lt p.logc_pos] with n h
    exact lt_of_le_of_ne (p.opt_nonneg _ _) (fun z=>by change 0=g n at z;change 0<T n/log (T n)*g n at h;rw [←z,mul_zero] at h;exact h.false)
  have mt:Tendsto m atTop atTop:=(risk_match_grows p.onepass_opt_pos (source_zero p.onepass_curve) gz gp).1
  have mg:Tendsto (fun n=>(m n:ℝ)) atTop atTop:=tendsto_natCast_atTop_atTop.comp mt
  have H:=inverse_comparison p.logc_pos mg top gp gz (crossing_level p.onepass_opt_pos p.onepass_curve gz gp) a
  apply H.congr;intro n;change (m n:ℝ)/((K n:ℝ)*n)=(m n:ℝ)/n/(K n:ℝ);ring

/-- Large-K effective reuse (4.2). The coefficient is tr(H)/(4 mu d). -/
theorem large_reuse (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ))
    (large : Tendsto (fun n : ℕ=>log (n:ℝ)/(K n:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ=>p.reuse (K n) n/log (n:ℝ)) atTop (𝓝 ((∑ i,p.eigen i)/(4*p.mu*d))) := by
  let g:=fun n=>p.optimum (K n) n;let m:=fun n=>firstMatch (p.optimum 1) (g n)
  have a:=p.large_optimum K ap hk growth (large_log_transfer K ap hk growth large)
  have gz:Tendsto g atTop (𝓝 0):=by
    apply (show Tendsto _ _ (𝓝 (0:ℝ)) by simpa only [mul_zero] using a.mul tendsto_one_div_atTop_nhds_zero_nat).congr'
    filter_upwards [eventually_gt_atTop 0] with n h
    change (n:ℝ)*g n*(1/(n:ℝ))=g n;field_simp [show (n:ℝ)≠0 by exact_mod_cast h.ne']
  have gp:∀ᶠ n in atTop,0<g n:=by
    filter_upwards [a.eventually_const_lt p.sat_pos] with n h
    exact lt_of_le_of_ne (p.opt_nonneg _ _) (fun z=>by change 0=g n at z;change 0<(n:ℝ)*g n at h;rw [←z,mul_zero] at h;exact h.false)
  have mt:Tendsto m atTop atTop:=(risk_match_grows p.onepass_opt_pos (source_zero p.onepass_curve) gz gp).1
  have mg:Tendsto (fun n=>(m n:ℝ)) atTop atTop:=tendsto_natCast_atTop_atTop.comp mt
  have H:=inverse_saturation p.logc_pos p.sat_pos mg gp gz a (crossing_level p.onepass_opt_pos p.onepass_curve gz gp)
  have coeff:p.logCoefficient/p.saturation=(∑ i,p.eigen i)/(4*p.mu*d):=by
    have v:=p.positive_noise;have hp:=p.strong
    have dp:0<(d:ℝ):=by exact_mod_cast (Nat.zero_lt_of_lt p.slow.isLt)
    dsimp only [logCoefficient,saturation];field_simp;ring
  rw [←coeff];apply H.congr;intro n
  change (m n:ℝ)/((n:ℝ)*log (n:ℝ))=(m n:ℝ)/n/log (n:ℝ);ring
end NoisyRegression
end
end Recurrent.MultiEpoch
