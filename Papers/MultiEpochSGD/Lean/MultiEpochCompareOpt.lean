import Papers.MultiEpochSGD.Lean.MultiEpochLocalize
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

theorem opt_sandwich (K : ℕ→ℕ) {A C : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) (s L : ℕ→ℝ) (s0 : ∀ᶠ n in atTop,0 ≤ s n)
    (low : ∀ᶠ n in atTop,L n ≤ s n*p.proxy (K n) n (p.near K n))
    (limL : Tendsto L atTop (𝓝 C)) (limU : Tendsto (fun n=>s n*p.envelope K n) atTop (𝓝 C))
    (tol0 : Tendsto (fun n=>s n*tol n) atTop (𝓝 0)) :
    Tendsto (fun n=>s n*p.optimum (K n) n) atTop (𝓝 C) := by
  let r:=fun n=>p.risk (K n) n (p.ref K n)/p.proxy (K n) n (p.ref K n)
  let a:=fun n=>p.risk (K n) n (p.near K n)/p.proxy (K n) n (p.near K n)
  have D:Tendsto (fun n=>a n*L n-s n*tol n) atTop (𝓝 C):=by
    simpa only [one_mul,sub_zero] using ((p.near_equiv K ap hk growth).mul limL).sub tol0
  have U:Tendsto (fun n=>r n*(s n*p.envelope K n)) atTop (𝓝 C):=by
    simpa only [one_mul] using (p.ref_equiv K ap hk growth).mul limU
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' D U
  · filter_upwards [s0,low,hk] with n ns l k
    have H:=p.near_spec K n
    have pos:=p.proxy_nonneg (n:=n) k H.1
    have a0:0 ≤ a n:=div_nonneg (p.risk_pos _ _ _) pos
    have Z:a n*p.proxy (K n) n (p.near K n) ≤ p.risk (K n) n (p.near K n):=by
      rcases pos.eq_or_lt with h|h
      · rw [←h,mul_zero];exact p.risk_pos _ _ _
      · exact le_of_eq (div_mul_cancel₀ _ h.ne')
    nlinarith only [mul_le_mul_of_nonneg_left l a0,mul_le_mul_of_nonneg_left Z ns,mul_le_mul_of_nonneg_left H.2.le ns]
  · filter_upwards [s0,p.ref_upper K hk,p.ref_proxy_pos K hk,p.ref_adm K hk] with n ns up pos ad
    have r0:0 ≤ r n:=div_nonneg (p.risk_pos _ _ _) pos.le
    have V:=mul_le_mul_of_nonneg_left up r0
    rw [show r n*p.proxy (K n) n (p.ref K n)=p.risk (K n) n (p.ref K n) from div_mul_cancel₀ _ pos.ne'] at V
    nlinarith only [mul_le_mul_of_nonneg_left (p.opt_le (K n) n ad.1) ns,mul_le_mul_of_nonneg_left V ns]

theorem tol_upper {n : ℕ} (hn : 0<n) : tol n ≤ 1/(n:ℝ)^3 :=
  one_div_le_one_div_of_le (pow_pos (show (0:ℝ)<n by exact_mod_cast hn) 3) (pow_le_pow_left₀ (Nat.cast_nonneg _) (by linarith : (n:ℝ) ≤ n+1) 3)
theorem sample_tol : Tendsto (fun n : ℕ=>(n:ℝ)*tol n) atTop (𝓝 0) := by
  have L:Tendsto (fun n : ℕ=>1/(n:ℝ)) atTop (𝓝 0):=tendsto_one_div_atTop_nhds_zero_nat
  apply squeeze_zero' (Eventually.of_forall fun n=>mul_nonneg (Nat.cast_nonneg n) (tol_pos n).le) _ L
  filter_upwards [eventually_ge_atTop 1] with n hn
  have nr:1 ≤ (n:ℝ):=by exact_mod_cast hn
  have p:0<(n:ℝ):=zero_lt_one.trans_le nr
  apply (mul_le_mul_of_nonneg_left (tol_upper hn) p.le).trans
  field_simp;exact nr

theorem log_tol (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    Tendsto (fun n=>rounds K n/log (rounds K n)*tol n) atTop (𝓝 0) := by
  have top:=rounds_grow K hk
  have L:Tendsto (fun n : ℕ=>A*(1/(n:ℝ))) atTop (𝓝 0):=by simpa only [mul_zero] using tendsto_one_div_atTop_nhds_zero_nat.const_mul A
  apply squeeze_zero' _ _ L
  · filter_upwards [top.eventually_ge_atTop 1] with n h;exact mul_nonneg (div_nonneg (zero_le_one.trans h) (log_nonneg h)) (tol_pos n).le
  · filter_upwards [growth,(tendsto_log_atTop.comp top).eventually_ge_atTop 1,eventually_ge_atTop 1] with n g l hn
    have nr:1 ≤ (n:ℝ):=by exact_mod_cast hn
    have np:=zero_lt_one.trans_le nr
    have cap:(K n:ℝ) ≤ A*n:=g.trans (mul_le_mul_of_nonneg_left (by simpa only [rpow_one] using rpow_le_rpow_of_exponent_le nr (by norm_num : (1/10:ℝ) ≤ 1)) ap.le)
    have T0:0 ≤ rounds K n:=mul_nonneg (Nat.cast_nonneg _) np.le
    have le:rounds K n/log (rounds K n) ≤ rounds K n:=div_le_self T0 l
    have R:=le.trans (mul_le_mul_of_nonneg_right cap np.le)
    have H:=mul_le_mul R (tol_upper hn) (tol_pos n).le (by positivity)
    apply H.trans_eq;field_simp

theorem inverse_log (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    Tendsto (fun n=>1/log (rounds K n)) atTop (𝓝 0):=
  by simpa only [one_div,Function.comp_def] using (tendsto_inv_atTop_zero.comp (tendsto_log_atTop.comp (rounds_grow K hk)))
end NoisyRegression
end
end Recurrent.MultiEpoch
