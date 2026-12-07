import Papers.MultiEpochSGD.Lean.MultiEpochReference
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

def weight (n : ℕ) := (n:ℝ)^(15/16:ℝ)
def tol (n : ℕ) : ℝ := 1/(n+1:ℝ)^3
theorem tol_pos (n : ℕ) : 0<tol n:=by unfold tol;positivity
noncomputable def near (K : ℕ→ℕ) (n : ℕ) := Classical.choose (p.approx_opt (K n) n (tol_pos n))
theorem near_spec (K : ℕ→ℕ) (n : ℕ) : p.near K n∈p.steps ∧ p.risk (K n) n (p.near K n)<p.optimum (K n) n+tol n :=
  Classical.choose_spec (p.approx_opt (K n) n (tol_pos n))

theorem weight_div (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    Tendsto (fun n=>weight n/rounds K n) atTop (𝓝 0) ∧ Tendsto (fun n=>weight n/(n:ℝ)) atTop (𝓝 0) ∧
    Tendsto (fun n=>weight n*(log (rounds K n)/rounds K n)) atTop (𝓝 0) := by
  let T:=rounds K;let w:=weight
  have grow:=rounds_grow K hk
  have idN {x : ℝ} (pos : 0<x) : x^(15/16:ℝ)/x=x^(-(1/16:ℝ)):=by
    calc
      _ = x^(15/16:ℝ)/x^(1:ℝ) := by rw [rpow_one]
      _ = _ := by rw [←rpow_sub pos];norm_num
  have base:Tendsto (fun n : ℕ=>weight n/(n:ℝ)) atTop (𝓝 0):=by
    have H:=(tendsto_rpow_neg_atTop (by norm_num : (0:ℝ)<1/16)).comp (tendsto_natCast_atTop_atTop (R:=ℝ))
    apply H.congr';filter_upwards [eventually_gt_atTop 0] with n hn
    exact (idN (by exact_mod_cast hn : 0<(n:ℝ))).symm
  have nT:∀ᶠ n : ℕ in atTop,(n:ℝ) ≤ T n:=by filter_upwards [hk] with n h;exact le_mul_of_one_le_left (Nat.cast_nonneg _) (by exact_mod_cast h)
  refine ⟨?_,base,?_⟩
  · apply squeeze_zero' _ _ base
    · filter_upwards [grow.eventually_gt_atTop 0] with n ht;exact div_nonneg (rpow_nonneg (Nat.cast_nonneg _) _) ht.le
    · filter_upwards [nT,eventually_gt_atTop 0] with n h hn;exact div_le_div_of_nonneg_left (rpow_nonneg (Nat.cast_nonneg _) _) (by exact_mod_cast hn) h
  · have H:=(log_rpow_zero (by norm_num : (0:ℝ)<1/16)).comp grow
    apply squeeze_zero' _ _ H
    · filter_upwards [grow.eventually_gt_atTop 1] with n ht
      exact mul_nonneg (rpow_nonneg (Nat.cast_nonneg _) _) (div_nonneg (log_nonneg ht.le) (zero_le_one.trans ht.le))
    · filter_upwards [nT,grow.eventually_gt_atTop 1] with n h ht
      have pos:0<T n:=zero_lt_one.trans ht
      have W:=rpow_le_rpow (Nat.cast_nonneg n (α:=ℝ)) h (by norm_num : (0:ℝ) ≤ 15/16)
      have V:=mul_le_mul_of_nonneg_right W (div_nonneg (log_nonneg ht.le) pos.le)
      refine V.trans_eq ?_
      change T n^(15/16:ℝ)*(log (T n)/T n)=log (T n)/T n^(1/16:ℝ)
      have I:=idN pos;rw [rpow_neg pos.le] at I;linear_combination log (T n)*I

theorem weight_tol_zero : Tendsto (fun n=>weight n*tol n) atTop (𝓝 0) := by
  have H:=(tendsto_rpow_neg_atTop (by norm_num : (0:ℝ)<1/16)).comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  apply squeeze_zero' (Eventually.of_forall fun n=>mul_nonneg (rpow_nonneg (Nat.cast_nonneg _) _) (tol_pos n).le) _ H
  filter_upwards [eventually_gt_atTop 0] with n hn
  have np:0<(n:ℝ):=by exact_mod_cast hn
  have cap:(n:ℝ) ≤ (n+1:ℝ)^3:=by nlinarith only [sq_nonneg (n:ℝ),pow_nonneg np.le 3]
  have C:=mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le np cap) (rpow_nonneg np.le (15/16:ℝ))
  refine C.trans_eq ?_;change (n:ℝ)^(15/16:ℝ)*(1/(n:ℝ))=(n:ℝ)^(-(1/16:ℝ))
  rw [←div_eq_mul_one_div]
  calc
    _ = (n:ℝ)^(15/16:ℝ)/(n:ℝ)^(1:ℝ) := by rw [rpow_one]
    _ = _ := by rw [←rpow_sub np];norm_num

theorem envelope_vanish (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    Tendsto (fun n=>weight n*p.envelope K n) atTop (𝓝 0) := by
  obtain ⟨b,v,l⟩:=weight_div K hk
  have S:=((b.const_mul p.initialBias).add (v.const_mul p.saturation)).add ((l.const_mul p.logCoefficient).mul (p.correction_one K hk))
  apply (show Tendsto _ _ (𝓝 (0:ℝ)) by simpa only [mul_zero,add_zero,zero_mul] using S).congr
  intro n;unfold envelope;ring

theorem near_vanish (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    Tendsto (fun n=>weight n*p.risk (K n) n (p.near K n)) atTop (𝓝 0) := by
  let r:=fun n=>p.risk (K n) n (p.ref K n)/p.proxy (K n) n (p.ref K n)
  have L:Tendsto (fun n=>r n*(weight n*p.envelope K n)+weight n*tol n) atTop (𝓝 0):=by
    simpa only [one_mul,add_zero] using ((p.ref_equiv K ap hk growth).mul (p.envelope_vanish K hk)).add weight_tol_zero
  apply squeeze_zero' (Eventually.of_forall fun n=>mul_nonneg (rpow_nonneg (Nat.cast_nonneg _) _) (p.risk_pos _ _ _)) _ L
  filter_upwards [p.ref_upper K hk,p.ref_proxy_pos K hk,p.ref_adm K hk] with n up pos ad
  have w0:0 ≤ weight n:=rpow_nonneg (Nat.cast_nonneg _) _
  have r0:0 ≤ r n:=div_nonneg (p.risk_pos _ _ _) pos.le
  have H:=((p.near_spec K n).2.le).trans (add_le_add (p.opt_le (K n) n ad.1) (le_refl (tol n)))
  have V:=mul_le_mul_of_nonneg_left up r0
  have E:r n*p.proxy (K n) n (p.ref K n)=p.risk (K n) n (p.ref K n):=div_mul_cancel₀ _ pos.ne'
  rw [E] at V
  change weight n*p.risk (K n) n (p.near K n) ≤ r n*(weight n*p.envelope K n)+weight n*tol n
  nlinarith only [mul_le_mul_of_nonneg_left H w0,mul_le_mul_of_nonneg_left V w0]
end NoisyRegression
end
end Recurrent.MultiEpoch
