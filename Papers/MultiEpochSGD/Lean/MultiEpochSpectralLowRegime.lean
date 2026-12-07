import Papers.MultiEpochSGD.Lean.MultiEpochSpectralSmall
import Papers.MultiEpochSGD.Lean.MultiEpochSpectralProfiles
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

def spectralSize (a : ℝ) (K : ℕ→ℕ) (n : ℕ) := (rounds K n)^(1/a)
def dimensionalRoom (d : ℕ→ℕ) (M : ℕ→ℝ) := ∃ b>0,∀ᶠ n in atTop,2*b*M n ≤ d n

theorem spectral_size_top {a : ℝ} (ap : 0<a) (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n) :
    Tendsto (spectralSize a K) atTop atTop:=(tendsto_rpow_atTop (one_div_pos.mpr ap)).comp (rounds_grow K hk)
theorem spectral_size_time {a : ℝ} (ap : 0<a) (K : ℕ→ℕ) (n : ℕ) : (K n:ℝ)*n=(spectralSize a K n)^a:=by
  dsimp only [spectralSize,rounds];rw [←rpow_mul (by positivity : 0 ≤ (K n:ℝ)*n),one_div_mul_cancel ap.ne',rpow_one]

theorem power_small_test {q b : ℝ} (hq : 1<q) (hb : 0<b) (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (low : Tendsto (fun n : ℕ=>(K n:ℝ)/(n:ℝ)^(b/q)) atTop (𝓝 0)) :
    Tendsto (fun n=>(K n:ℝ)/(powerShape q b hq hb).B (spectralSize (q+b) K n)) atTop (𝓝 0) :=by
  let a:=q+b;have qp:=zero_lt_one.trans hq;have ap:0<a:=add_pos qp hb
  apply (low.rpow_const_nhds_zero (div_pos qp ap)).congr'
  filter_upwards [hk,eventually_gt_atTop 0] with n k np
  let x:ℝ:=K n;let y:ℝ:=n
  have xp:0<x:=by dsimp only [x];exact_mod_cast k
  have yp:0<y:=by dsimp only [y];exact_mod_cast np
  change (x/y^(b/q))^(q/a)=x/((x*y)^(1/a))^b
  rw [Real.div_rpow xp.le (rpow_nonneg yp.le _),←rpow_mul yp.le,←rpow_mul (mul_pos xp yp).le,Real.mul_rpow xp.le yp.le,
    show b/q*(q/a)=b/a by field_simp,show 1/a*b=b/a by ring]
  have E:x^(q/a)*x^(b/a)=x:=by
    rw [←rpow_add xp,show q/a+b/a=1 by dsimp only [a];field_simp,rpow_one]
  field_simp [rpow_pos_of_pos xp,rpow_pos_of_pos yp];nlinarith only [E]

theorem log_small_test {a b : ℝ} (ha : 1<a) (hb : 0<b) (K : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (low : Tendsto (fun n : ℕ=>(K n:ℝ)/(log (n:ℝ))^b) atTop (𝓝 0)) :
    Tendsto (fun n=>(K n:ℝ)/(logShape a b ha hb).B (spectralSize a K n)) atTop (𝓝 0) :=by
  let s:=logShape a b ha hb;let M:=spectralSize a K;let C:=(a*log 2)^b
  have L:0<log 2:=log_pos (by norm_num);have ap:=zero_lt_one.trans ha
  have V:Tendsto (fun n : ℕ=>C*((K n:ℝ)/(log (n:ℝ))^b)) atTop (𝓝 0):=by simpa only [mul_zero] using low.const_mul C
  apply squeeze_zero' _ _ V
  · filter_upwards [(spectral_size_top ap K hk).eventually_ge_atTop 1] with n m
    exact div_nonneg (Nat.cast_nonneg _) (s.b_pos m).le
  · filter_upwards [hk,eventually_gt_atTop 1,(spectral_size_top ap K hk).eventually_ge_atTop 1] with n k m M1
    have nr:1<(n:ℝ):=by exact_mod_cast m
    have M0:0<M n:=zero_lt_one.trans_le M1
    have R:(n:ℝ) ≤ (M n)^a:=(le_mul_of_one_le_left (Nat.cast_nonneg n) (by exact_mod_cast k)).trans_eq (spectral_size_time ap K n)
    have H:=log_le_log (zero_lt_one.trans nr) R
    rw [log_rpow M0] at H
    have E:=log_le_log M0 (show M n ≤ 1+M n by linarith)
    have A:log (n:ℝ) ≤ (a*log 2)*(log (1+M n)/log 2):=by
      have Q:(a*log 2)*(log (1+M n)/log 2)=a*log (1+M n):=by field_simp
      rw [Q];exact H.trans (mul_le_mul_of_nonneg_left E ap.le)
    have P:=rpow_le_rpow (log_pos nr).le A hb.le
    rw [Real.mul_rpow (mul_pos ap L).le (div_nonneg (log_nonneg (by linarith)) L.le)] at P
    change (log (n:ℝ))^b ≤ C*s.B (M n) at P
    change (K n:ℝ)/s.B (M n) ≤ C*((K n:ℝ)/(log (n:ℝ))^b)
    rw [←mul_div_assoc,div_le_div_iff₀ (s.b_pos M1) (rpow_pos_of_pos (log_pos nr) b)]
    nlinarith only [mul_le_mul_of_nonneg_left P (Nat.cast_nonneg (K n) : 0 ≤ (K n:ℝ))]

theorem categorical_power_small {q b : ℝ} (hq : 1<q) (hb : 0<b) (K d : ℕ→ℕ)
    (hk : ∀ᶠ n in atTop,0<K n) (dim : dimensionalRoom d (spectralSize (q+b) K))
    (low : Tendsto (fun n : ℕ=>(K n:ℝ)/(n:ℝ)^(b/q)) atTop (𝓝 0)) :
    Tendsto (fun n=>((powerShape q b hq hb).crossing (d n) (K n) n:ℝ)/((K n:ℝ)*n)) atTop (𝓝 1) :=by
  obtain ⟨r,rp,room⟩:=dim
  have ap:=add_pos (zero_lt_one.trans hq) hb
  exact (powerShape q b hq hb).small_inverse K d _ rp (spectral_size_top ap K hk) hk room
    (Eventually.of_forall (spectral_size_time ap K)) (power_small_test hq hb K hk low)

theorem categorical_log_small {a b : ℝ} (ha : 1<a) (hb : 0<b) (K d : ℕ→ℕ)
    (hk : ∀ᶠ n in atTop,0<K n) (dim : dimensionalRoom d (spectralSize a K))
    (low : Tendsto (fun n : ℕ=>(K n:ℝ)/(log (n:ℝ))^b) atTop (𝓝 0)) :
    Tendsto (fun n=>((logShape a b ha hb).crossing (d n) (K n) n:ℝ)/((K n:ℝ)*n)) atTop (𝓝 1) :=by
  obtain ⟨r,rp,room⟩:=dim
  have ap:=zero_lt_one.trans ha
  exact (logShape a b ha hb).small_inverse K d _ rp (spectral_size_top ap K hk) hk room
    (Eventually.of_forall (spectral_size_time ap K)) (log_small_test ha hb K hk low)
end
end Recurrent.MultiEpoch
