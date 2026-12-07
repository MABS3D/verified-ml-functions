import Papers.MultiEpochSGD.Lean.MultiEpochSpectralRegimes
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem dimension_positive {a : ℝ} (ap : 0<a) {K d : ℕ→ℕ} (hk : ∀ᶠ n in atTop,0<K n) (room : dimensionalRoom d (spectralSize a K)) :
    ∀ᶠ n in atTop,0<d n:=by
  obtain ⟨b,bp,rm⟩:=room
  filter_upwards [rm,(spectral_size_top ap K hk).eventually_gt_atTop 0] with n H m
  exact_mod_cast (mul_pos (by positivity : 0<2*b) m).trans_le H

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
def axisReuse (L : ℝ) (d k n : ℕ) := (firstMatch (s.axisOptimum L d 1) (s.axisOptimum L d k n):ℝ)/n
theorem reuse_crossed {L : ℝ} (lp : 0<L) {d : ℕ} (dp : 0<d) (k n : ℕ) :
    s.axisReuse L d k n=(s.crossing d k n:ℝ)/n:=by unfold axisReuse;rw [s.crossing_source lp dp]
theorem inverse_translate {L : ℝ} (lp : 0<L) (d K : ℕ→ℕ) (dp : ∀ᶠ n in atTop,0<d n)
    (H : Tendsto (fun n=>(s.crossing (d n) (K n) n:ℝ)/((K n:ℝ)*n)) atTop (𝓝 1)) :
    Tendsto (fun n=>s.axisReuse L (d n) (K n) n/(K n:ℝ)) atTop (𝓝 1):=by
  apply H.congr';filter_upwards [dp] with n hd;rw [s.reuse_crossed lp hd];ring
theorem order_translate {L : ℝ} (lp : 0<L) (d K : ℕ→ℕ) (dp : ∀ᶠ n in atTop,0<d n) (g : ℕ→ℝ)
    (H : comparable (fun n=>(s.crossing (d n) (K n) n:ℝ)/n) g) :
    comparable (fun n=>s.axisReuse L (d n) (K n) n) g:=by
  exact comparable_congr H (dp.mono fun n hd=>(s.reuse_crossed lp hd (K n) n).symm) (Eventually.of_forall fun _=>rfl)
end SpectralShape

theorem power_scale {q b : ℝ} (hq : 1<q) (hb : 0<b) {n : ℕ} (np : 0<n) :
    (powerShape q b hq hb).B (SpectralShape.limitSize (q+b) (fun j : ℕ=>(j:ℝ)^(b/q)) n)=(n:ℝ)^(b/q) :=by
  have nr:0<(n:ℝ):=by exact_mod_cast np
  have E:(n:ℝ)*(n:ℝ)^(b/q)=(n:ℝ)^(1+b/q):=by rw [rpow_add nr,rpow_one]
  change (((n:ℝ)*(n:ℝ)^(b/q))^(1/(q+b)))^b=_
  rw [E,←rpow_mul nr.le,←rpow_mul nr.le]
  congr 1;field_simp

theorem logarithmic_scale {a b : ℝ} (ha : 1<a) (hb : 0<b) :
    let s:=logShape a b ha hb;let H:=fun n : ℕ=>(log (n:ℝ))^b
    ∃ c>0,∃ U>0,∀ᶠ n in atTop,c*H n ≤ s.B (SpectralShape.limitSize a H n) ∧ s.B (SpectralShape.limitSize a H n) ≤ U*H n :=by
  let s:=logShape a b ha hb;let H:=fun n : ℕ=>(log (n:ℝ))^b
  let M:=SpectralShape.limitSize a H
  have L:0<log 2:=log_pos (by norm_num)
  have ap:=zero_lt_one.trans ha
  have bp:=one_div_pos.mpr hb
  refine ⟨(1/(a*log 2))^b,by positivity,((1+2/a)/log 2)^b,by positivity,?_⟩
  have ltN:=tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  have small:=(log_rpow_zero bp).comp (tendsto_natCast_atTop_atTop (R:=ℝ))
  filter_upwards [ltN.eventually_ge_atTop (1:ℝ),ltN.eventually_ge_atTop (log 2),small.eventually_le_const zero_lt_one,
    eventually_gt_atTop 1] with n log1 log2 ln nn
  have nr:1<(n:ℝ):=by exact_mod_cast nn
  have np:=zero_lt_one.trans nr
  have Hp:1 ≤ H n:=one_le_rpow log1 hb.le
  have lpos:=log_pos nr
  have HN:H n ≤ n:=by
    have V:log (n:ℝ) ≤ (n:ℝ)^(1/b):=(div_le_one (rpow_pos_of_pos np _)).mp ln
    exact (rpow_le_rpow lpos.le V hb.le).trans_eq (by rw [←rpow_mul np.le,one_div_mul_cancel hb.ne',rpow_one])
  have M1:1 ≤ M n:=one_le_rpow (one_le_mul_of_one_le_of_one_le nr.le Hp) (one_div_pos.mpr ap).le
  have mp:=zero_lt_one.trans_le M1
  have Y:log (M n)=(1/a)*(log (n:ℝ)+log (H n)):=by
    change log (((n:ℝ)*H n)^(1/a))=_
    rw [log_rpow (mul_pos np (zero_lt_one.trans_le Hp)),log_mul np.ne' (zero_lt_one.trans_le Hp).ne']
  have lo:1/(a*log 2)*log (n:ℝ) ≤ log (1+M n)/log 2:=by
    rw [le_div_iff₀ L];have V:=log_le_log mp (show M n ≤ 1+M n by linarith)
    have H0:=mul_nonneg (one_div_pos.mpr ap).le (log_nonneg Hp)
    calc _ = 1/a*log (n:ℝ) :=by field_simp
         _ ≤ _ :=by linarith only [V,Y,H0]
  have hi:log (1+M n)/log 2 ≤ ((1+2/a)/log 2)*log (n:ℝ):=by
    have V:=log_le_log (by linarith : 0<1+M n) (show 1+M n ≤ 2*M n by linarith)
    rw [log_mul (by norm_num : (2:ℝ)≠0) mp.ne'] at V
    have B:=mul_le_mul_of_nonneg_left (log_le_log (zero_lt_one.trans_le Hp) HN) (one_div_pos.mpr ap).le
    rw [div_le_iff₀ L];calc _ ≤ (1+2/a)*log (n:ℝ) :=by
                                   change log 2 ≤ log (n:ℝ) at log2
                                   simp only [div_eq_mul_inv] at Y B ⊢
                                   linarith only [V,Y,B,log2]
                             _ = _ :=by field_simp
  have loR:=rpow_le_rpow (mul_nonneg (by positivity) lpos.le) lo hb.le
  have hiR:=rpow_le_rpow (div_nonneg (log_nonneg (by linarith)) L.le) hi hb.le
  rw [Real.mul_rpow (by positivity) lpos.le] at loR hiR
  exact ⟨loR,hiR⟩

/-- 5.1 and 5.2 on the exact optimal risk, including the leading reuse coefficient in the first regime. -/
theorem power_low_laws {q b : ℝ} (hq : 1<q) (hb : 0<b) (K d : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (dim : dimensionalRoom d (spectralSize (q+b) K)) (low : Tendsto (fun n : ℕ=>(K n:ℝ)/(n:ℝ)^(b/q)) atTop (𝓝 0)) :
    let s:=powerShape q b hq hb
    comparable (fun n=>s.axisOptimum 1 (d n) (K n) n) (fun n=>(rounds K n)^((1-(q+b))/(q+b))) ∧
    Tendsto (fun n=>s.axisReuse 1 (d n) (K n) n/(K n:ℝ)) atTop (𝓝 1) :=by
  let s:=powerShape q b hq hb;have ap:=add_pos (zero_lt_one.trans hq) hb
  exact ⟨s.small_rate K d 1 zero_lt_one hk dim (power_small_test hq hb K hk low),
    s.inverse_translate zero_lt_one d K (dimension_positive ap hk dim) (categorical_power_small hq hb K d hk dim low)⟩

theorem power_high_laws {q b : ℝ} (hq : 1<q) (hb : 0<b) (K d : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (dim : dimensionalRoom d (spectralSize (q+b) K)) (high : Tendsto (fun n : ℕ=>(n:ℝ)^(b/q)/(K n:ℝ)) atTop (𝓝 0)) :
    let s:=powerShape q b hq hb
    comparable (fun n=>s.axisOptimum 1 (d n) (K n) n) (fun n : ℕ=>(n:ℝ)^((1-(q+b))/q)) ∧
    comparable (fun n=>s.axisReuse 1 (d n) (K n) n) (fun n : ℕ=>(n:ℝ)^(b/q)) :=by
  let s:=powerShape q b hq hb;have qp:=zero_lt_one.trans hq;have ap:=add_pos qp hb
  let H:=fun n : ℕ=>(n:ℝ)^(b/q)
  have norm:∀ᶠ n in atTop,1 ≤ H n:=(eventually_ge_atTop (1:ℕ)).mono fun n h=>one_le_rpow (by exact_mod_cast h) (div_pos hb qp).le
  have eq:∀ᶠ n in atTop,H n=s.B (SpectralShape.limitSize (q+b) H n):=(eventually_gt_atTop (0:ℕ)).mono fun _ h=>(power_scale hq hb h).symm
  obtain ⟨R,E⟩:=s.large_rates H K d 1 zero_lt_one hk dim norm high
    ⟨1,zero_lt_one,1,zero_lt_one,eq.mono fun n h=>by rw [one_mul,h];exact ⟨le_rfl,le_rfl⟩⟩
  refine ⟨comparable_congr R (Eventually.of_forall fun _=>rfl) ?_,s.order_translate zero_lt_one d K (dimension_positive ap hk dim) H E⟩
  filter_upwards [eventually_gt_atTop 0] with n np
  have nr:0<(n:ℝ):=by exact_mod_cast np
  change ((n:ℝ)*(n:ℝ)^(b/q))^_=_
  rw [show (n:ℝ)*(n:ℝ)^(b/q)=(n:ℝ)^(1+b/q) by rw [rpow_add nr,rpow_one],←rpow_mul nr.le]
  congr 1;field_simp

/-- D.1 and 5.3 with the logarithmic squared magnitudes and normalized coordinate probabilities. -/
theorem log_low_laws {a b : ℝ} (ha : 1<a) (hb : 0<b) (K d : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (dim : dimensionalRoom d (spectralSize a K)) (low : Tendsto (fun n : ℕ=>(K n:ℝ)/(log (n:ℝ))^b) atTop (𝓝 0)) :
    let s:=logShape a b ha hb;let L:=(log 2)^(-b)
    comparable (fun n=>s.axisOptimum L (d n) (K n) n) (fun n=>(rounds K n)^((1-a)/a)) ∧
    Tendsto (fun n=>s.axisReuse L (d n) (K n) n/(K n:ℝ)) atTop (𝓝 1) :=by
  let s:=logShape a b ha hb;have ap:=zero_lt_one.trans ha
  have Lp:=rpow_pos_of_pos (log_pos (by norm_num : (1:ℝ)<2)) (-b)
  exact ⟨s.small_rate K d _ Lp hk dim (log_small_test ha hb K hk low),
    s.inverse_translate Lp d K (dimension_positive ap hk dim) (categorical_log_small ha hb K d hk dim low)⟩

theorem log_high_laws {a b : ℝ} (ha : 1<a) (hb : 0<b) (K d : ℕ→ℕ) (hk : ∀ᶠ n in atTop,0<K n)
    (dim : dimensionalRoom d (spectralSize a K)) (high : Tendsto (fun n : ℕ=>(log (n:ℝ))^b/(K n:ℝ)) atTop (𝓝 0)) :
    let s:=logShape a b ha hb;let L:=(log 2)^(-b)
    comparable (fun n=>s.axisOptimum L (d n) (K n) n) (fun n : ℕ=>((n:ℝ)*(log (n:ℝ))^b)^((1-a)/a)) ∧
    comparable (fun n=>s.axisReuse L (d n) (K n) n) (fun n : ℕ=>(log (n:ℝ))^b) :=by
  let s:=logShape a b ha hb;have ap:=zero_lt_one.trans ha
  have Lp:=rpow_pos_of_pos (log_pos (by norm_num : (1:ℝ)<2)) (-b)
  have H1:∀ᶠ n : ℕ in atTop,1 ≤ (log (n:ℝ))^b:=
    ((tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R:=ℝ))).eventually_ge_atTop 1).mono fun _ h=>one_le_rpow h hb.le
  obtain ⟨R,E⟩:=s.large_rates _ K d _ Lp hk dim H1 high (logarithmic_scale ha hb)
  exact ⟨R,s.order_translate Lp d K (dimension_positive ap hk dim) _ E⟩
end
end Recurrent.MultiEpoch
