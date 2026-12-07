import Papers.MultiEpochSGD.Lean.MultiEpochSpectralShape
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

def powerShape (q b : ℝ) (hq : 1<q) (hb : 0<b) : SpectralShape (q+b) q where
  B x := x^b
  J:=1
  exponent:=hq
  order:=le_add_of_nonneg_right hb.le
  one:=one_rpow _
  mono:=fun x hx y _ h=>rpow_le_rpow (zero_le_one.trans hx) h hb.le
  factor:=le_rfl
  ratio:=by
    intro x y hx hy
    have xp:=zero_lt_one.trans_le hx
    rw [add_sub_cancel_left,one_mul,Real.div_rpow (xp.le.trans hy) xp.le,div_mul_cancel₀ _ (rpow_pos_of_pos xp _).ne']

theorem log_ratio_envelope {x y r : ℝ} (hx : 1 ≤ x) (hxy : x ≤ y) (rp : 0<r) :
    log (1+y) ≤ (1+1/(r*log 2))*(y/x)^r*log (1+x) :=by
  let t:=y/x
  have xp:=zero_lt_one.trans_le hx
  have tp:0<t:=div_pos (xp.trans_le hxy) xp
  have t1:1 ≤ t:=(one_le_div xp).mpr hxy
  have L:0<log 2:=log_pos (by norm_num)
  have xl:log 2 ≤ log (1+x):=log_le_log (by norm_num) (by linarith)
  have lb:0 ≤ log (1+x):=L.le.trans xl
  have tr:1 ≤ t^r:=one_le_rpow t1 rp.le
  have U:log t ≤ t^r/r:=by
    rw [le_div_iff₀ rp,rpow_def_of_pos tp]
    linarith only [add_one_le_exp (log t*r)]
  have ly:log (1+y) ≤ log t+log (1+x):=by
    rw [←log_mul tp.ne' (by positivity : 1+x≠0)]
    apply log_le_log (by linarith)
    have E:t*x=y:=div_mul_cancel₀ _ xp.ne'
    linarith only [t1,E]
  have F:1/(r*log 2)*log 2=1/r:=by field_simp
  have E:1/r ≤ 1/(r*log 2)*log (1+x):=F ▸ mul_le_mul_of_nonneg_left xl (by positivity)
  have V:=mul_le_mul_of_nonneg_left E (rpow_nonneg tp.le r)
  have X:=mul_le_mul_of_nonneg_right tr lb
  change _ ≤ (1+1/(r*log 2))*t^r*log (1+x)
  rw [div_eq_mul_inv] at U
  simp only [one_div] at V ⊢
  nlinarith only [ly,U,V,X]

def logShape (a b : ℝ) (ha : 1<a) (hb : 0<b) : SpectralShape a ((a+1)/2) where
  B x:=(log (1+x)/log 2)^b
  J:=(1+1/(((a-(a+1)/2)/b)*log 2))^b
  exponent:=by linarith
  order:=by linarith
  one:=by norm_num [show log (2:ℝ)≠0 from (log_pos (by norm_num : (1:ℝ)<2)).ne']
  mono:=by
    intro x hx y _ xy
    have L:0<log 2:=log_pos (by norm_num)
    have X:0 ≤ log (1+x):=log_nonneg (by change 1 ≤ x at hx;linarith)
    exact rpow_le_rpow (div_nonneg X L.le) (div_le_div_of_nonneg_right (log_le_log (by change 1 ≤ x at hx;linarith) (by linarith)) L.le) hb.le
  factor:=by
    have L:0<log 2:=log_pos (by norm_num)
    have r:0<(a-(a+1)/2)/b:=div_pos (by linarith) hb
    apply one_le_rpow _ hb.le;linarith only [one_div_pos.mpr (mul_pos r L)]
  ratio:=by
    intro x y hx xy
    let r:=(a-(a+1)/2)/b
    have rp:0<r:=div_pos (by linarith) hb
    have L:0<log 2:=log_pos (by norm_num)
    have xp:=zero_lt_one.trans_le hx
    have t0:0 ≤ y/x:=div_nonneg (xp.le.trans xy) xp.le
    have C:0 ≤ 1+1/(r*log 2):=by positivity
    have xl:0 ≤ log (1+x):=log_nonneg (by linarith)
    have yl:0 ≤ log (1+y):=log_nonneg (by linarith)
    have H:=div_le_div_of_nonneg_right (log_ratio_envelope hx xy rp) L.le
    have A:log (1+y)/log 2 ≤ (1+1/(r*log 2))*(y/x)^r*(log (1+x)/log 2):=by simpa only [mul_div_assoc] using H
    apply (rpow_le_rpow (div_nonneg yl L.le) A hb.le).trans_eq
    rw [Real.mul_rpow (mul_nonneg C (rpow_nonneg t0 _)) (div_nonneg xl L.le),Real.mul_rpow C (rpow_nonneg t0 _),
      ←rpow_mul t0,show r*b=a-(a+1)/2 from div_mul_cancel₀ _ hb.ne']
end
end Recurrent.MultiEpoch
