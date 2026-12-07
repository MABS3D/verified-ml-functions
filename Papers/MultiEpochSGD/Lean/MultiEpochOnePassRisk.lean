import Papers.MultiEpochSGD.Lean.MultiEpochBiasRelative
import Papers.MultiEpochSGD.Lean.MultiEpochVarianceRelative
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

theorem mix_relative {B V b v eb ev : ℝ} (bp : 0 ≤ B) (vp : 0<V) (h1 : |b-B| ≤ eb*B)
    (h2 : |v-V| ≤ ev*V) (pos1 : 0 ≤ eb) (pos2 : 0 ≤ ev) :
    |(b+v)/(B+V)-1| ≤ eb+ev := by
  have p:0<B+V:=add_pos_of_nonneg_of_pos bp vp
  rw [div_sub_one p.ne',abs_div,abs_of_pos p,div_le_iff₀ p]
  rw [show b+v-(B+V)=(b-B)+(v-V) by ring]
  refine (abs_add_le _ _).trans ((add_le_add h1 h2).trans ?_)
  nlinarith only [mul_nonneg pos1 vp.le,mul_nonneg pos2 bp]

/-- G.1 for one epoch from actual bounded design, independent label noise and the
nonzero slow-coordinate signal of the strongly convex model. N=t+1. -/
theorem onepass_G1 (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam u : Vec d)
    (hx : ∀ i,BVar (fun o=>x o i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (μ D v a : ℝ) (hm : 0<μ) (hv : 0<v) (ha : 0<a) (μD : μ ≤ D^2)
    (lb : ∀ i,μ ≤ lam i) (ub : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (j : Fin d) (minEv : lam j=μ) (signal : u j≠0) (η : ℕ→ℝ)
    (adm : ∀ᶠ t : ℕ in atTop,0<η t ∧ η t*D^2 ≤ 1 ∧ a ≤ (t+1:ℝ)*η t)
    (small : Tendsto (fun t : ℕ=>η t*(t+1:ℝ)^(3/4:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun t=>(sampleBias P x lam u (η t) (t+1)+actualVariance P x lam (η t) v 1 (t+1))/
      (meanBias lam u (η t) (t+1)+paperVariance lam (η t) v 1 (t+1))) atTop (𝓝 1) := by
  let z:=fun t : ℕ=>η t*(t+1:ℝ)^(3/4:ℝ)
  let s:=fun t : ℕ=>(t+1:ℝ)*(η t)^2
  have lo (t : ℕ) : 1 ≤ (t+1:ℝ)^(3/4:ℝ):=one_le_rpow (by linarith [Nat.cast_nonneg (α:=ℝ) t]) (by norm_num)
  have he0:Tendsto η atTop (𝓝 0):=by
    apply squeeze_zero' (adm.mono fun t h=>h.1.le) _ small
    filter_upwards [adm] with t ht;exact le_mul_of_one_le_right ht.1.le (lo t)
  have sz:Tendsto s atTop (𝓝 0):=by
    have top:Tendsto (fun t=>z t^2) atTop (𝓝 0):=by simpa using small.pow 2
    apply squeeze_zero' (Eventually.of_forall fun t=>by dsimp only [s];positivity) _ top
    filter_upwards with t
    have h: (t+1:ℝ) ≤ ((t+1:ℝ)^(3/4:ℝ))^2:=by
      rw [←rpow_mul_natCast (by positivity)];norm_num
      simpa only [rpow_one] using rpow_le_rpow_of_exponent_le (x:=((t:ℝ)+1)) (by linarith [Nat.cast_nonneg (α:=ℝ) t]) (by norm_num : (1:ℝ) ≤ 3/2)
    dsimp only [s,z];rw [mul_pow,mul_comm (t+1:ℝ)];exact mul_le_mul_of_nonneg_left h (sq_nonneg _)
  let E:=fun t=>η t*μ
  have slim:Tendsto E atTop (𝓝 0):=by simpa only [zero_mul] using he0.mul_const μ
  have va:∀ᶠ t in atTop,0<(1:ℕ) ∧ 0<t+1 ∧ 0<η t ∧ η t*D^2 ≤ 1 ∧ a ≤ (1:ℝ)*((t+1:ℕ):ℝ)*η t:=by
    filter_upwards [adm] with t ht;simpa using ht
  have vs:Tendsto (fun t : ℕ=>η t*(1:ℕ)*((1:ℝ)*((t+1:ℕ):ℝ))^(3/4:ℝ)) atTop (𝓝 0):=by simpa using small
  have var:=variance_ratio P x (fun i=>(hx i).meas) lam (fun i=>hm.trans_le (lb i)) cov D v a hv ha bound j
    (fun _=>1) (fun t=>t+1) η (by simpa using va) (by simpa using vs)
  let B:=fun t=>meanBias lam u (η t) (t+1)
  let V:=fun t=>paperVariance lam (η t) v 1 (t+1)
  let W:=fun t=>actualVariance P x lam (η t) v 1 (t+1)
  let c:=(D^2/2*venergy u)*(D^4*d)*exp (2*μ*1+μ*D^2*1)
  let m:=μ*(u j)^2/2*exp (-4*μ^2*1)
  have vp:=vpos u
  have cp:0 ≤ c:=by dsimp only [c];positivity
  have mp:0<m:=by dsimp only [m];positivity
  have evlim:Tendsto (fun t=>|W t/V t-1|) atTop (𝓝 0):=by simpa only [sub_self,abs_zero] using (var.sub_const 1).abs
  have elim:Tendsto (fun t=>c/m*s t+|W t/V t-1|) atTop (𝓝 0):=by simpa only [mul_zero,add_zero] using (sz.const_mul (c/m)).add evlim
  apply (tendsto_iff_norm_sub_tendsto_zero).mpr
  apply squeeze_zero' (Eventually.of_forall fun _=>norm_nonneg _) _ elim
  filter_upwards [adm,he0.eventually_le_const (by norm_num : (0:ℝ)<1),sz.eventually_le_const (by norm_num : (0:ℝ)<1),
    slim.eventually_le_const (by norm_num : (0:ℝ)<1/2)] with t ht ecap sqtime sm
  obtain ⟨he,hc,tmin⟩:=ht
  have bias:=onepass_relative_bound P x lam hx cov (η t) D μ 1 1 he.le hm hc μD lb ub bound u j minEv signal t ecap sm sqtime
  have posV:0<V t:=by
    have h:=variance_lower (lam:=lam) (fun i=>hm.trans_le (lb i)) he hv.le
      (fun i=>(mul_le_mul_of_nonneg_left (ub i) he.le).trans hc) 1 (t+1) (by decide)
      (by simpa using tmin) j
    have g:0<1-exp (-2*a*lam j):=sub_pos.mpr (exp_lt_one_iff.mpr (by nlinarith only [mul_pos ha (hm.trans_le (lb j))]))
    exact (mul_pos he (div_pos (mul_pos (mul_pos hv (hm.trans_le (lb j))) g) (by norm_num))).trans_le h
  have bpos:0 ≤ B t:=by
    apply le_trans _ (mean_bias_minimum (u:=u) (fun i=>hm.le.trans (lb i)) j (η t) (t+1))
    rw [pow_mul];exact mul_nonneg (div_nonneg (mul_nonneg (hm.le.trans (lb j)) (sq_nonneg _)) (by norm_num)) (pow_nonneg (sq_nonneg _) _)
  have evE:|W t-V t|=|W t/V t-1| * V t:=by
    rw [div_sub_one posV.ne',abs_div,abs_of_pos posV,div_mul_cancel₀ _ posV.ne']
  exact mix_relative bpos posV ((abs_of_nonneg bias.1).symm ▸ bias.2) evE.le
    (mul_nonneg (div_nonneg cp mp.le) (by dsimp only [s];positivity)) (abs_nonneg _)
end
end Recurrent.MultiEpoch
