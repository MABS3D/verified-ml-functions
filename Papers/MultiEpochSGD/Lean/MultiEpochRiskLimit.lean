import Papers.MultiEpochSGD.Lean.MultiEpochReplayBias
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ] {d : ℕ}

theorem mix_relative_replay {B V b w e f g : ℝ} (bp : 0 ≤ B) (vp : 0<V)
    (h1 : |b-B| ≤ e*B+f*V) (h2 : |w-V| ≤ g*V) (e0 : 0 ≤ e) (f0 : 0 ≤ f) (g0 : 0 ≤ g) :
    |(b+w)/(B+V)-1| ≤ e+f+g := by
  have pos:=add_pos_of_nonneg_of_pos bp vp
  rw [div_sub_one pos.ne',abs_div,abs_of_pos pos,div_le_iff₀ pos,show b+w-(B+V)=(b-B)+(w-V) by ring]
  refine (abs_add_le _ _).trans ((add_le_add h1 h2).trans ?_)
  nlinarith only [mul_nonneg e0 vp.le,mul_nonneg f0 bp,mul_nonneg g0 bp]

/-- G.1 on the bounded, noisy, strongly convex model with the minimum-eigenspace
signal of Assumption 4.2. K may grow, and the same original data are reused. -/
theorem replay_G1 (P : Measure Ω) [IsProbabilityMeasure P] (x : Ω→Vec d) (lam u : Vec d)
    (hx : ∀ i,BVar (fun w=>x w i)) (cov : intMat P (fun z=>rowH (x z))=diagonal lam)
    (μ D v a : ℝ) (hm : 0<μ) (md : μ ≤ D^2) (hv : 0<v) (ha : 0<a)
    (lower : ∀ i,μ ≤ lam i) (upper : ∀ i,lam i ≤ D^2) (bound : ∀ w,venergy (x w) ≤ D^2)
    (j : Fin d) (minEv : lam j=μ) (signal : u j≠0) (K N : ℕ→ℕ) (η : ℕ→ℝ)
    (adm : ∀ᶠ t in atTop,0<K t ∧ 0<N t ∧ 0<η t ∧ η t*D^2 ≤ 1 ∧ a ≤ (K t:ℝ)*(N t:ℝ)*η t)
    (horizon : Tendsto (fun t=>(K t:ℝ)*(N t:ℝ)) atTop atTop)
    (scale : Tendsto (fun t=>η t*(K t)*((K t:ℝ)*(N t))^(3/4:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun t=>(actualBias P x lam u (η t) (K t) (N t)+actualVariance P x lam (η t) v (K t) (N t))/
      (meanBias lam u (η t) (K t*N t)+paperVariance lam (η t) v (K t) (N t))) atTop (𝓝 1) := by
  let T:=fun t=>(K t:ℝ)*(N t:ℝ)
  let z:=fun t=>η t*(K t)*(T t)^(3/4:ℝ)
  let C:=D^2/2*venergy u
  let b:=μ*(u j)^2/2
  let p:=v*lam j*(1-exp (-2*a*lam j))/4
  let B:=fun t=>meanBias lam u (η t) (K t*N t)
  let V:=fun t=>paperVariance lam (η t) v (K t) (N t)
  let W:=fun t=>actualVariance P x lam (η t) v (K t) (N t)
  let E:=fun t=>exp (8*d*D^2*z t)-1
  let F:=fun t=>(T t)^2*exp (-((T t)^(1/4:ℝ))/4)
  let G:=fun t=>|W t/V t-1|
  let ce:=C/b
  let cf:=4*C*(d:ℝ)^2/(a*p)
  have hl:=fun i=>hm.trans_le (lower i)
  have bp:0<b:=by dsimp only [b];positivity
  have pp:0<p:=by
    have H:=sub_pos.mpr (exp_lt_one_iff.mpr (by nlinarith only [mul_pos ha (hl j)] : -2*a*lam j<0))
    exact div_pos (mul_pos (mul_pos hv (hl j)) H) (by norm_num)
  have c0:0 ≤ C:=mul_nonneg (by positivity) (vpos _)
  have ce0:0 ≤ ce:=div_nonneg c0 bp.le
  have cf0:0 ≤ cf:=by dsimp only [cf];positivity
  have eLim:Tendsto E atTop (𝓝 0):=by
    have X:Tendsto (fun t=>8*(d:ℝ)*D^2*z t) atTop (𝓝 0):=by simpa only [mul_zero] using scale.const_mul (8*(d:ℝ)*D^2)
    have A:=((Real.continuous_exp.tendsto 0).comp X).sub_const 1
    simpa only [Function.comp_def,exp_zero,sub_self] using A
  have fLim:Tendsto F atTop (𝓝 0):=failure_limit.comp horizon
  have vr:=variance_ratio P x (fun i=>(hx i).meas) lam hl cov D v a hv ha bound j K N η adm scale
  have gLim:Tendsto G atTop (𝓝 0):=by simpa only [sub_self,abs_zero] using (vr.sub_const 1).abs
  have full:Tendsto (fun t=>ce*E t+cf*F t+G t) atTop (𝓝 0):=by
    simpa only [mul_zero,add_zero] using (((eLim.const_mul ce).add (fLim.const_mul cf)).add gLim)
  have small:Tendsto (fun t=>2*μ*z t) atTop (𝓝 0):=by simpa only [mul_zero] using scale.const_mul (2*μ)
  apply (tendsto_iff_norm_sub_tendsto_zero).mpr
  apply squeeze_zero' (Eventually.of_forall fun _=>norm_nonneg _) _ full
  filter_upwards [adm,small.eventually_le_const (by norm_num : (0:ℝ)<1/2)] with t ht htiny
  obtain ⟨hk,hn,he,stable,time⟩:=ht
  have kp:(1:ℝ) ≤ K t:=by exact_mod_cast hk
  have tp:0<T t:=mul_pos (by exact_mod_cast hk) (by exact_mod_cast hn)
  have z0:0 ≤ z t:=by dsimp only [z];positivity
  have tiny : 2*(T t)^(3/4:ℝ)*(η t*μ) ≤ 1/2:=by
    have H:=le_mul_of_one_le_right he.le kp
    have I:=mul_le_mul_of_nonneg_right H (rpow_nonneg tp.le (3/4:ℝ))
    dsimp only [z] at htiny;nlinarith only [htiny,mul_le_mul_of_nonneg_left I (show 0 ≤ 2*μ by positivity)]
  have bi:=replay_bias_bound P x lam u hx cov (η t) D μ he hm md stable lower upper bound _ _ hk hn tiny
  let q:=(1-η t*μ)^(K t*N t)
  have lowB:b*q^2 ≤ B t:=by
    have H:=mean_bias_minimum (u:=u) (fun i=>(hl i).le) j (η t) (K t*N t)
    rw [minEv,Nat.mul_comm 2 (K t*N t),pow_mul] at H;exact H
  have bpos:0 ≤ B t:=(mul_nonneg bp.le (sq_nonneg _)).trans lowB
  have lowV:η t*p ≤ V t:=variance_lower hl he hv.le (fun i=>(mul_le_mul_of_nonneg_left (upper i) he.le).trans stable)
    (K t) (N t) hk time j
  have vpos:0<V t:=(mul_pos he pp).trans_le lowV
  have tv:a*p ≤ T t*V t:=by
    have X:=mul_le_mul_of_nonneg_left lowV tp.le
    change a ≤ T t*η t at time
    nlinarith only [X,mul_le_mul_of_nonneg_right time pp.le]
  have e0:0 ≤ E t:=sub_nonneg.mpr (one_le_exp (by positivity : 0 ≤ 8*(d:ℝ)*D^2*z t))
  have f0:0 ≤ F t:=by dsimp only [F];positivity
  have hB:C*q^2*E t ≤ (ce*E t)*B t:=by
    have H:=mul_le_mul_of_nonneg_left lowB (mul_nonneg ce0 e0)
    refine le_trans (le_of_eq ?_) H;dsimp only [ce];field_simp
  have hV:C*(4*(d:ℝ)^2*T t*exp (-(T t)^(1/4:ℝ)/4)) ≤ (cf*F t)*V t:=by
    have H:=mul_le_mul_of_nonneg_left tv (show 0 ≤ cf*(T t)*exp (-(T t)^(1/4:ℝ)/4) by positivity)
    refine le_trans (le_of_eq ?_) (H.trans_eq ?_)
    · dsimp only [cf];field_simp
    · dsimp only [F];ring
  have wE:|W t-V t|=G t*V t:=by
    dsimp only [G];rw [div_sub_one vpos.ne',abs_div,abs_of_pos vpos,div_mul_cancel₀ _ vpos.ne']
  exact mix_relative_replay bpos vpos (bi.trans (add_le_add hB hV)) wE.le
    (mul_nonneg ce0 e0) (mul_nonneg cf0 f0) (abs_nonneg _)
end
end Recurrent.MultiEpoch
