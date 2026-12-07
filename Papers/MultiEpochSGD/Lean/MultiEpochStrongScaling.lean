import Papers.MultiEpochSGD.Lean.MultiEpochCompareOpt
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

/-- First regime of Theorem 4.1. The infimum ranges over the entire interval (0,1/D²]. -/
theorem small_optimum (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ))
    (small : Tendsto (fun n=>(K n:ℝ)/log (rounds K n)) atTop (𝓝 0)) :
    Tendsto (fun n=>rounds K n/log (rounds K n)*p.optimum (K n) n) atTop (𝓝 p.logCoefficient) := by
  let T:=rounds K;let C:=p.logCoefficient;let L:=fun n=>C+C*log (p.slowBias/C)*(1/log (T n))
  have top:=rounds_grow K hk;have il:=inverse_log K hk
  let s:=fun n=>T n/log (T n)
  have lpos:∀ᶠ n in atTop,0<log (T n):=(top.eventually_gt_atTop 1).mono (fun n h=>log_pos h)
  have s0:∀ᶠ n in atTop,0 ≤ s n:=by filter_upwards [top.eventually_gt_atTop 0,lpos] with n ht l;exact div_nonneg ht.le l.le
  apply p.opt_sandwich K ap hk growth s L s0 _ _ _ (log_tol K ap hk growth)
  · filter_upwards [p.near_small K ap hk growth,hk,eventually_gt_atTop 0,lpos] with n sn k np l
    obtain ⟨he,hc⟩:=(p.step_iff _).mp (p.near_spec K n).1
    have H:=proxy_log_lower p.eigen p.initial p.mu (p.near K n) p.noise p.strong he.le p.positive_noise p.lower
      p.slow p.min_eigen p.signal sn.1 sn.2 (fun i=>(mul_le_mul_of_nonneg_left (p.upper i) he.le).trans hc) k np
    change C*log (T n)+C*log (p.slowBias/C) ≤ T n*p.proxy (K n) n (p.near K n) at H
    have G:=div_le_div_of_nonneg_right H l.le
    refine le_trans (le_of_eq ?_) (G.trans_eq ?_)
    · dsimp only [L];field_simp
    · dsimp only [s];ring
  · have H:=(il.const_mul (C*log (p.slowBias/C))).const_add C
    simpa only [mul_zero,add_zero] using H
  · have U:=((il.const_mul p.initialBias).add (small.const_mul p.saturation)).add ((p.correction_one K hk).const_mul C)
    apply (show Tendsto _ _ (𝓝 C) by simpa only [mul_zero,add_zero,zero_add,mul_one] using U).congr'
    filter_upwards [hk,eventually_gt_atTop 0,top.eventually_gt_atTop 0,lpos] with n k np tp lp
    have nn:(n:ℝ)≠0:=by exact_mod_cast np.ne'
    have kk:(K n:ℝ)≠0:=by exact_mod_cast k.ne'
    change _ = s n*p.envelope K n
    dsimp only [s,envelope,T,C,rounds] at lp ⊢
    field_simp [lp.ne',nn,kk]

/-- Second regime of Theorem 4.1. It applies to noisy, bounded features with any
positive definite covariance and with the initial minimum-eigenspace signal. -/
theorem large_optimum (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ))
    (large : Tendsto (fun n=>log (rounds K n)/(K n:ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ=>(n:ℝ)*p.optimum (K n) n) atTop (𝓝 p.saturation) := by
  let S:=p.saturation;let b:=p.slowBias
  let L:=fun n : ℕ=>S/(1+S/b*(1/(n:ℝ)))
  have top:=rounds_grow K hk;have bp:=p.slow_pos;have sp:=p.sat_pos
  apply p.opt_sandwich K ap hk growth (fun n=>(n:ℝ)) L (Eventually.of_forall fun _=>Nat.cast_nonneg _) _ _ _ sample_tol
  · filter_upwards [p.near_small K ap hk growth,eventually_gt_atTop 0] with n sn np
    obtain ⟨he,hc⟩:=(p.step_iff _).mp (p.near_spec K n).1
    have H:=proxy_saturation_lower p.eigen p.initial p.mu (p.near K n) p.noise p.strong he.le p.positive_noise
      p.lower p.slow p.min_eigen p.signal sn.1 sn.2 (fun i=>(mul_le_mul_of_nonneg_left (p.upper i) he.le).trans hc) np
    apply le_trans _ H;apply le_of_eq
    change S/(1+S/b*(1/(n:ℝ)))=b*n*S/(b*n+S)
    have bb:0<b:=bp;have ss:0<S:=sp;have nn:0<(n:ℝ):=by exact_mod_cast np
    field_simp
  · have N:=tendsto_one_div_atTop_nhds_zero_nat.const_mul (S/b)
    have B:=N.const_add 1
    have H:=(tendsto_const_nhds (x:=S)).div B (by simp : (1:ℝ)+S/b*0≠0)
    simpa only [mul_zero,add_zero,div_one,Pi.div_def,L] using H
  · have ik:Tendsto (fun n : ℕ=>1/(K n:ℝ)) atTop (𝓝 0):=by
      apply squeeze_zero' (Eventually.of_forall fun n=>by positivity) _ large
      filter_upwards [(tendsto_log_atTop.comp top).eventually_ge_atTop 1] with n h
      exact div_le_div_of_nonneg_right h (Nat.cast_nonneg _)
    have U:=((ik.const_mul p.initialBias).add_const S).add ((large.const_mul p.logCoefficient).mul (p.correction_one K hk))
    apply (show Tendsto _ _ (𝓝 S) by simpa only [mul_zero,zero_add,mul_one,add_zero] using U).congr'
    filter_upwards [hk,eventually_gt_atTop 0,top.eventually_gt_atTop 0] with n k np tp
    have nn:(n:ℝ)≠0:=by exact_mod_cast np.ne'
    have kk:(K n:ℝ)≠0:=by exact_mod_cast k.ne'
    dsimp only [envelope,rounds,S];field_simp [nn,kk]
end NoisyRegression
end
end Recurrent.MultiEpoch
