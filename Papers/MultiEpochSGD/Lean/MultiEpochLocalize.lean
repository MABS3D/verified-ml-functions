import Papers.MultiEpochSGD.Lean.MultiEpochNearOpt
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter Asymptotics
open scoped BigOperators Topology Asymptotics
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

theorem cutoff_id {n : ℕ} (np : 0<n) : cutoff n*weight n=1 ∧ cutoff n*n=(n:ℝ)^(1/16:ℝ) := by
  have pos:0<(n:ℝ):=by exact_mod_cast np
  constructor
  · unfold cutoff weight;rw [←rpow_add pos];norm_num
  · unfold cutoff;conv_lhs=>rhs;rw [←rpow_one (n:ℝ)]
    rw [←rpow_add pos];norm_num

theorem near_window (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    ∀ᶠ n in atTop, p.near K n ≤ cutoff n ∧ 1/(2*p.radius^2) ≤ rounds K n*p.near K n := by
  let η:=p.near K
  let R:=fun n=>p.risk (K n) n (η n)
  let c:=p.noise*p.mu*(∑ i,p.eigen i)/(8*p.radius^2)
  let b:=p.mu*venergy p.initial/8
  have cp:0<c:=div_pos (mul_pos (mul_pos p.positive_noise p.strong) p.trace_pos) (mul_pos (by norm_num) p.radius_pos)
  have bp:0<b:=div_pos (mul_pos p.strong p.signal_energy) (by norm_num)
  have rz:=p.near_vanish K ap hk growth
  have wh:=high_step_floor p.law p.feature p.eigen p.observable p.covariance p.radius p.mu p.noise A
    p.strong p.md p.positive_noise ap.le p.bounded_feature p.lower p.upper p.slow
  have smallR:Tendsto R atTop (𝓝 0):=by
    apply squeeze_zero' (Eventually.of_forall fun _=>p.risk_pos _ _ _) _ rz
    filter_upwards [eventually_ge_atTop 1] with n hn
    have H:1 ≤ weight n:=one_le_rpow (by exact_mod_cast hn) (by norm_num)
    exact le_mul_of_one_le_left (p.risk_pos _ _ _) H
  filter_upwards [rz.eventually_lt_const (half_pos cp),smallR.eventually_lt_const bp,wh,hk,growth,eventually_ge_atTop 1] with n high tiny w k g nn
  have np:0<n:=nn;have nr:1 ≤ (n:ℝ):=by exact_mod_cast nn
  obtain ⟨step,stable⟩:=(p.step_iff _).mp (p.near_spec K n).1
  have kA:(K n:ℝ) ≤ A*n:=g.trans (mul_le_mul_of_nonneg_left (by simpa only [rpow_one] using rpow_le_rpow_of_exponent_le nr (by norm_num : (1/10:ℝ) ≤ 1)) ap.le)
  obtain ⟨j,hj⟩:=Nat.exists_eq_succ_of_ne_zero k.ne'
  have jp:(j:ℝ) ≤ A*n:=by rw [hj,Nat.cast_succ] at kA;linarith
  obtain ⟨idw,idt⟩:=cutoff_id np
  have w0:0 ≤ weight n:=rpow_nonneg (zero_le_one.trans nr) _
  constructor
  · by_contra! h
    change cutoff n<η n at h
    have time:(n:ℝ)^(1/16:ℝ) ≤ η n*n:=idt ▸ mul_le_mul_of_nonneg_right h.le (Nat.cast_nonneg n)
    have H:=w j jp (η n) step stable time
    have B:=bias_nonneg p.law p.feature p.eigen p.initial (η n) (fun i=>(p.eigen_pos i).le) (K n) n
    have bound:c/2*η n ≤ R n:=by
      change _ ≤ actualBias _ _ _ _ _ (K n) n+actualVariance _ _ _ _ _ (K n) n
      rw [hj] at B ⊢;exact H.trans (le_add_of_nonneg_left B)
    have Z:=mul_le_mul_of_nonneg_right h.le w0
    rw [idw] at Z
    change weight n*R n<c/2 at high
    nlinarith only [high,mul_le_mul_of_nonneg_left bound w0,mul_le_mul_of_nonneg_left Z (half_pos cp).le]
  · by_contra! h
    have X:=mul_le_mul_of_nonneg_right h.le p.radius_pos.le
    have S:rounds K n*(η n*p.radius^2) ≤ 1/2:=by
      calc
        _ = (rounds K n*η n)*p.radius^2 := by ring
        _ ≤ 1/(2*p.radius^2)*p.radius^2 := X
        _ = 1/2 := by
          have hn:p.radius≠0:=by intro z;have g:=p.radius_pos;rw [z] at g;norm_num at g
          field_simp
    have B:=small_bias_floor p.law p.feature p.eigen p.initial p.observable (η n) p.radius p.mu step.le p.strong.le
      stable p.bounded_feature p.lower (K n) n S
    have V:=var_nonneg p.law p.feature p.eigen (η n) p.noise p.positive_noise.le (K n) n
    exact (not_le_of_gt tiny) (B.trans (le_add_of_nonneg_right V))

theorem near_equiv (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    Tendsto (fun n=>p.risk (K n) n (p.near K n)/p.proxy (K n) n (p.near K n)) atTop (𝓝 1) := by
  have W:=p.near_window K ap hk growth
  apply p.relative _ _ (1/(2*p.radius^2)) (one_div_pos.mpr (mul_pos (by norm_num) p.radius_pos)) hk
    (W.mono (fun n h=>⟨(p.near_spec K n).1,h.2⟩))
  apply cutoff_scale ap K growth;exact W.mono (fun n h=>⟨(p.near_spec K n).1.1.le,h.1⟩)

theorem near_small (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    ∀ᶠ n in atTop,p.near K n*p.mu ≤ 1/2 ∧ rounds K n*(p.near K n)^2 ≤ 1 := by
  let η:=p.near K;let T:=rounds K
  have W:=p.near_window K ap hk growth
  have he (n):0<η n:=(p.near_spec K n).1.1
  have scale:=cutoff_scale ap K growth η (W.mono (fun n h=>⟨(he n).le,h.1⟩))
  have cz:Tendsto cutoff atTop (𝓝 0):=(tendsto_rpow_neg_atTop (by norm_num : (0:ℝ)<15/16)).comp tendsto_natCast_atTop_atTop
  have ez:Tendsto η atTop (𝓝 0):=squeeze_zero' (Eventually.of_forall fun n=>(he n).le) (W.mono fun _ h=>h.1) cz
  have eμ:Tendsto (fun n=>η n*p.mu) atTop (𝓝 0):=by simpa only [zero_mul] using ez.mul_const p.mu
  filter_upwards [eμ.eventually_le_const (by norm_num : (0:ℝ)<1/2),scale.eventually_le_const zero_lt_one,hk,(rounds_grow K hk).eventually_ge_atTop 1] with n sm z k t
  refine ⟨sm,?_⟩
  have kp:(1:ℝ) ≤ K n:=by exact_mod_cast k
  have tt:T n ≤ (T n^(3/4:ℝ))^2:=by
    rw [←rpow_mul_natCast (zero_le_one.trans t)];norm_num
    simpa only [rpow_one] using rpow_le_rpow_of_exponent_le t (by norm_num : (1:ℝ) ≤ 3/2)
  have ez2:=mul_le_mul_of_nonneg_right (le_mul_of_one_le_right (he n).le kp) (rpow_nonneg (zero_le_one.trans t) (3/4:ℝ))
  have e0:0 ≤ η n*T n^(3/4:ℝ):=mul_nonneg (he n).le (rpow_nonneg (zero_le_one.trans t) _)
  have sq:=pow_le_pow_left₀ e0 (ez2.trans z) 2
  rw [mul_pow,one_pow] at sq
  nlinarith only [sq,mul_le_mul_of_nonneg_left tt (sq_nonneg (η n))]
end NoisyRegression
end
end Recurrent.MultiEpoch
