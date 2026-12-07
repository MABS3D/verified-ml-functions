import Papers.MultiEpochSGD.Lean.MultiEpochRegression
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

theorem onepass_opt_pos (n : ℕ) : 0<p.optimum 1 n := by
  let b:=p.mu*venergy p.initial/8
  let a:=1/(2*((n:ℝ)+1)*p.radius^2)
  let c:=p.noise*p.mu*(∑ i,p.eigen i)/(8*p.radius^2)
  have dp:=p.radius_pos
  have bp:0<b:=div_pos (mul_pos p.strong p.signal_energy) (by norm_num)
  have ap:0<a:=by dsimp only [a];positivity
  have cp:0<c:=div_pos (mul_pos (mul_pos p.positive_noise p.strong) p.trace_pos) (by positivity)
  have small {η : ℝ} (h : η∈p.steps) (s : (n:ℝ)*(η*p.radius^2) ≤ 1/2) : b ≤ p.risk 1 n η:=by
    obtain ⟨he,hc⟩:=(p.step_iff _).mp h
    have B:=small_bias_floor p.law p.feature p.eigen p.initial p.observable η p.radius p.mu he.le p.strong.le
      hc p.bounded_feature p.lower 1 n (by simpa only [Nat.cast_one,one_mul] using s)
    exact B.trans (le_add_of_nonneg_right (var_nonneg _ _ _ _ _ p.positive_noise.le _ _))
  by_cases z:n=0
  · subst n;apply bp.trans_le;apply le_csInf (p.nonempty_risks 1 0)
    rintro _ ⟨η,h,rfl⟩;exact small h (by norm_num)
  have np:0<(n:ℝ):=by exact_mod_cast Nat.pos_of_ne_zero z
  let l:=c*a*(1-exp (-2*a*p.radius^2*n))
  have lp:0<l:=mul_pos (mul_pos cp ap) (sub_pos.mpr (exp_lt_one_iff.mpr (by nlinarith only [mul_pos (mul_pos ap dp) np])))
  apply (lt_min bp lp).trans_le;apply le_csInf (p.nonempty_risks 1 n)
  rintro _ ⟨η,h,rfl⟩
  obtain ⟨he,hc⟩:=(p.step_iff _).mp h
  by_cases low:(n:ℝ)*(η*p.radius^2) ≤ 1/2
  · exact (min_le_left ..).trans (small h low)
  have ea:a ≤ η:=by
    change 1/(2*((n:ℝ)+1)*p.radius^2) ≤ η
    apply (div_le_iff₀ (by positivity)).mpr
    nlinarith only [lt_of_not_ge low,mul_nonneg he.le dp.le]
  have F:=true_variance_floor p.law p.feature p.eigen p.observable p.covariance η p.radius p.mu p.noise he
    p.strong p.md p.positive_noise.le hc p.bounded_feature p.lower p.upper 0 n
  simp only [Nat.cast_zero,zero_mul,zero_pow (by decide : 2≠0),mul_zero,sub_zero] at F
  have V:1-exp (-2*a*p.radius^2*n) ≤ 1-exp (-2*η*p.radius^2*n):=by
    apply sub_le_sub_left;apply exp_le_exp.mpr;nlinarith only [mul_le_mul_of_nonneg_right ea (mul_nonneg dp.le np.le)]
  have en:0 ≤ 1-exp (-2*a*p.radius^2*n):=sub_nonneg.mpr (exp_le_one_iff.mpr (by nlinarith only [mul_pos (mul_pos ap dp) np]))
  have H:=mul_le_mul (mul_le_mul_of_nonneg_left ea cp.le) V en (mul_nonneg cp.le he.le)
  exact (min_le_right ..).trans (H.trans (F.trans (le_add_of_nonneg_left (bias_nonneg _ _ _ _ _ (fun i=>(p.eigen_pos i).le) 1 n))))
end NoisyRegression
end
end Recurrent.MultiEpoch
