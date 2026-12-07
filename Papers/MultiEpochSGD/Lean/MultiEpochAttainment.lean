import Papers.MultiEpochSGD.Lean.MultiEpochRiskContinuity
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
namespace NoisyRegression
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ} (p : NoisyRegression Ω d)

/-- On every sequence covered by the main scaling laws the global minimum is attained
inside the paper's half-open step-size domain for all sufficiently large data sets. -/
theorem eventual_minimum (K : ℕ→ℕ) {A : ℝ} (ap : 0<A) (hk : ∀ᶠ n in atTop,0<K n)
    (growth : ∀ᶠ n in atTop,(K n:ℝ) ≤ A*(n:ℝ)^(1/10:ℝ)) :
    ∀ᶠ n in atTop,∃ η∈p.steps,p.risk (K n) n η=p.optimum (K n) n ∧
      ∀ η'∈p.steps,p.risk (K n) n η ≤ p.risk (K n) n η' := by
  let b:=p.mu*venergy p.initial/8
  have bp:0<b:=div_pos (mul_pos p.strong p.signal_energy) (by norm_num)
  have hz:=p.near_vanish K ap hk growth
  have v:Tendsto (fun n=>p.risk (K n) n (p.near K n)) atTop (𝓝 0):=by
    apply squeeze_zero' (Eventually.of_forall fun _=>p.risk_pos _ _ _) _ hz
    filter_upwards [eventually_ge_atTop 1] with n hn
    exact le_mul_of_one_le_left (p.risk_pos _ _ _) (one_le_rpow (by exact_mod_cast hn) (by norm_num))
  filter_upwards [v.eventually_lt_const bp] with n H
  let L:=1/p.radius^2
  have Lp:0<L:=one_div_pos.mpr p.radius_pos
  obtain ⟨η,hη,opt⟩:=isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr Lp.le)
    ((p.risk_continuous (K n) n).continuousOn (s:=Set.Icc 0 L))
  have opt' : ∀ z∈Set.Icc 0 L,p.risk (K n) n η ≤ p.risk (K n) n z:=isMinOn_iff.mp opt
  have ad:η∈p.steps:=by
    refine ⟨lt_of_le_of_ne hη.1 ?_,hη.2⟩
    intro e
    have B:=small_bias_floor p.law p.feature p.eigen p.initial p.observable 0 p.radius p.mu
      le_rfl p.strong.le (by norm_num) p.bounded_feature p.lower (K n) n (by norm_num)
    have Z:b ≤ p.risk (K n) n 0:=B.trans (le_add_of_nonneg_right (var_nonneg _ _ _ _ _ p.positive_noise.le _ _))
    have S:=p.near_spec K n
    exact (not_le_of_gt H) (Z.trans (e ▸ opt' _ ⟨S.1.1.le,S.1.2⟩))
  have M (z) (h : z∈p.steps) := opt' z ⟨h.1.le,h.2⟩
  refine ⟨η,ad,le_antisymm ?_ (p.opt_le _ _ ad),M⟩
  apply le_csInf (p.nonempty_risks _ _)
  rintro _ ⟨z,h,rfl⟩;exact M z h
end NoisyRegression
end
end Recurrent.MultiEpoch
